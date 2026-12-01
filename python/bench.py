"""Comprehensive benchmark sweep runner for Fused P2P vs Full NCCL vs Naive NCCL.

Examples:
    # Fast ~2-3 min sweep for presentation charts:
    python bench.py --ranks 2 --mode quick --out ../results

    # Full sweep (crossover, skew, ablation, stage breakdown, combine) for final report:
    python bench.py --ranks 2 --mode full --out ../results
    python bench.py --ranks 4 --mode full --out ../results
"""
import argparse
import csv
import os
import time
import numpy as np

from common import Config, gen_inputs
from dispatch_backends import make_backend, FusedBackend, FUSED_STAGE_NAMES
from nccl_backend import STAGE_NAMES as NCCL_STAGE_NAMES


def stats(arr: np.ndarray) -> dict:
    return {
        "median_us": float(np.median(arr)),
        "mean_us": float(np.mean(arr)),
        "p10_us": float(np.percentile(arr, 10)),
        "p90_us": float(np.percentile(arr, 90)),
        "p99_us": float(np.percentile(arr, 99)),
        "min_us": float(np.min(arr)),
    }


def est_payload_bytes_per_gpu(cfg: Config) -> int:
    """Total bytes sent out by one GPU per step (including self-lane copy)."""
    return cfg.num_tokens * cfg.K * (cfg.token_size * 4 + 12)


def est_remote_bytes_per_gpu(cfg: Config, routing: str) -> float:
    """Approximate bytes crossing inter-GPU links per GPU (for effective BW)."""
    total = est_payload_bytes_per_gpu(cfg)
    if cfg.n_ranks == 1:
        return 0.0
    if routing == "uniform":
        return total * (cfg.n_ranks - 1) / cfg.n_ranks
    if routing == "one_gpu":
        # (n_ranks - 1) GPUs send 100% of their tokens to GPU 0
        return total * (cfg.n_ranks - 1) / cfg.n_ranks
    return total * (cfg.n_ranks - 1) / cfg.n_ranks


def run_bench_point(backend_name: str, cfg: Config, routing: str,
                    warmup: int, iters: int, max_mem_gb: float):
    mem_key = "fused" if backend_name.startswith("fused") else backend_name
    est_gb = cfg.est_mem_gb_per_gpu(mem_key)
    if est_gb > max_mem_gb:
        print(f"  [SKIP] {backend_name:15s} T={cfg.num_tokens:5d} K={cfg.K} H={cfg.token_size} "
              f"({est_gb:.1f} GB > {max_mem_gb:.1f} GB cap)")
        return None

    be = make_backend(backend_name)
    be.init(cfg)
    try:
        inputs = gen_inputs(cfg, routing, seed=42)
        for d, x in enumerate(inputs):
            be.set_inputs(d, x)
        if warmup > 0:
            be.run_steps(warmup)
        lat = be.run_steps(iters)
        st = stats(lat)
        # Effective per-GPU egress bandwidth (GB/s) across all destinations
        total_bytes = est_payload_bytes_per_gpu(cfg)
        remote_bytes = est_remote_bytes_per_gpu(cfg, routing)
        st["total_gbps"] = (total_bytes / (st["median_us"] * 1e-6)) / 1e9
        st["remote_gbps"] = (remote_bytes / (st["median_us"] * 1e-6)) / 1e9
        st["est_mem_gb"] = round(est_gb, 3)
        print(f"  {backend_name:15s} {routing:7s} T={cfg.num_tokens:5d} K={cfg.K} H={cfg.token_size:4d} "
              f"med={st['median_us']:9.1f}us  p99={st['p99_us']:9.1f}us  "
              f"bw={st['total_gbps']:6.1f} GB/s")
        return st
    finally:
        be.free()


def run_stages(cfg: Config, routing: str, warmup: int, iters: int) -> list[dict]:
    rows = []
    # Full NCCL 6-stage breakdown
    be = make_backend("nccl")
    be.init(cfg)
    try:
        for d, x in enumerate(gen_inputs(cfg, routing, seed=42)):
            be.set_inputs(d, x)
        be.run_steps(warmup)
        st = be.run_steps_staged(iters)
        med = np.median(st, axis=0)
        print(f"  nccl  stages T={cfg.num_tokens:5d} K={cfg.K} H={cfg.token_size}: " +
              " ".join(f"{k}={v:.1f}us" for k, v in zip(NCCL_STAGE_NAMES, med)))
        for name, val in zip(NCCL_STAGE_NAMES, med):
            rows.append({
                "backend": "nccl", "ranks": cfg.n_ranks, "T": cfg.num_tokens,
                "K": cfg.K, "H": cfg.token_size, "E": cfg.num_experts,
                "routing": routing, "stage": name, "median_us": round(float(val), 3),
            })
    finally:
        be.free()

    # Fused 3-kernel (float4) 3-stage breakdown
    be = FusedBackend(mode=1)
    be.init(cfg)
    try:
        for d, x in enumerate(gen_inputs(cfg, routing, seed=42)):
            be.set_inputs(d, x)
        be.run_steps(warmup)
        st = be.run_steps_staged(iters, use_float4=True)
        med = np.median(st, axis=0)
        print(f"  fused stages T={cfg.num_tokens:5d} K={cfg.K} H={cfg.token_size}: " +
              " ".join(f"{k}={v:.1f}us" for k, v in zip(FUSED_STAGE_NAMES, med)))
        for name, val in zip(FUSED_STAGE_NAMES, med):
            rows.append({
                "backend": "fused_v1_float4", "ranks": cfg.n_ranks, "T": cfg.num_tokens,
                "K": cfg.K, "H": cfg.token_size, "E": cfg.num_experts,
                "routing": routing, "stage": name, "median_us": round(float(val), 3),
            })
    finally:
        be.free()
    return rows


def run_combine_bench(cfg: Config, routing: str, warmup: int, iters: int) -> dict | None:
    if cfg.est_mem_gb_per_gpu("fused") * 2.2 > 32.0:
        return None
    be = FusedBackend(mode=2)
    be.init(cfg)
    try:
        for d, x in enumerate(gen_inputs(cfg, routing, seed=42)):
            be.set_inputs(d, x)
        be.run_steps(warmup)
        d_lat = be.run_steps(iters)
        be.combine_run_steps(warmup)
        c_lat = be.combine_run_steps(iters)
        d_med = float(np.median(d_lat))
        c_med = float(np.median(c_lat))
        print(f"  dispatch+combine T={cfg.num_tokens:5d} K={cfg.K} H={cfg.token_size}: "
              f"dispatch={d_med:8.1f}us  combine={c_med:8.1f}us  total={d_med+c_med:8.1f}us")
        return {
            "ranks": cfg.n_ranks, "T": cfg.num_tokens, "K": cfg.K,
            "H": cfg.token_size, "E": cfg.num_experts, "routing": routing,
            "dispatch_med_us": round(d_med, 3),
            "combine_med_us": round(c_med, 3),
            "total_med_us": round(d_med + c_med, 3),
        }
    finally:
        be.free()


def write_csv(path: str, rows: list[dict]):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", type=int, default=2)
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--H", type=int, default=4096)
    ap.add_argument("--experts", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--max-mem-gb", type=float, default=32.0)
    args = ap.parse_args()

    t_start = time.time()
    N, H, E = args.ranks, args.H, args.experts
    if E % N != 0:
        E = ((E + N - 1) // N) * N

    if args.mode == "quick":
        warmup, iters_small, iters_large = 15, 100, 30
        T_sweep = [1, 4, 16, 64, 256, 1024, 4096, 8192]
        K_sweep = [2, 8]
        H_extra = [2048]
        skew_Ts = [4, 256, 4096]
        stage_Ts = [4, 64, 1024, 4096]
        ablation_Ts = [1, 4, 64, 1024, 4096]
        combine_Ts = [1, 4, 16, 64, 256, 1024, 4096]
    else:
        warmup, iters_small, iters_large = 20, 200, 50
        T_sweep = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
        K_sweep = [2, 4, 8]
        H_extra = [2048]
        skew_Ts = [4, 64, 512, 4096]
        stage_Ts = [1, 4, 16, 64, 256, 1024, 4096]
        ablation_Ts = [1, 4, 16, 64, 256, 1024, 4096, 8192]
        combine_Ts = [1, 4, 16, 64, 256, 1024, 4096]

    def pick_iters(T: int) -> int:
        return iters_large if T >= 2048 else iters_small

    # ------------------------------------------------------------------
    # 1. Main crossover sweep: Fused (v2) vs Full NCCL vs Naive NCCL
    # ------------------------------------------------------------------
    print(f"\n=== 1. Main Latency & Bandwidth Sweep ({N} GPUs, mode={args.mode}) ===")
    sweep_rows = []
    main_backends = ["fused_v2_1kern", "nccl", "naive"]
    for K in K_sweep:
        for T in T_sweep:
            cfg = Config(N, T, K, H, E)
            for b in main_backends:
                st = run_bench_point(b, cfg, "uniform", warmup, pick_iters(T), args.max_mem_gb)
                if st:
                    sweep_rows.append({
                        "backend": b, "ranks": N, "T": T, "K": K, "H": H, "E": E,
                        "routing": "uniform", **{k: round(v, 3) for k, v in st.items()}
                    })
    # Also sweep H=2048 at K=4 (matches README preliminary hidden size!)
    for H2 in H_extra:
        for T in [1, 4, 64, 1024, 4096, 8192]:
            cfg = Config(N, T, 4, H2, E)
            for b in main_backends:
                st = run_bench_point(b, cfg, "uniform", warmup, pick_iters(T), args.max_mem_gb)
                if st:
                    sweep_rows.append({
                        "backend": b, "ranks": N, "T": T, "K": 4, "H": H2, "E": E,
                        "routing": "uniform", **{k: round(v, 3) for k, v in st.items()}
                    })
    write_csv(os.path.join(args.out, f"sweep_{N}gpu.csv"), sweep_rows)

    # ------------------------------------------------------------------
    # 2. Optimization ablation: v0 (3-kern scalar) -> v1 (float4) -> v2 (1-kern fused)
    # ------------------------------------------------------------------
    print(f"\n=== 2. Fused Optimization Ablation ({N} GPUs) ===")
    ablation_rows = []
    ablation_backends = ["fused_v0_scalar", "fused_v1_float4", "fused_v2_1kern", "nccl", "naive"]
    for T in ablation_Ts:
        cfg = Config(N, T, 2, H, E)
        for b in ablation_backends:
            st = run_bench_point(b, cfg, "uniform", warmup, pick_iters(T), args.max_mem_gb)
            if st:
                ablation_rows.append({
                    "backend": b, "ranks": N, "T": T, "K": 2, "H": H, "E": E,
                    "routing": "uniform", **{k: round(v, 3) for k, v in st.items()}
                })
    write_csv(os.path.join(args.out, f"ablation_{N}gpu.csv"), ablation_rows)

    # ------------------------------------------------------------------
    # 3. Routing skew sweep: uniform vs zipf vs one_gpu
    # ------------------------------------------------------------------
    print(f"\n=== 3. Routing Skew Sweep ({N} GPUs) ===")
    skew_rows = []
    for routing in ["uniform", "zipf", "one_gpu"]:
        for T in skew_Ts:
            cfg = Config(N, T, 2, H, E)
            for b in main_backends:
                st = run_bench_point(b, cfg, routing, warmup, pick_iters(T), args.max_mem_gb)
                if st:
                    skew_rows.append({
                        "backend": b, "ranks": N, "T": T, "K": 2, "H": H, "E": E,
                        "routing": routing, **{k: round(v, 3) for k, v in st.items()}
                    })
    write_csv(os.path.join(args.out, f"skew_{N}gpu.csv"), skew_rows)

    # ------------------------------------------------------------------
    # 4. Per-stage breakdown: NCCL (6 stages) vs Fused (3 stages)
    # ------------------------------------------------------------------
    print(f"\n=== 4. Per-Stage Breakdown ({N} GPUs) ===")
    stage_rows = []
    for T in stage_Ts:
        cfg = Config(N, T, 2, H, E)
        stage_rows.extend(run_stages(cfg, "uniform", warmup, pick_iters(T)))
    write_csv(os.path.join(args.out, f"stages_{N}gpu.csv"), stage_rows)

    # ------------------------------------------------------------------
    # 5. End-to-end Dispatch + Combine (Fused)
    # ------------------------------------------------------------------
    print(f"\n=== 5. Fused Dispatch + Combine ({N} GPUs) ===")
    combine_rows = []
    for T in combine_Ts:
        cfg = Config(N, T, 2, H, E)
        row = run_combine_bench(cfg, "uniform", warmup, pick_iters(T))
        if row:
            combine_rows.append(row)
    write_csv(os.path.join(args.out, f"combine_{N}gpu.csv"), combine_rows)

    print(f"\nDone in {time.time() - t_start:.1f}s. CSVs saved to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
