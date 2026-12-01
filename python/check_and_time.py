"""Correctness check + C-side timing for fused (v0/v1/v2 + combine), naive NCCL, and full NCCL.

    python check_and_time.py --ranks 2                      # all backends
    python check_and_time.py --backend fused --ranks 2
    python check_and_time.py --backend all --ranks 2 --check-combine
"""
import argparse
import numpy as np
from common import Config, gen_inputs
from dispatch_backends import make_backend, FusedBackend


def check_dispatch(be, cfg: Config, inputs) -> list[str]:
    errs, epr = [], cfg.experts_per_rank
    for dst in range(cfg.n_ranks):
        for src in range(cfg.n_ranks):
            x = inputs[src]
            t, k = np.nonzero(x.topk_idx // epr == dst)
            e = np.lexsort((x.topk_idx[t, k], t))
            t, k = t[e], k[e]
            payload, meta = be.read_lane(dst, src)
            tag = f"dst={dst} src={src}"
            if len(meta) != len(t):
                errs.append(f"{tag}: count {len(meta)} != expected {len(t)}")
                continue
            if len(meta) == 0:
                continue
            o = np.lexsort((meta["expert"], meta["src_row"]))
            meta, payload = meta[o], payload[o]
            if not np.array_equal(meta["src_row"], t):
                errs.append(f"{tag}: src_row mismatch")
            elif not np.array_equal(meta["expert"], x.topk_idx[t, k]):
                errs.append(f"{tag}: expert mismatch")
            elif not np.array_equal(meta["weight"], x.topk_w[t, k]):
                errs.append(f"{tag}: weight mismatch")
            elif not np.array_equal(payload, x.tokens[t]):
                errs.append(f"{tag}: payload mismatch")
    return errs


def check_combine(be: FusedBackend, cfg: Config, inputs) -> list[str]:
    """Since expert is identity and sum_k topk_w[t,k] == 1, combine should reconstruct tokens."""
    errs = []
    be.combine_step()
    for d in range(cfg.n_ranks):
        got = be.read_combine_out(d)
        expected = inputs[d].tokens
        max_diff = float(np.max(np.abs(got - expected)))
        if not np.allclose(got, expected, rtol=1e-4, atol=1e-4):
            errs.append(f"combine GPU{d}: max_abs_diff={max_diff:.3e}")
    return errs


def run_one(name: str, cfg: Config, routing: str, warmup: int, iters: int, do_combine: bool) -> bool:
    be = make_backend(name)
    be.init(cfg)
    try:
        inputs = gen_inputs(cfg, routing, seed=0)
        for d, x in enumerate(inputs):
            be.set_inputs(d, x)
        be.step()
        errs = check_dispatch(be, cfg, inputs)

        if warmup > 0:
            be.run_steps(warmup)
        lat = be.run_steps(iters)
        errs += [f"after {warmup + iters} steps: {e}" for e in check_dispatch(be, cfg, inputs)]

        comb_str = ""
        if do_combine and isinstance(be, FusedBackend):
            errs += check_combine(be, cfg, inputs)
            if warmup > 0:
                be.combine_run_steps(warmup)
            clat = be.combine_run_steps(iters)
            errs += [f"combine after {warmup + iters} steps: {e}" for e in check_combine(be, cfg, inputs)]
            comb_str = f"  combine_med={np.median(clat):8.1f}us"

        status = "PASS" if not errs else f"FAIL ({len(errs)})"
        print(f"{name:15s} {routing:7s} T={cfg.num_tokens:5d} K={cfg.K} H={cfg.token_size:4d}  "
              f"{status:10s}  med={np.median(lat):9.1f}us  p99={np.percentile(lat, 99):9.1f}us{comb_str}")
        for e in errs[:8]:
            print("   ", e)
        return not errs
    finally:
        be.free()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend",
                    choices=["fused", "fused_v0_scalar", "fused_v1_float4", "fused_v2_1kern", "naive", "nccl", "both", "all"],
                    default="all")
    ap.add_argument("--ranks", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--check-combine", action="store_true")
    a = ap.parse_args()

    n = a.ranks
    if a.backend == "all":
        names = ["fused_v0_scalar", "fused_v1_float4", "fused_v2_1kern", "naive", "nccl"]
    elif a.backend == "both":
        names = ["fused_v2_1kern", "naive", "nccl"]
    else:
        names = [a.backend]

    cases = [
        (Config(n, num_tokens=4,    K=2, token_size=8,    num_experts=4 * n),  "uniform"),
        (Config(n, num_tokens=16,   K=2, token_size=300,  num_experts=8 * n),  "zipf"),     # non-power-of-2 H, skewed
        (Config(n, num_tokens=16,   K=2, token_size=256,  num_experts=8 * n),  "one_gpu"),  # extreme skew (0 rows to peer!)
        (Config(n, num_tokens=1000, K=3, token_size=301,  num_experts=8 * n),  "uniform"),  # odd H (tests scalar tail)
        (Config(n, num_tokens=4096, K=4, token_size=2048, num_experts=16 * n), "uniform"),  # realistic prefill
    ]

    ok = True
    for cfg, routing in cases:
        for name in names:
            do_comb = a.check_combine and name == "fused_v2_1kern" and cfg.num_tokens <= 1000
            if not run_one(name, cfg, routing, a.warmup, a.iters, do_comb):
                ok = False
    print("ALL PASS" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
