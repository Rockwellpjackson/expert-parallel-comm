"""Shared Python-side contract: config, Meta dtype, input generation.

Mirrors dispatch_common.h. All backends and checkers import this so every
backend sees byte-identical inputs.
"""
from dataclasses import dataclass
import numpy as np

# Must match struct Meta in dispatch_common.h (12 bytes, no padding).
META_DTYPE = np.dtype([("src_row", "<i4"), ("expert", "<i4"), ("weight", "<f4")])
assert META_DTYPE.itemsize == 12


@dataclass(frozen=True)
class Config:
    n_ranks: int
    num_tokens: int   # T, tokens per GPU
    K: int
    token_size: int   # H, floats per token
    num_experts: int

    @property
    def experts_per_rank(self) -> int:
        return self.num_experts // self.n_ranks

    def validate(self):
        assert self.num_experts % self.n_ranks == 0, "num_experts must divide by n_ranks"
        assert self.K <= self.num_experts, "top-k experts must be distinct"

    def est_mem_gb_per_gpu(self, backend: str = "nccl") -> float:
        """Conservative per-GPU memory estimate (GB) to prevent OOM on large sweeps."""
        N, T, K, H = self.n_ranks, self.num_tokens, self.K, self.token_size
        pairs = T * K
        cap = N * pairs
        base = (T * H * 4) + (pairs * 8)
        if backend == "fused":
            # recv_payload [N][T*K][H] + recv_meta [N][T*K]
            total = base + cap * (H * 4 + 12)
        elif backend == "naive":
            # send_pay + recv_pay + send_meta + recv_meta
            total = base + 2 * cap * (H * 4 + 12)
        else:
            # full nccl: sendbuf [T*K][H+4] + recvbuf [N*T*K][H+4] + payload_out [N*T*K][H] + meta_out
            rw = H + 4
            total = base + pairs * rw * 4 + cap * (rw * 4 + H * 4 + 12)
        return total / (1024 ** 3)


@dataclass
class RankInputs:
    tokens: np.ndarray    # float32 [T][H], C-contiguous
    topk_idx: np.ndarray  # int32   [T][K]
    topk_w: np.ndarray    # float32 [T][K]


def gen_inputs(cfg: Config, routing: str = "uniform", seed: int = 0, zipf_s: float = 1.2) -> list[RankInputs]:
    """One RankInputs per GPU. Every row of topk_idx has K DISTINCT experts.

    Supported routing patterns:
      - uniform: uniform random K distinct experts across all E experts
      - zipf:    power-law popularity P(e) ~ 1/(e+1)^zipf_s via vectorized Gumbel-top-k
      - one_gpu: worst-case skew -- every token routes all K choices to GPU 0's experts
    """
    cfg.validate()
    rng = np.random.default_rng(seed)
    T, K, H, E = cfg.num_tokens, cfg.K, cfg.token_size, cfg.num_experts
    epr = cfg.experts_per_rank

    if routing == "zipf":
        ranks = np.arange(1, E + 1, dtype=np.float64)
        probs = 1.0 / np.power(ranks, zipf_s)
        probs /= probs.sum()
        log_p = np.log(probs)
    elif routing == "one_gpu":
        if epr < K:
            raise ValueError(f"one_gpu routing requires experts_per_rank ({epr}) >= K ({K})")

    out = []
    for r in range(cfg.n_ranks):
        # Encode (rank, row) in column 0 so misrouted rows are easy to spot.
        tokens = rng.standard_normal((T, H), dtype=np.float32)
        tokens[:, 0] = r * 1_000_000 + np.arange(T, dtype=np.float32)

        if routing == "uniform":
            topk_idx = np.argsort(rng.random((T, E)), axis=1)[:, :K].astype(np.int32)
        elif routing == "zipf":
            # Vectorized Gumbel-top-k sampling without replacement
            u = rng.uniform(1e-12, 1.0 - 1e-12, size=(T, E))
            gumbel = -np.log(-np.log(u))
            scores = log_p[None, :] + gumbel
            topk_idx = np.argpartition(-scores, K - 1, axis=1)[:, :K].astype(np.int32)
        elif routing == "one_gpu":
            topk_idx = np.argsort(rng.random((T, epr)), axis=1)[:, :K].astype(np.int32)
        else:
            raise ValueError(f"Unknown routing pattern: {routing}")

        topk_w = rng.random((T, K), dtype=np.float32) + 1e-3
        topk_w /= topk_w.sum(axis=1, keepdims=True)
        out.append(RankInputs(np.ascontiguousarray(tokens),
                              np.ascontiguousarray(topk_idx),
                              np.ascontiguousarray(topk_w)))
    return out
