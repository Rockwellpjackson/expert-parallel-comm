# fused_dispatch

A from-scratch CUDA implementation of Mixture-of-Experts (MoE) token dispatch
and combine across GPUs on one node. GPUs write directly into each other's
memory over NVLink/PCIe, with no collective calls and no host round trip.

## The problem

For small MoE batch sizes, such as inference decode, one MoE layer might move
only a few kilobytes between each pair of GPUs. Most of the latency comes from
fixed overhead in the standard NCCL pipeline: counting per-destination tokens,
exchanging counts, synchronizing on the host to read the counts, packing send
buffers, calling NCCL, and unpacking on the receive side. Each layer pays
several kernel launches and a host round trip to move data that takes under a
microsecond to cross NVLink.

## The design

Each GPU writes its tokens straight into peer memory, then announces how many
it sent with one 8-byte store. The receiver learns its counts without a
separate count exchange or host sync.

**Per-source lanes.** Every GPU has one receive lane for each source GPU
(payload, metadata, and a header word). A sender only ever writes to its own
lane on each destination. Senders never contend with each other, so allocating
a slot is a cheap local atomic on the sender's GPU, not a cross-GPU atomic.

**Single-writer headers.** Each lane's header is a 64-bit word that only its
source writes: `(seq << 32) | count`. One store publishes both the count and
the step number. The receiver polls until it sees the current `seq`, so the
header never needs resetting between steps. System-scoped fences
(`__threadfence_system()`) ensure peer payload writes are visible before the
header flag is observed.

**Execution modes (for ablation):**

- `v0` (3-kernel scalar): `scatter -> publish -> wait` on per-GPU non-blocking
  streams with 4-byte stores.
- `v1` (3-kernel `float4`): vectorized 16-byte peer loads/stores (with scalar
  fallback when `H % 4 != 0`).
- `v2` (1-kernel fused): persistent grid (capped at 512 blocks) pipelines
  `float4` peer writes, fences once at block exit, and the last finishing block
  publishes and waits in a single kernel launch per GPU.

```
                 GPU 0                                   GPU 1
   ┌───────────────────────────────┐     ┌───────────────────────────────┐
   │ lane[src 0]  payload|meta|hdr │◄─┐  │ lane[src 0]  payload|meta|hdr │◄─┐
   │ lane[src 1]  payload|meta|hdr │◄┐│  │ lane[src 1]  payload|meta|hdr │◄┐│
   └───────────────────────────────┘ ││  └───────────────────────────────┘ ││
                                     ││                                    ││
   GPU 0 writes ─────────────────────┼┴────────────────────────────────────┼┘
   GPU 1 writes ─────────────────────┴─────────────────────────────────────┘
```

GPU 0 owns `lane[src 0]` on every GPU, including its own, and GPU 1 owns
`lane[src 1]` on every GPU. No two GPUs ever write to the same lane.

**Combine return path.** After expert compute, each GPU scales its received
rows by their routing weights, writes them back to the originating GPU's
per-responder return lane with `float4` peer stores, and performs a local
reduction (avoiding cross-GPU float atomics).

## Status

- [x] Scatter, publish, and wait with `__threadfence_system()` memory ordering
- [x] Vectorized `float4` transfers and single-kernel fused dispatch (`v0`/`v1`/`v2`)
- [x] NCCL baselines: `naive_nccl_dispatch.cu` and full `nccl_dispatch.cu` (pinned host counts, inline metadata, 0-byte skip, 6-stage `cudaEvent` breakdown)
- [x] Combine return path (verified end-to-end against NumPy)
- [x] 2-GPU benchmark suite (batch sweeps, stage breakdown, ablation, `uniform`/`zipf`/`one_gpu` skew, combine)
- [ ] Adaptive `v2`/`v1` threshold for mid-batch fence contention + 4-GPU scaling sweeps

## Build and run

Requires CUDA (`nvcc`), NCCL, and Python with `numpy` (plus `pandas` and
`matplotlib` for plotting).

```bash
# Build libfused_dispatch.so, libnaive_nccl.so, and libnccl_dispatch.so
# Override ARCH (default sm_80 for A100) or NCCL_HOME if needed
make ARCH=sm_80

# Verify all 5 dispatch backends + combine + skewed routing against NumPy
cd python
python check_and_time.py --backend all --ranks 2 --check-combine

# Run benchmark sweeps (quick or full) and generate charts
python bench.py --ranks 2 --mode full --out ../results
python plot_results.py --results ../results --ranks 2 --out ../figures
```

## Results (2x NVIDIA A100-SXM4-80GB, NV4)

Measured on two A100-SXM4-80GB GPUs linked by 4 bonded NVLink 3.0 links (`NV4`,
100 GB/s theoretical unidirectional peak) with NCCL 2.22.3, timed inside C++
after warmup (`H = 4096`, `E = 64` experts). All 25 correctness checks pass.

| Workload (`K=2, H=4096`) | Fused (`v2`, 1k) | Fused (`v1`, 3k) | Full NCCL | Naive NCCL | Speedup vs. Full NCCL |
|---|---:|---:|---:|---:|---:|
| Decode, `T=1` | **20.4 µs** | 24.5 µs | 72.2 µs | 95.3 µs | **3.54×** (4.67× vs. naive) |
| Decode, `T=4` | **21.3–23.8 µs** | 25.7 µs | 79.0–85.8 µs | 98.8–104.2 µs | **3.61–3.71×** |
| Decode, `T=16` | **26.1 µs** | 29.2 µs | 87.7 µs | 106.5 µs | **3.36×** |
| Mid-batch, `T=256` | 131.8 µs | **76.8 µs** | 188.2 µs | 202.6 µs | **2.44×** (`v1`) / 1.43× (`v2`) |
| Prefill, `T=4096` | **790.3 µs** | 790.8 µs | 2132.9 µs | 1699.3 µs | **2.70×** (2.15× vs. naive) |
| Prefill, `T=16384` (`K=8`) | **12.29 ms** | — | 20.85 ms | 18.33 ms | **1.70×** (1.49× vs. naive) |

Key takeaways from the measurements:

- **Decode overhead:** Per-stage `cudaEvent` timing at `T=4` shows Full NCCL
  spends 56.8 µs (~54% of step time) in `count` (17.3 µs) + `count_xchg`
  (25.7 µs) + `host_sync` (13.8 µs) before moving any payload.
- **No prefill crossover:** Direct zero-copy P2P saturates at **87.4 GB/s**
  remote bandwidth (**87.4% of NV4 peak**; 174.8 GB/s total egress) compared to
  51.5 GB/s for Full NCCL and 58.6 GB/s for Naive NCCL, which pay extra HBM
  copies through send/receive buffers.
- **Ablation (`v2` vs. `v1`):** Single-kernel `v2` cuts decode latency by ~20%,
  but at `T=64–256` having 512 blocks hit `__threadfence_system()` concurrently
  creates contention where 3-kernel `v1` stays faster (`76.8 µs` vs. `138.8 µs`
  at `T=256`).
- **Skew and Combine:** Under worst-case `one_gpu` skew at `T=4096`, fused P2P
  saturates the single unidirectional link (87.4 GB/s) and remains **1.48×**
  faster than NCCL. End-to-end decode `dispatch + combine` takes **51.8–57.2 µs**
  (`T=1–4`), faster than Full NCCL dispatch alone.

## Prior art

The idea is not new. [DeepEP](https://github.com/deepseek-ai/DeepEP) (DeepSeek)
and [pplx-kernels](https://github.com/ppl-ai/pplx-kernels) (Perplexity) are
production implementations of fused MoE dispatch and combine over NVLink and
RDMA, and they are what you should use in a real system. This project is a
from-scratch build so we can learn the design and measure where the time goes.

## Authors

Rockwell Jackson

## License

MIT. See [LICENSE](LICENSE).
