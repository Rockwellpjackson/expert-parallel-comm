"""Smallest end-to-end run. Use this while building, one stage at a time.

    python smoke_test.py            # 2 GPUs, tiny sizes, prints everything

This is NOT the checker (that's checker.py, next). It only does the cheap
sanity checks you'll want after each stage you implement.
"""
import numpy as np
from common import Config, gen_inputs
from nccl_backend import NcclBackend


def main():
    cfg = Config(n_ranks=2, num_tokens=4, K=2, token_size=8, num_experts=8)
    be = NcclBackend()
    print("NCCL version:", be.version())
    be.init(cfg)
    inputs = gen_inputs(cfg, "uniform", seed=0)
    for d, x in enumerate(inputs):
        be.set_inputs(d, x)

    be.run_once()

    # After COUNT + COUNT_XCHG: send counts vs. what numpy says they should be.
    for d, x in enumerate(inputs):
        expect = np.bincount(x.topk_idx.ravel() // cfg.experts_per_rank, minlength=cfg.n_ranks)
        print(f"GPU{d} send_counts got={be.read_send_counts(d)} expect={expect}")
    # The count exchange is a transpose: recv[d][s] must equal send[s][d].
    send = np.stack([be.read_send_counts(d) for d in range(cfg.n_ranks)])
    recv = np.stack([be.read_recv_counts(d) for d in range(cfg.n_ranks)])
    print("recv == send.T:", np.array_equal(recv, send.T))

    # After PACK + A2A + UNPACK: eyeball one lane. Column 0 of each payload
    # encodes src_rank*1e6 + src_row, so it should match meta.src_row.
    for dst in range(cfg.n_ranks):
        for src in range(cfg.n_ranks):
            payload, meta = be.read_lane(dst, src)
            print(f"lane dst={dst} src={src} count={len(meta)}")
            for row, m in zip(payload, meta):
                print(f"   col0={row[0]:.0f}  src_row={m['src_row']} expert={m['expert']} w={m['weight']:.3f}")

    be.finalize()


if __name__ == "__main__":
    main()
