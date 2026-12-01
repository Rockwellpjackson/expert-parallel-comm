"""ctypes wrapper for libnccl_dispatch.so."""
import atexit
import ctypes as C
import os
import numpy as np

from common import Config, RankInputs, META_DTYPE

N_STAGES = 6
STAGE_NAMES = ["count", "count_xchg", "host_sync", "pack", "a2a", "unpack"]

_ERR = {1: "CUDA error", 2: "NCCL error", 3: "bad argument", 4: "bad state (init?)"}

_f32p = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_i32p = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
_f64p = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
_metap = np.ctypeslib.ndpointer(META_DTYPE, flags="C_CONTIGUOUS")


def _check(rc: int, what: str):
    if rc != 0:
        raise RuntimeError(f"{what} failed: {_ERR.get(rc, rc)} (details on stderr)")


class NcclBackend:
    name = "nccl"

    def __init__(self, lib_path: str | None = None):
        lib_path = lib_path or os.path.join(os.path.dirname(__file__), "..", "libnccl_dispatch.so")
        self.lib = L = C.CDLL(os.path.abspath(lib_path))
        I = C.c_int
        L.nccl_get_version.argtypes = [C.POINTER(I)]
        L.nccl_init.argtypes = [I, I, I, I, I]
        L.nccl_set_inputs.argtypes = [I, _f32p, _i32p, _f32p]
        L.nccl_step.argtypes = []
        L.nccl_run_steps.argtypes = [I, _f64p]
        L.nccl_run_steps_staged.argtypes = [I, _f32p]
        L.nccl_read_send_counts.argtypes = [I, _i32p]
        L.nccl_read_recv_counts.argtypes = [I, _i32p]
        L.nccl_read_lane.argtypes = [I, I, I, _f32p, _metap]
        L.nccl_finalize.argtypes = []
        for f in ("nccl_get_version", "nccl_init", "nccl_set_inputs", "nccl_step",
                  "nccl_run_steps", "nccl_run_steps_staged", "nccl_read_send_counts",
                  "nccl_read_recv_counts", "nccl_read_lane", "nccl_finalize"):
            getattr(L, f).restype = I
        self.cfg: Config | None = None
        atexit.register(self.finalize)

    def version(self) -> int:
        v = C.c_int()
        _check(self.lib.nccl_get_version(C.byref(v)), "get_version")
        return v.value

    def init(self, cfg: Config):
        cfg.validate()
        _check(self.lib.nccl_init(cfg.n_ranks, cfg.num_tokens, cfg.K,
                                  cfg.token_size, cfg.num_experts), "init")
        self.cfg = cfg

    def set_inputs(self, dev: int, x: RankInputs):
        _check(self.lib.nccl_set_inputs(dev, x.tokens, x.topk_idx, x.topk_w), "set_inputs")

    def step(self):
        self.run_once()

    def run_once(self):
        _check(self.lib.nccl_step(), "step")

    def read_send_counts(self, dev: int) -> np.ndarray:
        out = np.zeros(self.cfg.n_ranks, np.int32)
        _check(self.lib.nccl_read_send_counts(dev, out), "read_send_counts")
        return out

    def read_recv_counts(self, dev: int) -> np.ndarray:
        out = np.zeros(self.cfg.n_ranks, np.int32)
        _check(self.lib.nccl_read_recv_counts(dev, out), "read_recv_counts")
        return out

    def read_lane(self, dst: int, src: int):
        count = int(self.read_recv_counts(dst)[src])
        payload = np.zeros((max(count, 1), self.cfg.token_size), np.float32)
        meta = np.zeros(max(count, 1), META_DTYPE)
        _check(self.lib.nccl_read_lane(dst, src, count, payload, meta), "read_lane")
        return payload[:count], meta[:count]

    def run_steps(self, n_iters: int) -> np.ndarray:
        lat = np.zeros(n_iters, np.float64)
        _check(self.lib.nccl_run_steps(n_iters, lat), "run_steps")
        return lat

    def run_steps_staged(self, n_iters: int) -> np.ndarray:
        out = np.zeros((n_iters, N_STAGES), np.float32)
        _check(self.lib.nccl_run_steps_staged(n_iters, out), "run_steps_staged")
        return out

    def free(self):
        self.finalize()

    def finalize(self):
        if self.cfg is not None:
            self.lib.nccl_finalize()
            self.cfg = None
