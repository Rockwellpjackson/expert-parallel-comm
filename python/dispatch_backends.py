"""ctypes wrappers for libfused_dispatch.so, libnaive_nccl.so, and libnccl_dispatch.so.

Unified interface:
    be.init(cfg)
    be.set_inputs(dev, RankInputs)
    be.step()
    be.run_steps(n_iters) -> np.ndarray[float64] (microseconds per step, timed in C)
    be.read_lane(dst, src) -> (payload, meta)
    be.free()
"""
import ctypes as C
import os
import numpy as np
from common import Config, RankInputs, META_DTYPE

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
_f32p = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_f64p = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
_i32p = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
_metap = np.ctypeslib.ndpointer(META_DTYPE, flags="C_CONTIGUOUS")

FUSED_MODES = {
    "fused_v0_scalar": 0,   # 3-kernel (scatter -> publish -> wait), scalar float
    "fused_v1_float4": 1,   # 3-kernel (scatter -> publish -> wait), vectorized float4
    "fused_v2_1kern":  2,   # 1-kernel fused persistent (scatter+publish+wait), float4
}
FUSED_STAGE_NAMES = ["scatter", "publish", "wait"]


class _LegacyBackend:
    lib_name = ""

    def __init__(self, lib_path=None):
        self.lib = L = C.CDLL(os.path.abspath(lib_path or os.path.join(ROOT, self.lib_name)))
        I = C.c_int
        L.dispatch_init.argtypes = [I, I, I, I, I]
        L.set_inputs.argtypes = [I, _f32p, _i32p, _f32p]
        L.read_lane.argtypes = [I, I, I, _f32p, _metap]
        L.read_recv_counts.argtypes = [I, _i32p]
        L.read_recv_counts.restype = I
        L.dispatch_sync_all.argtypes = []
        L.dispatch_free.argtypes = []
        self.cfg = None

    def init(self, cfg: Config):
        cfg.validate()
        self.lib.dispatch_init(cfg.n_ranks, cfg.num_tokens, cfg.K, cfg.token_size, cfg.num_experts)
        self.cfg = cfg

    def set_inputs(self, dev: int, x: RankInputs):
        self.lib.set_inputs(dev, x.tokens, x.topk_idx, x.topk_w)

    def read_recv_counts(self, dev: int) -> np.ndarray:
        out = np.zeros(self.cfg.n_ranks, np.int32)
        if self.lib.read_recv_counts(dev, out) != 0:
            raise RuntimeError(f"GPU{dev}: recv wait timed out")
        return out

    def read_lane(self, dst: int, src: int):
        n = int(self.read_recv_counts(dst)[src])
        payload = np.zeros((max(n, 1), self.cfg.token_size), np.float32)
        meta = np.zeros(max(n, 1), META_DTYPE)
        if n > 0:
            self.lib.read_lane(dst, src, n, payload, meta)
        return payload[:n], meta[:n]

    def free(self):
        if self.cfg is not None:
            self.lib.dispatch_free()
            self.cfg = None

    def finalize(self):
        self.free()


class FusedBackend(_LegacyBackend):
    name, lib_name = "fused", "libfused_dispatch.so"

    def __init__(self, mode: int = 2, lib_path=None):
        super().__init__(lib_path)
        self.mode = mode
        L, I = self.lib, C.c_int
        L.dispatch_set_mode.argtypes = [I]
        L.dispatch_step_mode.argtypes = [I]
        L.dispatch_run_steps.argtypes = [I, I, _f64p]
        L.dispatch_run_steps_staged.argtypes = [I, I, _f32p]
        L.combine_step.argtypes = []
        L.combine_run_steps.argtypes = [I, _f64p]
        L.read_combine_out.argtypes = [I, _f32p]

    def step(self):
        self.lib.dispatch_step_mode(self.mode)

    def run_steps(self, n_iters: int, mode: int | None = None) -> np.ndarray:
        m = self.mode if mode is None else mode
        lat = np.zeros(n_iters, np.float64)
        self.lib.dispatch_run_steps(n_iters, m, lat)
        return lat

    def run_steps_staged(self, n_iters: int, use_float4: bool = True) -> np.ndarray:
        out = np.zeros((n_iters, 3), np.float32)
        self.lib.dispatch_run_steps_staged(n_iters, 1 if use_float4 else 0, out)
        return out

    def combine_step(self):
        self.lib.combine_step()

    def combine_run_steps(self, n_iters: int) -> np.ndarray:
        lat = np.zeros(n_iters, np.float64)
        self.lib.combine_run_steps(n_iters, lat)
        return lat

    def read_combine_out(self, dev: int) -> np.ndarray:
        out = np.zeros((self.cfg.num_tokens, self.cfg.token_size), np.float32)
        self.lib.read_combine_out(dev, out)
        return out


class NaiveNcclBackend(_LegacyBackend):
    name, lib_name = "naive", "libnaive_nccl.so"

    def __init__(self, lib_path=None):
        super().__init__(lib_path)
        self.lib.dispatch_step.argtypes = []
        self.lib.dispatch_run_steps.argtypes = [C.c_int, _f64p]

    def step(self):
        self.lib.dispatch_step()

    def run_steps(self, n_iters: int) -> np.ndarray:
        lat = np.zeros(n_iters, np.float64)
        self.lib.dispatch_run_steps(n_iters, lat)
        return lat


def make_backend(name: str):
    if name == "fused":
        return FusedBackend(mode=2)
    if name in FUSED_MODES:
        return FusedBackend(mode=FUSED_MODES[name])
    if name == "naive":
        return NaiveNcclBackend()
    if name == "nccl":
        from nccl_backend import NcclBackend
        return NcclBackend()
    raise ValueError(f"Unknown backend: {name}")


BACKENDS = {
    "fused": lambda: FusedBackend(mode=2),
    "fused_v0_scalar": lambda: FusedBackend(mode=0),
    "fused_v1_float4": lambda: FusedBackend(mode=1),
    "fused_v2_1kern": lambda: FusedBackend(mode=2),
    "naive": NaiveNcclBackend,
    "nccl": lambda: make_backend("nccl"),
}
