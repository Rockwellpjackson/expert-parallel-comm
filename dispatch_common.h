// dispatch_common.h
// ---------------------------------------------------------------------------
// Shared contract between the fused P2P backend and the NCCL baselines.
// Both backends include this header so output layouts stay identical.
// Keep struct Meta in sync with META_DTYPE in python/common.py.
// ---------------------------------------------------------------------------
#pragma once
#include <cstdio>
#include <cuda_runtime.h>

#define MAX_RANKS 8

// Runtime configuration. experts_per_rank is derived, not passed in.
struct Config {
    int n_ranks;      // number of GPUs
    int num_tokens;   // T, tokens per GPU
    int K;            // top-k
    int token_size;   // H, floats per token
    int num_experts;  // must be divisible by n_ranks
};

// Per-(token, choice) label that travels with each payload row.
// 12 bytes, no padding. Python mirror: dtype [('src_row','<i4'),('expert','<i4'),('weight','<f4')]
struct Meta {
    int   src_row;  // row index in the SOURCE GPU's tokens array
    int   expert;   // global expert id
    float weight;   // gate weight topk_w[src_row][choice]
};
static_assert(sizeof(Meta) == 12, "Meta must be 12 bytes to match the Python dtype");

__host__ __device__ inline int experts_per_rank(const Config& c) {
    return c.num_experts / c.n_ranks;
}
__host__ __device__ inline int expert_to_rank(int expert, int epr) {
    return expert / epr;
}

// ---------------------------------------------------------------------------
// Error handling. Every exported function returns int: 0 = OK, nonzero = error.
// We RETURN instead of abort()ing so Python gets a clean error instead of a
// dead process. Use these inside any function that returns int.
// ---------------------------------------------------------------------------
enum DispatchErr {
    DISPATCH_OK        = 0,
    DISPATCH_ERR_CUDA  = 1,
    DISPATCH_ERR_NCCL  = 2,
    DISPATCH_ERR_ARG   = 3,   // bad argument from caller
    DISPATCH_ERR_STATE = 4,   // called before init, etc.
};

#define CUDA_TRY(call) do {                                                   \
    cudaError_t _e = (call);                                                  \
    if (_e != cudaSuccess) {                                                  \
        fprintf(stderr, "[dispatch] CUDA error %s at %s:%d: %s\n",            \
                cudaGetErrorName(_e), __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return DISPATCH_ERR_CUDA;                                             \
    } } while (0)

#define ARG_CHECK(cond) do {                                                  \
    if (!(cond)) {                                                            \
        fprintf(stderr, "[dispatch] bad argument: %s at %s:%d\n",             \
                #cond, __FILE__, __LINE__);                                   \
        return DISPATCH_ERR_ARG;                                              \
    } } while (0)

// Propagate an int error code from a helper.
#define TRY(call) do { int _r = (call); if (_r != DISPATCH_OK) return _r; } while (0)
