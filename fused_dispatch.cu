#include <cuda_runtime.h>
#include <chrono>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dispatch_common.h"

typedef unsigned long long u64;

#define THREADS_PER_BLOCK 256
#ifndef DEBUG_FLAG
#define DEBUG_FLAG false
#endif
#define WAIT_MAX_SPINS 50000000LL // timeout so a bug shows up as an error not a hang
#define FUSED_MAX_BLOCKS 512      // cap grid size in persistent single-kernel mode to amortize fences

// Fused dispatch execution modes (for ablation & benchmarking):
//   0 = 3-kernel (scatter -> publish -> wait), scalar float copy
//   1 = 3-kernel (scatter -> publish -> wait), vectorized float4 copy
//   2 = 1-kernel fused (persistent scatter + publish + wait), vectorized float4 copy
enum FusedMode {
    FUSED_MODE_3KERN_SCALAR = 0,
    FUSED_MODE_3KERN_FLOAT4 = 1,
    FUSED_MODE_1KERN_FLOAT4 = 2,
};

struct DeviceContext {
    cudaStream_t stream;                // per-GPU non-blocking stream

    // input on this GPU
    float *tokens;                      // [num_tokens * token_length]
    int *topk_idx;                      // [num_tokens * K]
    float *topk_w;                      // [num_tokens * K]

    // receive side on this GPU: one lane per source GPU
    float *recv_payload[MAX_RANKS];     // each [capacity * token_length]
    Meta *recv_meta[MAX_RANKS];         // each [capacity]

    // send side on this GPU
    float **payload_table;              // [n_ranks] device array of peer recv_payload pointers
    Meta **meta_table;                  // [n_ranks] device array of peer recv_meta pointers
    int *send_count;                    // [n_ranks] local slot allocator
    u64 *recv_hdr;                      // [n_ranks] mailbox flags written by peer publish
    int *recv_count;                    // [n_ranks] counts recorded by wait
    int *wait_error;                    // [1] non-zero if wait timed out
    int *block_done;                    // [1] block completion counter for 1-kernel fused mode
    u64 **hdr_table;                    // [n_ranks] peer mailbox flag pointers

    // stage timing events (for 3-kernel breakdown: scatter, publish, wait)
    cudaEvent_t ev[4];

    // lazy-allocated combine buffers (zero overhead during dispatch-only benchmarks)
    bool combine_ready;
    float *combine_out;                 // [num_tokens * token_length]
    float *combine_recv_pay[MAX_RANKS]; // [capacity * token_length] per responder rank
    int *combine_recv_row[MAX_RANKS];   // [capacity] src_row per responder rank
    float **combine_pay_table;          // [n_ranks] peer combine_recv_pay pointers
    int **combine_row_table;            // [n_ranks] peer combine_recv_row pointers
    u64 *combine_hdr;                   // [n_ranks] combine mailbox flags
    u64 **combine_hdr_table;            // [n_ranks] peer combine mailbox pointers
    int *combine_recv_count;            // [n_ranks]
};

static DeviceContext g_ctx[MAX_RANKS];
static int g_ranks = 0, g_num_tokens = 0, g_K = 0, g_token_size = 0;
static int g_experts_per_rank = 0, g_capacity = 0;
static int g_initialized = 0;
static unsigned int g_seq = 0;
static unsigned int g_combine_seq = 0;
static int g_default_mode = FUSED_MODE_1KERN_FLOAT4;

static double now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

static void check_cuda(cudaError_t err, const char *where) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error in %s: %s\n", where, cudaGetErrorString(err));
        exit(1);
    }
}

static void *dev_alloc(size_t bytes, const char *what) {
    void *p = NULL;
    check_cuda(cudaMalloc(&p, bytes), what);
    return p;
}

static void check_launch(const char *where) {
    check_cuda(cudaGetLastError(), where);
}

// Helper: vectorized float4 copy when token_length is a multiple of 4 (16-byte aligned).
__device__ __forceinline__ void copy_row_vec(
    float *__restrict__ dst, const float *__restrict__ src, int token_length)
{
    if ((token_length & 3) == 0) {
        int vec_len = token_length >> 2;
        float4 *dst4 = reinterpret_cast<float4 *>(dst);
        const float4 *src4 = reinterpret_cast<const float4 *>(src);
        for (int i = threadIdx.x; i < vec_len; i += blockDim.x) {
            dst4[i] = src4[i];
        }
    } else {
        for (int i = threadIdx.x; i < token_length; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

// ============================================================================
// Mode 0 & Mode 1: 3-kernel dispatch (scatter -> publish -> wait)
// ============================================================================

template <bool USE_FLOAT4>
__global__ void scatter_forward_kernel(
    const float *__restrict__ tokens,
    const int *__restrict__ topk_idx,
    const float *__restrict__ topk_w,
    float *const *__restrict__ payload_lane,
    Meta *const *__restrict__ meta_lane,
    int *__restrict__ send_count,
    int num_tokens, int K, int token_length, int experts_per_rank)
{
    int pair = blockIdx.x;
    int token_t = pair / K;

    int expert_choice = topk_idx[pair];
    int dest_rank = expert_to_rank(expert_choice, experts_per_rank);

    __shared__ int slot;
    if (threadIdx.x == 0) {
        int destination_slot = atomicAdd(&send_count[dest_rank], 1);
        meta_lane[dest_rank][destination_slot] = {token_t, expert_choice, topk_w[pair]};
        slot = destination_slot;
    }
    __syncthreads();

    float *dst_row = payload_lane[dest_rank] + (size_t)slot * token_length;
    const float *src_row = tokens + (size_t)token_t * token_length;
    if constexpr (USE_FLOAT4) {
        copy_row_vec(dst_row, src_row, token_length);
    } else {
        for (int i = threadIdx.x; i < token_length; i += blockDim.x) {
            dst_row[i] = src_row[i];
        }
    }
}

// One thread per destination. Runs after scatter on the same stream.
__global__ void publish_kernel(
    u64 *const *__restrict__ hdr_table,
    int *__restrict__ send_count,
    int n_ranks, unsigned int seq)
{
    int destination = threadIdx.x;
    if (destination >= n_ranks) return;

    __threadfence_system(); // ensure prior peer writes are globally visible before header
    int cnt = atomicExch(&send_count[destination], 0);
    u64 word = ((u64)seq << 32) | (unsigned int)cnt;
    *(volatile u64 *)hdr_table[destination] = word;
    __threadfence_system();
}

// One thread per source. Spins until that source publishes this step.
__global__ void wait_kernel(
    const u64 *__restrict__ recv_hdr,
    int *__restrict__ recv_count,
    int *__restrict__ wait_error,
    int n_ranks, unsigned int seq, long long max_spins)
{
    int source = threadIdx.x;
    if (source >= n_ranks) return;

    const volatile u64 *hdr = recv_hdr + source;
    for (long long spin = 0; spin < max_spins; spin++) {
        u64 word = *hdr;
        if ((unsigned int)(word >> 32) == seq) {
            recv_count[source] = (int)(word & 0xffffffffULL);
            __threadfence_system();
            return;
        }
    }
    recv_count[source] = -1;
    *wait_error = 1;
}

// ============================================================================
// Mode 2: Single-kernel fused dispatch (scatter + publish + wait in 1 launch)
// ============================================================================
// Uses a grid-stride loop capped at FUSED_MAX_BLOCKS so every block pipelines
// float4 peer writes with zero mid-transfer fences, fences once at block exit,
// and the very last block to finish publishes headers to all peers and waits.
// Because non-last blocks exit immediately, there is zero deadlock risk at any T*K.
__global__ void fused_dispatch_single_kernel(
    const float *__restrict__ tokens,
    const int *__restrict__ topk_idx,
    const float *__restrict__ topk_w,
    float *const *__restrict__ payload_lane,
    Meta *const *__restrict__ meta_lane,
    u64 *const *__restrict__ hdr_table,
    const u64 *__restrict__ recv_hdr,
    int *__restrict__ send_count,
    int *__restrict__ recv_count,
    int *__restrict__ block_done,
    int *__restrict__ wait_error,
    int total_pairs, int K, int token_length, int experts_per_rank,
    int n_ranks, unsigned int seq, long long max_spins)
{
    __shared__ int s_slot;
    __shared__ int s_is_last;

    for (int pair = blockIdx.x; pair < total_pairs; pair += gridDim.x) {
        int token_t = pair / K;
        int expert_choice = topk_idx[pair];
        int dest_rank = expert_to_rank(expert_choice, experts_per_rank);

        if (threadIdx.x == 0) {
            int destination_slot = atomicAdd(&send_count[dest_rank], 1);
            meta_lane[dest_rank][destination_slot] = {token_t, expert_choice, topk_w[pair]};
            s_slot = destination_slot;
        }
        __syncthreads();

        float *dst_row = payload_lane[dest_rank] + (size_t)s_slot * token_length;
        const float *src_row = tokens + (size_t)token_t * token_length;
        copy_row_vec(dst_row, src_row, token_length);
        __syncthreads();
    }

    // Every thread flushes all its peer writes to system scope before signaling completion.
    __threadfence_system();
    __syncthreads();

    if (threadIdx.x == 0) {
        int finished = atomicAdd(block_done, 1) + 1;
        s_is_last = (finished == gridDim.x) ? 1 : 0;
    }
    __syncthreads();

    if (!s_is_last) return;

    // Only the last block reaches here; all other blocks on this GPU have finished and fenced.
    if (threadIdx.x == 0) {
        *block_done = 0;
    }
    if (threadIdx.x < n_ranks) {
        int dst = threadIdx.x;
        int cnt = atomicExch(&send_count[dst], 0);
        u64 word = ((u64)seq << 32) | (unsigned int)cnt;
        *(volatile u64 *)hdr_table[dst] = word;
        __threadfence_system();
    }
    __syncthreads();

    if (threadIdx.x < n_ranks) {
        int src = threadIdx.x;
        const volatile u64 *hdr = recv_hdr + src;
        bool ok = false;
        for (long long spin = 0; spin < max_spins; spin++) {
            u64 rword = *hdr;
            if ((unsigned int)(rword >> 32) == seq) {
                recv_count[src] = (int)(rword & 0xffffffffULL);
                ok = true;
                break;
            }
        }
        if (!ok) {
            recv_count[src] = -1;
            *wait_error = 1;
        }
        __threadfence_system();
    }
}

// ============================================================================
// Combine return path: weighted scatter back to source GPUs + local reduce
// ============================================================================
// Each GPU iterates over its received lanes [src = 0..n_ranks-1], multiplies
// each row by meta.weight, and writes it to src's responder lane using float4
// peer stores (zero cross-GPU atomics). After publishing & waiting, each GPU
// locally accumulates all returned rows into combine_out[src_row].
__global__ void combine_scatter_publish_kernel(
    float *const *__restrict__ local_recv_pay,   // [n_ranks] local dispatch payload lanes
    Meta *const *__restrict__ local_recv_meta,   // [n_ranks] local dispatch meta lanes
    const int *__restrict__ local_recv_count,    // [n_ranks] counts received during dispatch
    float *const *__restrict__ peer_combine_pay, // [n_ranks] peer combine_recv_pay[me]
    int *const *__restrict__ peer_combine_row,   // [n_ranks] peer combine_recv_row[me]
    u64 *const *__restrict__ combine_hdr_table,  // [n_ranks] peer combine_hdr + me
    const u64 *__restrict__ local_combine_hdr,   // [n_ranks]
    int *__restrict__ combine_recv_count,        // [n_ranks]
    int *__restrict__ block_done,
    int *__restrict__ wait_error,
    int token_length, int n_ranks, unsigned int seq, long long max_spins)
{
    // Compute total rows to send back across all source lanes
    __shared__ int s_counts[MAX_RANKS];
    __shared__ int s_prefix[MAX_RANKS + 1];
    __shared__ int s_is_last;

    if (threadIdx.x == 0) {
        int acc = 0;
        for (int r = 0; r < n_ranks; r++) {
            int c = local_recv_count[r];
            s_counts[r] = c;
            s_prefix[r] = acc;
            acc += c;
        }
        s_prefix[n_ranks] = acc;
    }
    __syncthreads();

    int total_rows = s_prefix[n_ranks];
    for (int idx = blockIdx.x; idx < total_rows; idx += gridDim.x) {
        // Find which source lane this row belongs to (n_ranks <= 8, tiny loop)
        int src = 0;
        while (src + 1 < n_ranks && idx >= s_prefix[src + 1]) src++;
        int local_slot = idx - s_prefix[src];

        Meta m = local_recv_meta[src][local_slot];
        if (threadIdx.x == 0) {
            peer_combine_row[src][local_slot] = m.src_row;
        }
        float w = m.weight;
        const float *in_row = local_recv_pay[src] + (size_t)local_slot * token_length;
        float *out_row = peer_combine_pay[src] + (size_t)local_slot * token_length;

        if ((token_length & 3) == 0) {
            int vec_len = token_length >> 2;
            const float4 *in4 = reinterpret_cast<const float4 *>(in_row);
            float4 *out4 = reinterpret_cast<float4 *>(out_row);
            for (int i = threadIdx.x; i < vec_len; i += blockDim.x) {
                float4 v = in4[i];
                v.x *= w; v.y *= w; v.z *= w; v.w *= w;
                out4[i] = v;
            }
        } else {
            for (int i = threadIdx.x; i < token_length; i += blockDim.x) {
                out_row[i] = in_row[i] * w;
            }
        }
    }

    __threadfence_system();
    __syncthreads();

    if (threadIdx.x == 0) {
        int finished = atomicAdd(block_done, 1) + 1;
        s_is_last = (finished == gridDim.x) ? 1 : 0;
    }
    __syncthreads();

    if (!s_is_last) return;

    if (threadIdx.x == 0) {
        *block_done = 0;
    }
    if (threadIdx.x < n_ranks) {
        int dst = threadIdx.x;
        u64 word = ((u64)seq << 32) | (unsigned int)s_counts[dst];
        *(volatile u64 *)combine_hdr_table[dst] = word;
        __threadfence_system();
    }
    __syncthreads();

    if (threadIdx.x < n_ranks) {
        int src = threadIdx.x;
        const volatile u64 *hdr = local_combine_hdr + src;
        bool ok = false;
        for (long long spin = 0; spin < max_spins; spin++) {
            u64 rword = *hdr;
            if ((unsigned int)(rword >> 32) == seq) {
                combine_recv_count[src] = (int)(rword & 0xffffffffULL);
                ok = true;
                break;
            }
        }
        if (!ok) {
            combine_recv_count[src] = -1;
            *wait_error = 1;
        }
        __threadfence_system();
    }
}

__global__ void combine_reduce_kernel(
    float *const *__restrict__ combine_recv_pay, // [n_ranks] local combine lanes
    int *const *__restrict__ combine_recv_row,   // [n_ranks] local src_row arrays
    const int *__restrict__ combine_recv_count,  // [n_ranks]
    float *__restrict__ combine_out,             // [num_tokens * token_length]
    int token_length, int n_ranks)
{
    __shared__ int s_prefix[MAX_RANKS + 1];
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int r = 0; r < n_ranks; r++) {
            s_prefix[r] = acc;
            acc += combine_recv_count[r];
        }
        s_prefix[n_ranks] = acc;
    }
    __syncthreads();

    int total_rows = s_prefix[n_ranks];
    for (int idx = blockIdx.x; idx < total_rows; idx += gridDim.x) {
        int responder = 0;
        while (responder + 1 < n_ranks && idx >= s_prefix[responder + 1]) responder++;
        int local_slot = idx - s_prefix[responder];

        int src_row = combine_recv_row[responder][local_slot];
        const float *in_row = combine_recv_pay[responder] + (size_t)local_slot * token_length;
        float *out_row = combine_out + (size_t)src_row * token_length;
        for (int i = threadIdx.x; i < token_length; i += blockDim.x) {
            atomicAdd(&out_row[i], in_row[i]);
        }
    }
}

// Device pointer array helper stored per device for combine_scatter_publish_kernel
struct CombinePtrArrays {
    float **local_recv_pay_arr;
    Meta **local_recv_meta_arr;
    float **local_combine_pay_arr;
    int **local_combine_row_arr;
};
static CombinePtrArrays g_comb_arr[MAX_RANKS];

static void launch_dispatch_step_internal(int mode, unsigned int seq) {
    int total_pairs = g_num_tokens * g_K;
    if (mode == FUSED_MODE_1KERN_FLOAT4) {
        int blocks = total_pairs < FUSED_MAX_BLOCKS ? total_pairs : FUSED_MAX_BLOCKS;
        for (int d = 0; d < g_ranks; d++) {
            check_cuda(cudaSetDevice(d), "fused_step: set_device");
            DeviceContext &c = g_ctx[d];
            fused_dispatch_single_kernel<<<blocks, THREADS_PER_BLOCK, 0, c.stream>>>(
                c.tokens, c.topk_idx, c.topk_w,
                c.payload_table, c.meta_table, c.hdr_table,
                c.recv_hdr, c.send_count, c.recv_count,
                c.block_done, c.wait_error,
                total_pairs, g_K, g_token_size, g_experts_per_rank,
                g_ranks, seq, WAIT_MAX_SPINS);
            check_launch("fused_dispatch_single_kernel");
        }
    } else {
        for (int d = 0; d < g_ranks; d++) {
            check_cuda(cudaSetDevice(d), "dispatch_scatter");
            DeviceContext &c = g_ctx[d];
            if (mode == FUSED_MODE_3KERN_FLOAT4) {
                scatter_forward_kernel<true><<<total_pairs, THREADS_PER_BLOCK, 0, c.stream>>>(
                    c.tokens, c.topk_idx, c.topk_w,
                    c.payload_table, c.meta_table, c.send_count,
                    g_num_tokens, g_K, g_token_size, g_experts_per_rank);
            } else {
                scatter_forward_kernel<false><<<total_pairs, THREADS_PER_BLOCK, 0, c.stream>>>(
                    c.tokens, c.topk_idx, c.topk_w,
                    c.payload_table, c.meta_table, c.send_count,
                    g_num_tokens, g_K, g_token_size, g_experts_per_rank);
            }
            check_launch("dispatch_scatter");
            if (DEBUG_FLAG) check_cuda(cudaStreamSynchronize(c.stream), "dispatch_scatter: sync");
        }
        for (int d = 0; d < g_ranks; d++) {
            check_cuda(cudaSetDevice(d), "dispatch_publish");
            DeviceContext &c = g_ctx[d];
            publish_kernel<<<1, g_ranks, 0, c.stream>>>(c.hdr_table, c.send_count, g_ranks, seq);
            check_launch("dispatch_publish");
        }
        for (int d = 0; d < g_ranks; d++) {
            check_cuda(cudaSetDevice(d), "dispatch_wait");
            DeviceContext &c = g_ctx[d];
            wait_kernel<<<1, g_ranks, 0, c.stream>>>(
                c.recv_hdr, c.recv_count, c.wait_error, g_ranks, seq, WAIT_MAX_SPINS);
            check_launch("dispatch_wait");
        }
    }
}

static void sync_streams_internal() {
    for (int d = 0; d < g_ranks; d++) {
        check_cuda(cudaSetDevice(d), "sync_all");
        check_cuda(cudaStreamSynchronize(g_ctx[d].stream), "sync_all");
    }
}

static void ensure_combine_initialized() {
    if (g_ctx[0].combine_ready) return;

    for (int d = 0; d < g_ranks; d++) {
        check_cuda(cudaSetDevice(d), "combine_init");
        DeviceContext &c = g_ctx[d];
        c.combine_out = (float *)dev_alloc((size_t)g_num_tokens * g_token_size * sizeof(float), "combine_out");
        for (int r = 0; r < g_ranks; r++) {
            c.combine_recv_pay[r] = (float *)dev_alloc((size_t)g_capacity * g_token_size * sizeof(float), "combine_recv_pay");
            c.combine_recv_row[r] = (int *)dev_alloc((size_t)g_capacity * sizeof(int), "combine_recv_row");
        }
        c.combine_pay_table = (float **)dev_alloc(g_ranks * sizeof(float *), "combine_pay_table");
        c.combine_row_table = (int **)dev_alloc(g_ranks * sizeof(int *), "combine_row_table");
        c.combine_hdr = (u64 *)dev_alloc(g_ranks * sizeof(u64), "combine_hdr");
        check_cuda(cudaMemset(c.combine_hdr, 0, g_ranks * sizeof(u64)), "zero combine_hdr");
        c.combine_hdr_table = (u64 **)dev_alloc(g_ranks * sizeof(u64 *), "combine_hdr_table");
        c.combine_recv_count = (int *)dev_alloc(g_ranks * sizeof(int), "combine_recv_count");

        g_comb_arr[d].local_recv_pay_arr = (float **)dev_alloc(g_ranks * sizeof(float *), "local_recv_pay_arr");
        g_comb_arr[d].local_recv_meta_arr = (Meta **)dev_alloc(g_ranks * sizeof(Meta *), "local_recv_meta_arr");
        g_comb_arr[d].local_combine_pay_arr = (float **)dev_alloc(g_ranks * sizeof(float *), "local_combine_pay_arr");
        g_comb_arr[d].local_combine_row_arr = (int **)dev_alloc(g_ranks * sizeof(int *), "local_combine_row_arr");
        check_cuda(cudaMemcpy(g_comb_arr[d].local_recv_pay_arr, c.recv_payload, g_ranks * sizeof(float *), cudaMemcpyHostToDevice), "copy local_recv_pay_arr");
        check_cuda(cudaMemcpy(g_comb_arr[d].local_recv_meta_arr, c.recv_meta, g_ranks * sizeof(Meta *), cudaMemcpyHostToDevice), "copy local_recv_meta_arr");
        check_cuda(cudaMemcpy(g_comb_arr[d].local_combine_pay_arr, c.combine_recv_pay, g_ranks * sizeof(float *), cudaMemcpyHostToDevice), "copy local_combine_pay_arr");
        check_cuda(cudaMemcpy(g_comb_arr[d].local_combine_row_arr, c.combine_recv_row, g_ranks * sizeof(int *), cudaMemcpyHostToDevice), "copy local_combine_row_arr");
    }

    for (int me = 0; me < g_ranks; me++) {
        float *tmp_pay[MAX_RANKS];
        int *tmp_row[MAX_RANKS];
        u64 *tmp_hdr[MAX_RANKS];
        for (int dst = 0; dst < g_ranks; dst++) {
            tmp_pay[dst] = g_ctx[dst].combine_recv_pay[me];
            tmp_row[dst] = g_ctx[dst].combine_recv_row[me];
            tmp_hdr[dst] = g_ctx[dst].combine_hdr + me;
        }
        check_cuda(cudaSetDevice(me), "combine_init: tables");
        check_cuda(cudaMemcpy(g_ctx[me].combine_pay_table, tmp_pay, g_ranks * sizeof(float *), cudaMemcpyHostToDevice), "combine_pay_table");
        check_cuda(cudaMemcpy(g_ctx[me].combine_row_table, tmp_row, g_ranks * sizeof(int *), cudaMemcpyHostToDevice), "combine_row_table");
        check_cuda(cudaMemcpy(g_ctx[me].combine_hdr_table, tmp_hdr, g_ranks * sizeof(u64 *), cudaMemcpyHostToDevice), "combine_hdr_table");
        g_ctx[me].combine_ready = true;
    }
    g_combine_seq = 0;
}

static void launch_combine_step_internal(unsigned int seq) {
    ensure_combine_initialized();
    int total_pairs = g_num_tokens * g_K;
    int blocks = total_pairs < FUSED_MAX_BLOCKS ? total_pairs : FUSED_MAX_BLOCKS;
    for (int d = 0; d < g_ranks; d++) {
        check_cuda(cudaSetDevice(d), "combine_step");
        DeviceContext &c = g_ctx[d];
        check_cuda(cudaMemsetAsync(c.combine_out, 0, (size_t)g_num_tokens * g_token_size * sizeof(float), c.stream), "zero combine_out");
        combine_scatter_publish_kernel<<<blocks, THREADS_PER_BLOCK, 0, c.stream>>>(
            g_comb_arr[d].local_recv_pay_arr,
            g_comb_arr[d].local_recv_meta_arr,
            c.recv_count,
            c.combine_pay_table,
            c.combine_row_table,
            c.combine_hdr_table,
            c.combine_hdr,
            c.combine_recv_count,
            c.block_done,
            c.wait_error,
            g_token_size, g_ranks, seq, WAIT_MAX_SPINS);
        check_launch("combine_scatter_publish_kernel");
    }
    for (int d = 0; d < g_ranks; d++) {
        check_cuda(cudaSetDevice(d), "combine_reduce");
        DeviceContext &c = g_ctx[d];
        combine_reduce_kernel<<<blocks, THREADS_PER_BLOCK, 0, c.stream>>>(
            g_comb_arr[d].local_combine_pay_arr,
            g_comb_arr[d].local_combine_row_arr,
            c.combine_recv_count,
            c.combine_out,
            g_token_size, g_ranks);
        check_launch("combine_reduce_kernel");
    }
}

extern "C" {

void dispatch_free();

void set_inputs(int device, const float *tokens, const int *topk_idx, const float *topk_w) {
    check_cuda(cudaSetDevice(device), "set_inputs");
    DeviceContext &c = g_ctx[device];
    size_t pairs = (size_t)g_num_tokens * g_K;

    check_cuda(cudaMemcpy(c.tokens, tokens, (size_t)g_num_tokens * g_token_size * sizeof(float),
                          cudaMemcpyHostToDevice), "set_inputs: tokens");
    check_cuda(cudaMemcpy(c.topk_idx, topk_idx, pairs * sizeof(int),
                          cudaMemcpyHostToDevice), "set_inputs: topk_idx");
    check_cuda(cudaMemcpy(c.topk_w, topk_w, pairs * sizeof(float),
                          cudaMemcpyHostToDevice), "set_inputs: topk_w");
}

void read_lane(int device, int src, int count, float *payload_out, Meta *meta_out) {
    if (count < 0 || count > g_capacity) {
        fprintf(stderr, "read_lane: count %d exceeds capacity %d\n", count, g_capacity);
        exit(1);
    }
    if (count == 0) return;
    check_cuda(cudaSetDevice(device), "read_lane");
    DeviceContext &c = g_ctx[device];

    check_cuda(cudaMemcpy(payload_out, c.recv_payload[src], (size_t)count * g_token_size * sizeof(float),
                          cudaMemcpyDeviceToHost), "read_lane: payload");
    check_cuda(cudaMemcpy(meta_out, c.recv_meta[src], (size_t)count * sizeof(Meta),
                          cudaMemcpyDeviceToHost), "read_lane: meta");
}

void read_send_counts(int device, int *out) {
    check_cuda(cudaSetDevice(device), "read_send_counts");
    check_cuda(cudaMemcpy(out, g_ctx[device].send_count, g_ranks * sizeof(int),
                          cudaMemcpyDeviceToHost), "read_send_counts");
}

void reset_counts(int device) {
    check_cuda(cudaSetDevice(device), "reset_counts");
    check_cuda(cudaMemset(g_ctx[device].send_count, 0, g_ranks * sizeof(int)), "reset_counts");
}

void dispatch_set_mode(int mode) {
    g_default_mode = mode;
}

void dispatch_init(int n_ranks, int num_tokens, int K, int token_size, int num_experts) {
    if (n_ranks < 1 || n_ranks > MAX_RANKS || num_experts % n_ranks != 0) {
        fprintf(stderr, "dispatch_init: bad n_ranks or num_experts\n");
        exit(1);
    }
    if (g_initialized) {
        dispatch_free();
    }
    g_ranks = n_ranks;
    g_num_tokens = num_tokens;
    g_K = K;
    g_token_size = token_size;
    g_experts_per_rank = num_experts / n_ranks;
    g_capacity = num_tokens * K;
    g_seq = 0;
    g_combine_seq = 0;

    // Peer access, both directions for every pair.
    for (int d = 0; d < n_ranks; d++) {
        check_cuda(cudaSetDevice(d), "init: set_device");
        for (int p = 0; p < n_ranks; p++) {
            if (p == d) continue;
            cudaError_t err = cudaDeviceEnablePeerAccess(p, 0);
            if (err == cudaErrorPeerAccessAlreadyEnabled) {
                cudaGetLastError();
            } else {
                check_cuda(err, "init: enable peer access");
            }
        }
    }

    size_t pairs = (size_t)num_tokens * K;
    for (int d = 0; d < n_ranks; d++) {
        check_cuda(cudaSetDevice(d), "init: set_device");
        DeviceContext &c = g_ctx[d];
        memset(&c, 0, sizeof(c));
        check_cuda(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking), "init: stream");
        for (int i = 0; i < 4; i++) {
            check_cuda(cudaEventCreate(&c.ev[i]), "init: event");
        }

        c.tokens = (float *)dev_alloc((size_t)num_tokens * token_size * sizeof(float), "tokens");
        c.topk_idx = (int *)dev_alloc(pairs * sizeof(int), "topk_idx");
        c.topk_w = (float *)dev_alloc(pairs * sizeof(float), "topk_w");

        for (int src = 0; src < n_ranks; src++) {
            c.recv_payload[src] = (float *)dev_alloc((size_t)g_capacity * token_size * sizeof(float), "recv_payload");
            c.recv_meta[src] = (Meta *)dev_alloc((size_t)g_capacity * sizeof(Meta), "recv_meta");
        }

        c.send_count = (int *)dev_alloc(n_ranks * sizeof(int), "send_count");
        check_cuda(cudaMemset(c.send_count, 0, n_ranks * sizeof(int)), "zero send_count");

        c.payload_table = (float **)dev_alloc(n_ranks * sizeof(float *), "payload_table");
        c.meta_table = (Meta **)dev_alloc(n_ranks * sizeof(Meta *), "meta_table");

        c.recv_hdr = (u64 *)dev_alloc(n_ranks * sizeof(u64), "recv_hdr");
        check_cuda(cudaMemset(c.recv_hdr, 0, n_ranks * sizeof(u64)), "zero recv_hdr");
        c.recv_count = (int *)dev_alloc(n_ranks * sizeof(int), "recv_count");
        c.wait_error = (int *)dev_alloc(sizeof(int), "wait_error");
        check_cuda(cudaMemset(c.wait_error, 0, sizeof(int)), "zero wait_error");
        c.block_done = (int *)dev_alloc(sizeof(int), "block_done");
        check_cuda(cudaMemset(c.block_done, 0, sizeof(int)), "zero block_done");
        c.hdr_table = (u64 **)dev_alloc(n_ranks * sizeof(u64 *), "hdr_table");
    }

    for (int me = 0; me < n_ranks; me++) {
        float *tmp_payload[MAX_RANKS];
        Meta *tmp_meta[MAX_RANKS];
        u64 *tmp_hdr[MAX_RANKS];
        for (int dst = 0; dst < n_ranks; dst++) {
            tmp_payload[dst] = g_ctx[dst].recv_payload[me];
            tmp_meta[dst] = g_ctx[dst].recv_meta[me];
            tmp_hdr[dst] = g_ctx[dst].recv_hdr + me;
        }
        check_cuda(cudaSetDevice(me), "init: fill tables");
        check_cuda(cudaMemcpy(g_ctx[me].payload_table, tmp_payload,
                              n_ranks * sizeof(float *), cudaMemcpyHostToDevice), "fill payload table");
        check_cuda(cudaMemcpy(g_ctx[me].meta_table, tmp_meta,
                              n_ranks * sizeof(Meta *), cudaMemcpyHostToDevice), "fill meta_table");
        check_cuda(cudaMemcpy(g_ctx[me].hdr_table, tmp_hdr,
                              n_ranks * sizeof(u64 *), cudaMemcpyHostToDevice), "fill hdr_table");
    }
    g_initialized = 1;
}

void dispatch_free() {
    if (!g_initialized) return;

    for (int d = 0; d < g_ranks; d++) {
        check_cuda(cudaSetDevice(d), "dispatch_free");
        check_cuda(cudaDeviceSynchronize(), "dispatch_free: sync");
    }

    for (int d = 0; d < g_ranks; d++) {
        check_cuda(cudaSetDevice(d), "dispatch_free");
        DeviceContext &c = g_ctx[d];
        cudaFree(c.tokens); cudaFree(c.topk_idx); cudaFree(c.topk_w);
        for (int src = 0; src < g_ranks; src++) {
            cudaFree(c.recv_payload[src]);
            cudaFree(c.recv_meta[src]);
        }
        cudaFree(c.payload_table); cudaFree(c.meta_table); cudaFree(c.hdr_table);
        cudaFree(c.send_count); cudaFree(c.recv_hdr);
        cudaFree(c.recv_count); cudaFree(c.wait_error); cudaFree(c.block_done);
        for (int i = 0; i < 4; i++) {
            if (c.ev[i]) cudaEventDestroy(c.ev[i]);
        }
        if (c.combine_ready) {
            cudaFree(c.combine_out);
            for (int r = 0; r < g_ranks; r++) {
                cudaFree(c.combine_recv_pay[r]);
                cudaFree(c.combine_recv_row[r]);
            }
            cudaFree(c.combine_pay_table); cudaFree(c.combine_row_table);
            cudaFree(c.combine_hdr); cudaFree(c.combine_hdr_table);
            cudaFree(c.combine_recv_count);
            cudaFree(g_comb_arr[d].local_recv_pay_arr);
            cudaFree(g_comb_arr[d].local_recv_meta_arr);
            cudaFree(g_comb_arr[d].local_combine_pay_arr);
            cudaFree(g_comb_arr[d].local_combine_row_arr);
            memset(&g_comb_arr[d], 0, sizeof(g_comb_arr[d]));
        }
        if (c.stream) cudaStreamDestroy(c.stream);
        memset(&c, 0, sizeof(c));
    }
    g_initialized = 0;
}

// Legacy per-stage API (kept for compatibility with existing Python callers)
void dispatch_scatter(int device) {
    check_cuda(cudaSetDevice(device), "dispatch_scatter");
    DeviceContext &c = g_ctx[device];
    dim3 blocks(g_num_tokens * g_K);
    dim3 threads(THREADS_PER_BLOCK);
    scatter_forward_kernel<true><<<blocks, threads, 0, c.stream>>>(
        c.tokens, c.topk_idx, c.topk_w,
        c.payload_table, c.meta_table, c.send_count,
        g_num_tokens, g_K, g_token_size, g_experts_per_rank);
    check_launch("dispatch_scatter");
    if (DEBUG_FLAG) check_cuda(cudaStreamSynchronize(c.stream), "dispatch_scatter: sync");
}

void dispatch_publish(int device, unsigned int seq) {
    check_cuda(cudaSetDevice(device), "dispatch_publish");
    DeviceContext &c = g_ctx[device];
    publish_kernel<<<1, g_ranks, 0, c.stream>>>(c.hdr_table, c.send_count, g_ranks, seq);
    check_launch("dispatch_publish");
}

void dispatch_wait(int device, unsigned int seq) {
    check_cuda(cudaSetDevice(device), "dispatch_wait");
    DeviceContext &c = g_ctx[device];
    wait_kernel<<<1, g_ranks, 0, c.stream>>>(
        c.recv_hdr, c.recv_count, c.wait_error, g_ranks, seq, WAIT_MAX_SPINS);
    check_launch("dispatch_wait");
}

void dispatch_sync_all() {
    sync_streams_internal();
}

// New C-side step & timed-loop API (no Python/ctypes per-step overhead)
void dispatch_step_mode(int mode) {
    g_seq++;
    launch_dispatch_step_internal(mode, g_seq);
    sync_streams_internal();
}

void dispatch_run_steps(int n_iters, int mode, double *lat_us) {
    int m = (mode < 0) ? g_default_mode : mode;
    for (int i = 0; i < n_iters; i++) {
        g_seq++;
        double t0 = now_us();
        launch_dispatch_step_internal(m, g_seq);
        sync_streams_internal();
        lat_us[i] = now_us() - t0;
    }
}

// Per-stage GPU timing for the 3-kernel fused version: [n_iters][3] = {scatter, publish, wait} (us)
void dispatch_run_steps_staged(int n_iters, int use_float4, float *stage_us) {
    int total_pairs = g_num_tokens * g_K;
    for (int i = 0; i < n_iters; i++) {
        g_seq++;
        for (int d = 0; d < g_ranks; d++) {
            check_cuda(cudaSetDevice(d), "staged: scatter");
            DeviceContext &c = g_ctx[d];
            check_cuda(cudaEventRecord(c.ev[0], c.stream), "ev0");
            if (use_float4) {
                scatter_forward_kernel<true><<<total_pairs, THREADS_PER_BLOCK, 0, c.stream>>>(
                    c.tokens, c.topk_idx, c.topk_w,
                    c.payload_table, c.meta_table, c.send_count,
                    g_num_tokens, g_K, g_token_size, g_experts_per_rank);
            } else {
                scatter_forward_kernel<false><<<total_pairs, THREADS_PER_BLOCK, 0, c.stream>>>(
                    c.tokens, c.topk_idx, c.topk_w,
                    c.payload_table, c.meta_table, c.send_count,
                    g_num_tokens, g_K, g_token_size, g_experts_per_rank);
            }
            check_cuda(cudaEventRecord(c.ev[1], c.stream), "ev1");
        }
        for (int d = 0; d < g_ranks; d++) {
            check_cuda(cudaSetDevice(d), "staged: publish");
            DeviceContext &c = g_ctx[d];
            publish_kernel<<<1, g_ranks, 0, c.stream>>>(c.hdr_table, c.send_count, g_ranks, g_seq);
            check_cuda(cudaEventRecord(c.ev[2], c.stream), "ev2");
        }
        for (int d = 0; d < g_ranks; d++) {
            check_cuda(cudaSetDevice(d), "staged: wait");
            DeviceContext &c = g_ctx[d];
            wait_kernel<<<1, g_ranks, 0, c.stream>>>(
                c.recv_hdr, c.recv_count, c.wait_error, g_ranks, g_seq, WAIT_MAX_SPINS);
            check_cuda(cudaEventRecord(c.ev[3], c.stream), "ev3");
        }
        sync_streams_internal();

        for (int s = 0; s < 3; s++) {
            float max_ms = 0.0f;
            for (int d = 0; d < g_ranks; d++) {
                float ms = 0.0f;
                check_cuda(cudaEventElapsedTime(&ms, g_ctx[d].ev[s], g_ctx[d].ev[s + 1]), "elapsed");
                if (ms > max_ms) max_ms = ms;
            }
            stage_us[i * 3 + s] = max_ms * 1000.0f;
        }
    }
}

// Combine API
void combine_step() {
    g_combine_seq++;
    launch_combine_step_internal(g_combine_seq);
    sync_streams_internal();
}

void combine_run_steps(int n_iters, double *lat_us) {
    ensure_combine_initialized();
    for (int i = 0; i < n_iters; i++) {
        g_combine_seq++;
        double t0 = now_us();
        launch_combine_step_internal(g_combine_seq);
        sync_streams_internal();
        lat_us[i] = now_us() - t0;
    }
}

void read_combine_out(int device, float *out) {
    check_cuda(cudaSetDevice(device), "read_combine_out");
    check_cuda(cudaMemcpy(out, g_ctx[device].combine_out,
                          (size_t)g_num_tokens * g_token_size * sizeof(float),
                          cudaMemcpyDeviceToHost), "read_combine_out");
}

int read_recv_counts(int device, int *out) {
    int err = 0;
    check_cuda(cudaSetDevice(device), "read_recv_counts");
    check_cuda(cudaMemcpy(out, g_ctx[device].recv_count, g_ranks * sizeof(int),
                          cudaMemcpyDeviceToHost), "read_recv_counts");
    check_cuda(cudaMemcpy(&err, g_ctx[device].wait_error, sizeof(int),
                          cudaMemcpyDeviceToHost), "read_recv_counts: error flag");
    return err;
}

int get_cuda_device_count() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count;
}

} // extern "C"
