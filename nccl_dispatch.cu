// nccl_dispatch.cu
// ---------------------------------------------------------------------------
// Full NCCL baseline for MoE token dispatch: the "standard pipeline".
//
// One full dispatch step, per GPU (rank r):
//   1. COUNT       count_kernel: per-block shared histogram of (t, k) -> dst
//   2. COUNT_XCHG  ncclSend/ncclRecv of 1 int per peer + async D2H to pinned host mem
//   3. HOST_SYNC   sync_all() + host prefix sums -> send_off[], recv_off[], recv_total
//   4. PACK        pack_kernel: contiguous per-dst packing with inline 16B meta (float4)
//   5. A2A         grouped ncclSend/ncclRecv (1 message/peer, skips 0-byte transfers)
//   6. UNPACK      unpack_kernel: split received rows into payload_out + meta_out (float4)
// ---------------------------------------------------------------------------
#include <nccl.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include "dispatch_common.h"

#define NCCL_TRY(call) do {                                                   \
    ncclResult_t _r = (call);                                                 \
    if (_r != ncclSuccess) {                                                  \
        fprintf(stderr, "[dispatch] NCCL error %d at %s:%d: %s\n",            \
                (int)_r, __FILE__, __LINE__, ncclGetErrorString(_r));         \
        return DISPATCH_ERR_NCCL;                                             \
    } } while (0)

static const int META_WORDS = 4;  // src_row, expert, weight, pad (16 bytes -> float4 aligned)
static const int THREADS_PER_BLOCK = 256;

enum Stage {
    STAGE_COUNT = 0,
    STAGE_COUNT_XCHG,
    STAGE_HOST_SYNC,
    STAGE_PACK,
    STAGE_A2A,
    STAGE_UNPACK,
    N_STAGES
};

struct RankState {
    bool         initialized;
    int          device;
    ncclComm_t   comm;
    cudaStream_t stream;          // non-blocking stream per communicator

    // inputs (device)
    float* d_tokens;              // [T][H]
    int*   d_topk_idx;            // [T][K]
    float* d_topk_w;              // [T][K]

    // counting
    int* d_send_counts;           // [n_ranks]
    int* d_recv_counts;           // [n_ranks]
    int* d_cursor;                // [n_ranks]
    int* h_send_counts;           // [n_ranks] pinned host memory
    int* h_recv_counts;           // [n_ranks] pinned host memory

    // host-side prefix sums computed after mid-step sync
    int send_off[MAX_RANKS];
    int recv_off[MAX_RANKS];
    int recv_total;

    // transfer buffers (rows of g_row_words floats)
    float* d_sendbuf;             // [T*K][row_words]
    float* d_recvbuf;             // [n_ranks*T*K][row_words]

    // final outputs, lane-contiguous: lane s = [recv_off[s], recv_off[s] + h_recv_counts[s])
    float* d_payload_out;         // [n_ranks*T*K][H]
    Meta*  d_meta_out;            // [n_ranks*T*K]

    cudaEvent_t ev[N_STAGES + 1]; // 7 events -> 6 stage durations
};

static Config    g_cfg;
static bool      g_cfg_set = false;
static int       g_row_words = 0;   // H + META_WORDS
static RankState g_rank[MAX_RANKS];

static double now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

static int validate_config(const Config& c) {
    ARG_CHECK(c.n_ranks >= 1 && c.n_ranks <= MAX_RANKS);
    ARG_CHECK(c.num_tokens >= 1);
    ARG_CHECK(c.K >= 1);
    ARG_CHECK(c.token_size >= 1);
    ARG_CHECK(c.num_experts >= c.n_ranks);
    ARG_CHECK(c.num_experts % c.n_ranks == 0);
    ARG_CHECK(c.K <= c.num_experts);
    int ndev = 0;
    CUDA_TRY(cudaGetDeviceCount(&ndev));
    ARG_CHECK(c.n_ranks <= ndev);
    return DISPATCH_OK;
}

static int check_rank(int r) {
    if (!g_cfg_set) return DISPATCH_ERR_STATE;
    ARG_CHECK(r >= 0 && r < g_cfg.n_ranks);
    if (!g_rank[r].initialized) return DISPATCH_ERR_STATE;
    return DISPATCH_OK;
}

static int use_device(int r) {
    CUDA_TRY(cudaSetDevice(g_rank[r].device));
    return DISPATCH_OK;
}

static int sync_all() {
    for (int r = 0; r < g_cfg.n_ranks; r++) {
        TRY(use_device(r));
        CUDA_TRY(cudaStreamSynchronize(g_rank[r].stream));
    }
    return DISPATCH_OK;
}

// ---------------------------------------------------------------------------
// Resource allocation
// ---------------------------------------------------------------------------
static int alloc_rank_resources(int r) {
    RankState& s = g_rank[r];
    TRY(use_device(r));
    CUDA_TRY(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));

    size_t N = (size_t)g_cfg.n_ranks;
    size_t T = (size_t)g_cfg.num_tokens;
    size_t K = (size_t)g_cfg.K;
    size_t H = (size_t)g_cfg.token_size;
    size_t pairs = T * K;
    size_t cap = N * pairs;
    size_t rw = (size_t)g_row_words;

    CUDA_TRY(cudaMalloc(&s.d_tokens,      T * H * sizeof(float)));
    CUDA_TRY(cudaMalloc(&s.d_topk_idx,    pairs * sizeof(int)));
    CUDA_TRY(cudaMalloc(&s.d_topk_w,      pairs * sizeof(float)));

    CUDA_TRY(cudaMalloc(&s.d_send_counts, N * sizeof(int)));
    CUDA_TRY(cudaMalloc(&s.d_recv_counts, N * sizeof(int)));
    CUDA_TRY(cudaMalloc(&s.d_cursor,      N * sizeof(int)));
    CUDA_TRY(cudaMallocHost(&s.h_send_counts, N * sizeof(int)));
    CUDA_TRY(cudaMallocHost(&s.h_recv_counts, N * sizeof(int)));
    memset(s.h_send_counts, 0, N * sizeof(int));
    memset(s.h_recv_counts, 0, N * sizeof(int));

    CUDA_TRY(cudaMalloc(&s.d_sendbuf,     pairs * rw * sizeof(float)));
    CUDA_TRY(cudaMalloc(&s.d_recvbuf,     cap * rw * sizeof(float)));
    CUDA_TRY(cudaMalloc(&s.d_payload_out, cap * H * sizeof(float)));
    CUDA_TRY(cudaMalloc(&s.d_meta_out,    cap * sizeof(Meta)));

    for (int i = 0; i <= N_STAGES; i++) {
        CUDA_TRY(cudaEventCreate(&s.ev[i]));
    }
    return DISPATCH_OK;
}

static int free_rank_resources(int r) {
    RankState& s = g_rank[r];
    CUDA_TRY(cudaSetDevice(s.device));
    if (s.stream) cudaStreamSynchronize(s.stream);
    cudaFree(s.d_tokens);      cudaFree(s.d_topk_idx);    cudaFree(s.d_topk_w);
    cudaFree(s.d_send_counts); cudaFree(s.d_recv_counts); cudaFree(s.d_cursor);
    cudaFreeHost(s.h_send_counts); cudaFreeHost(s.h_recv_counts);
    cudaFree(s.d_sendbuf);     cudaFree(s.d_recvbuf);
    cudaFree(s.d_payload_out); cudaFree(s.d_meta_out);
    for (int i = 0; i <= N_STAGES; i++) if (s.ev[i]) cudaEventDestroy(s.ev[i]);
    if (s.stream) cudaStreamDestroy(s.stream);
    memset(&s, 0, sizeof(s));
    return DISPATCH_OK;
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// Per-block shared-memory histogram -> one global atomicAdd per (block, rank).
__global__ void count_kernel(const int* __restrict__ topk_idx, int total_pairs, int epr,
                             int n_ranks, int* __restrict__ send_counts) {
    __shared__ int s_hist[MAX_RANKS];
    if (threadIdx.x < n_ranks) {
        s_hist[threadIdx.x] = 0;
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int p = idx; p < total_pairs; p += stride) {
        int dst = expert_to_rank(topk_idx[p], epr);
        atomicAdd(&s_hist[dst], 1);
    }
    __syncthreads();

    if (threadIdx.x < n_ranks && s_hist[threadIdx.x] > 0) {
        atomicAdd(&send_counts[threadIdx.x], s_hist[threadIdx.x]);
    }
}

// One block per (t, k) pair: packs payload + 4-word meta into contiguous dst regions.
__global__ void pack_kernel(const float* __restrict__ tokens, const int* __restrict__ topk_idx,
                            const float* __restrict__ topk_w, const int* __restrict__ send_counts,
                            int* __restrict__ cursor, int K, int H, int epr, int n_ranks,
                            int row_words, float* __restrict__ sendbuf) {
    int pair = blockIdx.x;
    int t = pair / K;
    int e = topk_idx[pair];
    int dst = expert_to_rank(e, epr);

    __shared__ int s_row;
    if (threadIdx.x == 0) {
        int off = 0;
        for (int r = 0; r < dst; r++) {
            off += send_counts[r];
        }
        int slot = atomicAdd(&cursor[dst], 1);
        s_row = off + slot;
    }
    __syncthreads();

    const float* src_ptr = tokens + (size_t)t * H;
    float* dst_ptr = sendbuf + (size_t)s_row * row_words;

    if ((H & 3) == 0) {
        int vec_len = H >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src_ptr);
        float4* dst4 = reinterpret_cast<float4*>(dst_ptr);
        for (int i = threadIdx.x; i < vec_len; i += blockDim.x) {
            dst4[i] = src4[i];
        }
    } else {
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            dst_ptr[i] = src_ptr[i];
        }
    }

    if (threadIdx.x == 0) {
        dst_ptr[H + 0] = __int_as_float(t);
        dst_ptr[H + 1] = __int_as_float(e);
        dst_ptr[H + 2] = topk_w[pair];
        dst_ptr[H + 3] = 0.0f;
    }
}

// One block per received row: splits packed row into payload_out + meta_out.
__global__ void unpack_kernel(const float* __restrict__ recvbuf, int n_rows, int H, int row_words,
                              float* __restrict__ payload_out, Meta* __restrict__ meta_out) {
    int row = blockIdx.x;
    if (row >= n_rows) return;

    const float* src_ptr = recvbuf + (size_t)row * row_words;
    float* dst_ptr = payload_out + (size_t)row * H;

    if ((H & 3) == 0) {
        int vec_len = H >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src_ptr);
        float4* dst4 = reinterpret_cast<float4*>(dst_ptr);
        for (int i = threadIdx.x; i < vec_len; i += blockDim.x) {
            dst4[i] = src4[i];
        }
    } else {
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            dst_ptr[i] = src_ptr[i];
        }
    }

    if (threadIdx.x == 0) {
        Meta m;
        m.src_row = __float_as_int(src_ptr[H + 0]);
        m.expert  = __float_as_int(src_ptr[H + 1]);
        m.weight  = src_ptr[H + 2];
        meta_out[row] = m;
    }
}

// ---------------------------------------------------------------------------
// Per-rank stage functions
// ---------------------------------------------------------------------------

static int enqueue_count(int r) {
    TRY(use_device(r));
    RankState& s = g_rank[r];
    CUDA_TRY(cudaMemsetAsync(s.d_send_counts, 0, g_cfg.n_ranks * sizeof(int), s.stream));
    CUDA_TRY(cudaMemsetAsync(s.d_cursor,      0, g_cfg.n_ranks * sizeof(int), s.stream));
    int total_pairs = g_cfg.num_tokens * g_cfg.K;
    int blocks = (total_pairs + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    if (blocks > 512) blocks = 512;
    count_kernel<<<blocks, THREADS_PER_BLOCK, 0, s.stream>>>(
        s.d_topk_idx, total_pairs, experts_per_rank(g_cfg), g_cfg.n_ranks, s.d_send_counts);
    CUDA_TRY(cudaGetLastError());
    return DISPATCH_OK;
}

static int enqueue_counts_exchange(int r) {
    RankState& s = g_rank[r];
    for (int p = 0; p < g_cfg.n_ranks; p++) {
        NCCL_TRY(ncclSend(s.d_send_counts + p, 1, ncclInt32, p, s.comm, s.stream));
        NCCL_TRY(ncclRecv(s.d_recv_counts + p, 1, ncclInt32, p, s.comm, s.stream));
    }
    return DISPATCH_OK;
}

static int enqueue_counts_d2h(int r) {
    TRY(use_device(r));
    RankState& s = g_rank[r];
    CUDA_TRY(cudaMemcpyAsync(s.h_send_counts, s.d_send_counts,
                             g_cfg.n_ranks * sizeof(int), cudaMemcpyDeviceToHost, s.stream));
    CUDA_TRY(cudaMemcpyAsync(s.h_recv_counts, s.d_recv_counts,
                             g_cfg.n_ranks * sizeof(int), cudaMemcpyDeviceToHost, s.stream));
    return DISPATCH_OK;
}

static int host_compute_offsets(int r) {
    RankState& s = g_rank[r];
    int send_acc = 0;
    int recv_acc = 0;
    for (int p = 0; p < g_cfg.n_ranks; p++) {
        s.send_off[p] = send_acc;
        send_acc += s.h_send_counts[p];
        s.recv_off[p] = recv_acc;
        recv_acc += s.h_recv_counts[p];
    }
    s.recv_total = recv_acc;
    int max_cap = g_cfg.n_ranks * g_cfg.num_tokens * g_cfg.K;
    if (recv_acc > max_cap || send_acc != g_cfg.num_tokens * g_cfg.K) {
        fprintf(stderr, "[dispatch] bad count totals on rank %d: send=%d recv=%d cap=%d\n",
                r, send_acc, recv_acc, max_cap);
        return DISPATCH_ERR_STATE;
    }
    return DISPATCH_OK;
}

static int enqueue_pack(int r) {
    TRY(use_device(r));
    RankState& s = g_rank[r];
    int total_pairs = g_cfg.num_tokens * g_cfg.K;
    pack_kernel<<<total_pairs, THREADS_PER_BLOCK, 0, s.stream>>>(
        s.d_tokens, s.d_topk_idx, s.d_topk_w, s.d_send_counts, s.d_cursor,
        g_cfg.K, g_cfg.token_size, experts_per_rank(g_cfg), g_cfg.n_ranks,
        g_row_words, s.d_sendbuf);
    CUDA_TRY(cudaGetLastError());
    return DISPATCH_OK;
}

static int enqueue_payload_exchange(int r) {
    RankState& s = g_rank[r];
    size_t rw = (size_t)g_row_words;
    for (int p = 0; p < g_cfg.n_ranks; p++) {
        int sc = s.h_send_counts[p];
        int rc = s.h_recv_counts[p];
        if (sc > 0) {
            NCCL_TRY(ncclSend(s.d_sendbuf + (size_t)s.send_off[p] * rw,
                              (size_t)sc * rw, ncclFloat32, p, s.comm, s.stream));
        }
        if (rc > 0) {
            NCCL_TRY(ncclRecv(s.d_recvbuf + (size_t)s.recv_off[p] * rw,
                              (size_t)rc * rw, ncclFloat32, p, s.comm, s.stream));
        }
    }
    return DISPATCH_OK;
}

static int enqueue_unpack(int r) {
    TRY(use_device(r));
    RankState& s = g_rank[r];
    if (s.recv_total == 0) return DISPATCH_OK;
    unpack_kernel<<<s.recv_total, THREADS_PER_BLOCK, 0, s.stream>>>(
        s.d_recvbuf, s.recv_total, g_cfg.token_size, g_row_words,
        s.d_payload_out, s.d_meta_out);
    CUDA_TRY(cudaGetLastError());
    return DISPATCH_OK;
}

static int record_ev_all(int ev_idx) {
    for (int r = 0; r < g_cfg.n_ranks; r++) {
        TRY(use_device(r));
        CUDA_TRY(cudaEventRecord(g_rank[r].ev[ev_idx], g_rank[r].stream));
    }
    return DISPATCH_OK;
}

// ---------------------------------------------------------------------------
// Exported C API
// ---------------------------------------------------------------------------
extern "C" {

int nccl_finalize();

int nccl_get_version(int* out) {
    ARG_CHECK(out != nullptr);
    NCCL_TRY(ncclGetVersion(out));
    return DISPATCH_OK;
}

int nccl_init(int n_ranks, int num_tokens, int K, int token_size, int num_experts) {
    if (g_cfg_set) nccl_finalize();
    Config c = {n_ranks, num_tokens, K, token_size, num_experts};
    TRY(validate_config(c));
    g_cfg = c;
    g_cfg_set = true;
    g_row_words = token_size + META_WORDS;
    memset(g_rank, 0, sizeof(g_rank));
    for (int r = 0; r < n_ranks; r++) g_rank[r].device = r;

    ncclUniqueId id;
    ncclResult_t nr = ncclGetUniqueId(&id);
    if (nr != ncclSuccess) { nccl_finalize(); return DISPATCH_ERR_NCCL; }

    nr = ncclGroupStart();
    if (nr != ncclSuccess) { nccl_finalize(); return DISPATCH_ERR_NCCL; }

    int rc = DISPATCH_OK;
    for (int r = 0; r < n_ranks; r++) {
        cudaError_t ce = cudaSetDevice(g_rank[r].device);
        if (ce != cudaSuccess) { rc = DISPATCH_ERR_CUDA; break; }
        nr = ncclCommInitRank(&g_rank[r].comm, n_ranks, id, r);
        if (nr != ncclSuccess) { rc = DISPATCH_ERR_NCCL; break; }
    }
    ncclResult_t ge = ncclGroupEnd();
    if (rc != DISPATCH_OK || ge != ncclSuccess) {
        nccl_finalize();
        return (rc != DISPATCH_OK) ? rc : DISPATCH_ERR_NCCL;
    }

    for (int r = 0; r < n_ranks; r++) {
        rc = alloc_rank_resources(r);
        if (rc != DISPATCH_OK) {
            nccl_finalize();
            return rc;
        }
        g_rank[r].initialized = true;
    }
    return DISPATCH_OK;
}

int nccl_get_unique_id(char* out, int out_len) {
    ARG_CHECK(out != nullptr && out_len >= (int)sizeof(ncclUniqueId));
    ncclUniqueId id;
    NCCL_TRY(ncclGetUniqueId(&id));
    memcpy(out, &id, sizeof(id));
    return DISPATCH_OK;
}

int nccl_init_rank(int rank, int n_ranks, int num_tokens, int K, int token_size,
                   int num_experts, const char* id_bytes) {
    (void)rank; (void)n_ranks; (void)num_tokens; (void)K; (void)token_size;
    (void)num_experts; (void)id_bytes;
    return DISPATCH_ERR_STATE;
}

int nccl_set_inputs(int device, const float* tokens, const int* topk_idx, const float* topk_w) {
    TRY(check_rank(device));
    ARG_CHECK(tokens && topk_idx && topk_w);
    RankState& s = g_rank[device];
    size_t T = (size_t)g_cfg.num_tokens, K = (size_t)g_cfg.K, H = (size_t)g_cfg.token_size;
    TRY(use_device(device));
    CUDA_TRY(cudaMemcpy(s.d_tokens,   tokens,   T * H * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(s.d_topk_idx, topk_idx, T * K * sizeof(int),   cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(s.d_topk_w,   topk_w,   T * K * sizeof(float), cudaMemcpyHostToDevice));
    return DISPATCH_OK;
}

static int nccl_step_impl(bool record_events) {
    if (!g_cfg_set) return DISPATCH_ERR_STATE;

    if (record_events) TRY(record_ev_all(0));
    for (int r = 0; r < g_cfg.n_ranks; r++) TRY(enqueue_count(r));
    if (record_events) TRY(record_ev_all(1));

    NCCL_TRY(ncclGroupStart());
    int rc = DISPATCH_OK;
    for (int r = 0; r < g_cfg.n_ranks; r++) {
        rc = enqueue_counts_exchange(r);
        if (rc != DISPATCH_OK) break;
    }
    ncclResult_t ge = ncclGroupEnd();
    if (rc != DISPATCH_OK) return rc;
    if (ge != ncclSuccess) return DISPATCH_ERR_NCCL;

    for (int r = 0; r < g_cfg.n_ranks; r++) TRY(enqueue_counts_d2h(r));
    if (record_events) TRY(record_ev_all(2));

    // Mandatory host round-trip: wait for counts on host, compute prefix sums.
    TRY(sync_all());
    for (int r = 0; r < g_cfg.n_ranks; r++) TRY(host_compute_offsets(r));

    if (record_events) TRY(record_ev_all(3));
    for (int r = 0; r < g_cfg.n_ranks; r++) TRY(enqueue_pack(r));
    if (record_events) TRY(record_ev_all(4));

    NCCL_TRY(ncclGroupStart());
    rc = DISPATCH_OK;
    for (int r = 0; r < g_cfg.n_ranks; r++) {
        rc = enqueue_payload_exchange(r);
        if (rc != DISPATCH_OK) break;
    }
    ge = ncclGroupEnd();
    if (rc != DISPATCH_OK) return rc;
    if (ge != ncclSuccess) return DISPATCH_ERR_NCCL;
    if (record_events) TRY(record_ev_all(5));

    for (int r = 0; r < g_cfg.n_ranks; r++) TRY(enqueue_unpack(r));
    if (record_events) TRY(record_ev_all(6));

    TRY(sync_all());
    return DISPATCH_OK;
}

int nccl_step() {
    return nccl_step_impl(false);
}

int nccl_run_steps(int n_iters, double* lat_us) {
    if (!g_cfg_set) return DISPATCH_ERR_STATE;
    ARG_CHECK(n_iters >= 1 && lat_us != nullptr);
    for (int i = 0; i < n_iters; i++) {
        double t0 = now_us();
        TRY(nccl_step_impl(false));
        lat_us[i] = now_us() - t0;
    }
    return DISPATCH_OK;
}

int nccl_run_steps_staged(int n_iters, float* stage_us) {
    if (!g_cfg_set) return DISPATCH_ERR_STATE;
    ARG_CHECK(n_iters >= 1 && stage_us != nullptr);
    for (int i = 0; i < n_iters; i++) {
        TRY(nccl_step_impl(true));
        for (int s = 0; s < N_STAGES; s++) {
            float max_ms = 0.0f;
            for (int r = 0; r < g_cfg.n_ranks; r++) {
                float ms = 0.0f;
                CUDA_TRY(cudaEventElapsedTime(&ms, g_rank[r].ev[s], g_rank[r].ev[s + 1]));
                if (ms > max_ms) max_ms = ms;
            }
            stage_us[i * N_STAGES + s] = max_ms * 1000.0f;
        }
    }
    return DISPATCH_OK;
}

int nccl_read_send_counts(int device, int* out) {
    TRY(check_rank(device));
    ARG_CHECK(out != nullptr);
    memcpy(out, g_rank[device].h_send_counts, g_cfg.n_ranks * sizeof(int));
    return DISPATCH_OK;
}

int nccl_read_recv_counts(int device, int* out) {
    TRY(check_rank(device));
    ARG_CHECK(out != nullptr);
    memcpy(out, g_rank[device].h_recv_counts, g_cfg.n_ranks * sizeof(int));
    return DISPATCH_OK;
}

int nccl_read_lane(int device, int src, int count, float* payload_out, Meta* meta_out) {
    TRY(check_rank(device));
    ARG_CHECK(src >= 0 && src < g_cfg.n_ranks);
    RankState& s = g_rank[device];
    ARG_CHECK(count == s.h_recv_counts[src]);
    if (count == 0) return DISPATCH_OK;
    ARG_CHECK(payload_out != nullptr && meta_out != nullptr);
    TRY(use_device(device));
    size_t off = (size_t)s.recv_off[src];
    size_t H = (size_t)g_cfg.token_size;
    CUDA_TRY(cudaMemcpy(payload_out, s.d_payload_out + off * H,
                        (size_t)count * H * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(meta_out, s.d_meta_out + off,
                        (size_t)count * sizeof(Meta), cudaMemcpyDeviceToHost));
    return DISPATCH_OK;
}

int nccl_finalize() {
    if (!g_cfg_set) return DISPATCH_OK;
    for (int r = 0; r < g_cfg.n_ranks; r++) {
        if (g_rank[r].stream) {
            cudaSetDevice(g_rank[r].device);
            cudaStreamSynchronize(g_rank[r].stream);
        }
        if (g_rank[r].comm) ncclCommDestroy(g_rank[r].comm);
        free_rank_resources(r);
    }
    g_cfg_set = false;
    return DISPATCH_OK;
}

} // extern "C"
