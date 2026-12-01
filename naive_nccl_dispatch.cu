// naive_nccl_dispatch.cu: minimal NCCL baseline for fused_dispatch.cu.
// One process drives all GPUs (ncclCommInitAll). One dispatch_step() does:
//   1. scatter each (token, choice) row into a LOCAL send lane per destination
//   2. NCCL count exchange (send/recv of 1 int per peer)
//   3. host sync + copy counts to host (needed to size the NCCL calls)
//   4. NCCL payload + meta exchange (grouped send/recv per peer), then sync
// Output layout matches fused_dispatch.cu: lane per source GPU, read with read_lane().
// Build: nvcc -O3 -arch=sm_80 -std=c++17 -Xcompiler -fPIC -shared -o libnaive_nccl.so naive_nccl_dispatch.cu -lnccl
#include <nccl.h>
#include <chrono>
#include <cstdlib>
#include "dispatch_common.h"  // Meta, MAX_RANKS

static double now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
#define NC(x) do { ncclResult_t e = (x); if (e != ncclSuccess) { fprintf(stderr, "NCCL %s:%d %s\n", __FILE__, __LINE__, ncclGetErrorString(e)); exit(1); } } while (0)

struct Dev {
    float *tokens, *topk_w, *send_pay, *recv_pay;  // send/recv_pay: [n_ranks][cap][H], one lane per peer
    int *topk_idx, *send_count, *recv_count;       // counts: [n_ranks]
    Meta *send_meta, *recv_meta;                   // [n_ranks][cap]
    cudaStream_t s; ncclComm_t comm;
};
static Dev g[MAX_RANKS];
static int N, T, K, H, EPR, CAP;
static int h_send[MAX_RANKS][MAX_RANKS], h_recv[MAX_RANKS][MAX_RANKS];

// Same as fused scatter, but writes to local lanes: one block per (token, choice) pair.
__global__ void scatter(const float* tokens, const int* idx, const float* w, float* pay, Meta* meta,
                        int* count, int K, int H, int epr, int cap) {
    int p = blockIdx.x, e = idx[p], dst = e / epr;
    __shared__ int slot;
    if (threadIdx.x == 0) { slot = dst * cap + atomicAdd(&count[dst], 1); meta[slot] = {p / K, e, w[p]}; }
    __syncthreads();
    for (int i = threadIdx.x; i < H; i += blockDim.x) pay[(size_t)slot * H + i] = tokens[(size_t)(p / K) * H + i];
}

template <class X> static X* dalloc(size_t n) { X* p; CK(cudaMalloc(&p, n * sizeof(X))); return p; }

extern "C" {
void dispatch_init(int n_ranks, int num_tokens, int k, int token_size, int num_experts) {
    N = n_ranks; T = num_tokens; K = k; H = token_size; EPR = num_experts / n_ranks; CAP = T * K;
    int devs[MAX_RANKS]; ncclComm_t comms[MAX_RANKS];
    for (int d = 0; d < N; d++) devs[d] = d;
    NC(ncclCommInitAll(comms, N, devs));
    for (int d = 0; d < N; d++) {
        CK(cudaSetDevice(d)); Dev& c = g[d]; c.comm = comms[d]; CK(cudaStreamCreate(&c.s));
        c.tokens = dalloc<float>((size_t)T * H); c.topk_idx = dalloc<int>(CAP); c.topk_w = dalloc<float>(CAP);
        c.send_pay = dalloc<float>((size_t)N * CAP * H); c.recv_pay = dalloc<float>((size_t)N * CAP * H);
        c.send_meta = dalloc<Meta>((size_t)N * CAP); c.recv_meta = dalloc<Meta>((size_t)N * CAP);
        c.send_count = dalloc<int>(N); c.recv_count = dalloc<int>(N);
    }
}

void set_inputs(int d, const float* tokens, const int* topk_idx, const float* topk_w) {
    CK(cudaSetDevice(d));
    CK(cudaMemcpy(g[d].tokens, tokens, (size_t)T * H * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(g[d].topk_idx, topk_idx, CAP * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(g[d].topk_w, topk_w, CAP * sizeof(float), cudaMemcpyHostToDevice));
}

void dispatch_sync_all() { for (int d = 0; d < N; d++) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].s)); } }

void dispatch_step() {
    for (int d = 0; d < N; d++) {  // 1. scatter
        CK(cudaSetDevice(d)); Dev& c = g[d];
        CK(cudaMemsetAsync(c.send_count, 0, N * sizeof(int), c.s));
        scatter<<<CAP, 256, 0, c.s>>>(c.tokens, c.topk_idx, c.topk_w, c.send_pay, c.send_meta, c.send_count, K, H, EPR, CAP);
        CK(cudaGetLastError());
    }
    NC(ncclGroupStart());  // 2. count exchange
    for (int d = 0; d < N; d++) for (int p = 0; p < N; p++) {
        NC(ncclSend(g[d].send_count + p, 1, ncclInt, p, g[d].comm, g[d].s));
        NC(ncclRecv(g[d].recv_count + p, 1, ncclInt, p, g[d].comm, g[d].s));
    }
    NC(ncclGroupEnd());
    for (int d = 0; d < N; d++) {  // 3. counts to host
        CK(cudaSetDevice(d));
        CK(cudaMemcpyAsync(h_send[d], g[d].send_count, N * sizeof(int), cudaMemcpyDeviceToHost, g[d].s));
        CK(cudaMemcpyAsync(h_recv[d], g[d].recv_count, N * sizeof(int), cudaMemcpyDeviceToHost, g[d].s));
    }
    dispatch_sync_all();
    NC(ncclGroupStart());  // 4. payload + meta exchange (send order == recv order per peer)
    for (int d = 0; d < N; d++) for (int p = 0; p < N; p++) {
        Dev& c = g[d]; size_t lane = (size_t)p * CAP;
        NC(ncclSend(c.send_pay + lane * H, (size_t)h_send[d][p] * H, ncclFloat, p, c.comm, c.s));
        NC(ncclRecv(c.recv_pay + lane * H, (size_t)h_recv[d][p] * H, ncclFloat, p, c.comm, c.s));
        NC(ncclSend(c.send_meta + lane, h_send[d][p] * sizeof(Meta), ncclChar, p, c.comm, c.s));
        NC(ncclRecv(c.recv_meta + lane, h_recv[d][p] * sizeof(Meta), ncclChar, p, c.comm, c.s));
    }
    NC(ncclGroupEnd());
    dispatch_sync_all();
}

void dispatch_run_steps(int n_iters, double* lat_us) {
    for (int i = 0; i < n_iters; i++) {
        double t0 = now_us();
        dispatch_step();
        lat_us[i] = now_us() - t0;
    }
}

void read_lane(int d, int src, int count, float* payload_out, Meta* meta_out) {
    CK(cudaSetDevice(d)); size_t lane = (size_t)src * CAP;
    CK(cudaMemcpy(payload_out, g[d].recv_pay + lane * H, (size_t)count * H * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(meta_out, g[d].recv_meta + lane, count * sizeof(Meta), cudaMemcpyDeviceToHost));
}
void read_send_counts(int d, int* out) { CK(cudaSetDevice(d)); CK(cudaMemcpy(out, g[d].send_count, N * sizeof(int), cudaMemcpyDeviceToHost)); }
int read_recv_counts(int d, int* out) { CK(cudaSetDevice(d)); CK(cudaMemcpy(out, g[d].recv_count, N * sizeof(int), cudaMemcpyDeviceToHost)); return 0; }

void dispatch_free() {
    for (int d = 0; d < N; d++) {
        CK(cudaSetDevice(d)); Dev& c = g[d];
        CK(cudaStreamSynchronize(c.s)); ncclCommDestroy(c.comm); cudaStreamDestroy(c.s);
        for (void* p : {(void*)c.tokens, (void*)c.topk_w, (void*)c.send_pay, (void*)c.recv_pay, (void*)c.topk_idx,
                        (void*)c.send_count, (void*)c.recv_count, (void*)c.send_meta, (void*)c.recv_meta}) cudaFree(p);
    }
    N = 0;
}
}
