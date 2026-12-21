// flash_mqa forward entry points (see mqa.cuh). KESTREL_SM90A: compiled for sm_90a (wgmma).
#include "attention/flash_mqa/mqa.cuh"

// dbg (bench only, bits): 1 no wgmma, 2 no K/V loads after the first tile, 4 no softmax
// arithmetic, 8 no cluster exchange.
#define MQA_FWD(D, CL, CLATTR, SUF, DBG)                                                                        \
    extern "C" __global__ void CLATTR __launch_bounds__(256, 1) mqa_fwd_d##D##SUF(                              \
        const bf16_t* Q, const bf16_t* K, const bf16_t* V, bf16_t* O, float* LSE, const int* ds, int S,         \
        int window, float scale) {                                                                             \
        mqa::fwd_impl<CL, DBG>(Q, K, V, O, LSE, ds, S, window, scale);                                         \
    }
#define MQA_NOCLUSTER
#define MQA_CLUSTER2 __cluster_dims__(2, 1, 1)
MQA_FWD(256, 1, MQA_NOCLUSTER, , 0)
MQA_FWD(512, 2, MQA_CLUSTER2, , 0)
MQA_FWD(256, 1, MQA_NOCLUSTER, _dbg1, 1)
MQA_FWD(512, 2, MQA_CLUSTER2, _dbg1, 1)
MQA_FWD(256, 1, MQA_NOCLUSTER, _dbg2, 2)
MQA_FWD(512, 2, MQA_CLUSTER2, _dbg2, 2)
MQA_FWD(256, 1, MQA_NOCLUSTER, _dbg3, 3)
MQA_FWD(512, 2, MQA_CLUSTER2, _dbg3, 3)
MQA_FWD(256, 1, MQA_NOCLUSTER, _dbg4, 4)
MQA_FWD(512, 2, MQA_CLUSTER2, _dbg4, 4)
MQA_FWD(256, 1, MQA_NOCLUSTER, _dbg7, 7)
MQA_FWD(512, 2, MQA_CLUSTER2, _dbg7, 7)
MQA_FWD(256, 1, MQA_NOCLUSTER, _dbg8, 8)
MQA_FWD(512, 2, MQA_CLUSTER2, _dbg8, 8)
MQA_FWD(256, 1, MQA_NOCLUSTER, _dbg15, 15)
MQA_FWD(512, 2, MQA_CLUSTER2, _dbg15, 15)
// Warp-specialized forward (384 threads).
#define MQA_FWD_WS(D, CL, CLATTR, SUF, DBG)                                                                     \
    extern "C" __global__ void CLATTR __launch_bounds__(mqa::WS_THREADS, 1) mqa_fwdws_d##D##SUF(                \
        const bf16_t* Q, const bf16_t* K, const bf16_t* V, bf16_t* O, float* LSE, const int* ds, int S,         \
        int window, float scale) {                                                                             \
        mqa::fwd_ws_impl<CL, DBG>(Q, K, V, O, LSE, ds, S, window, scale);                                      \
    }
MQA_FWD_WS(256, 1, MQA_NOCLUSTER, , 0)
MQA_FWD_WS(512, 2, MQA_CLUSTER2, , 0)
MQA_FWD_WS(256, 1, MQA_NOCLUSTER, _dbg1, 1)
MQA_FWD_WS(512, 2, MQA_CLUSTER2, _dbg1, 1)
MQA_FWD_WS(256, 1, MQA_NOCLUSTER, _dbg2, 2)
MQA_FWD_WS(512, 2, MQA_CLUSTER2, _dbg2, 2)
MQA_FWD_WS(256, 1, MQA_NOCLUSTER, _dbg3, 3)
MQA_FWD_WS(512, 2, MQA_CLUSTER2, _dbg3, 3)
MQA_FWD_WS(256, 1, MQA_NOCLUSTER, _dbg4, 4)
MQA_FWD_WS(512, 2, MQA_CLUSTER2, _dbg4, 4)
MQA_FWD_WS(256, 1, MQA_NOCLUSTER, _dbg7, 7)
MQA_FWD_WS(512, 2, MQA_CLUSTER2, _dbg7, 7)
MQA_FWD_WS(256, 1, MQA_NOCLUSTER, _dbg8, 8)
MQA_FWD_WS(512, 2, MQA_CLUSTER2, _dbg8, 8)
MQA_FWD_WS(256, 1, MQA_NOCLUSTER, _dbg15, 15)
MQA_FWD_WS(512, 2, MQA_CLUSTER2, _dbg15, 15)
// Layout probe for the check (one warpgroup).
extern "C" __global__ void __launch_bounds__(128, 1)
    mqa_probe(const bf16_t* A, const bf16_t* B, const bf16_t* P, const bf16_t* V, const bf16_t* T, float* C1,
              float* C2, float* C3) {
    mqa::probe_impl(A, B, P, V, T, C1, C2, C3);
}

// wgmma throughput microbenchmark (bench only).
extern "C" __global__ void __launch_bounds__(256, 1) mqa_wgbench(float* out, int mode, int iters) {
    mqa::wgbench_impl(out, mode, iters);
}
