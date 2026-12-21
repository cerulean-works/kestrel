// flash_mqa backward entry points: Di, dK/dV (key-major, writes the dS scratch), dQ (see
// mqa.cuh). KESTREL_SM90A: compiled for sm_90a (wgmma).
#include "attention/flash_mqa/mqa.cuh"

#define MQA_DOT(D)                                                                                             \
    extern "C" __global__ void mqa_dot_d##D(const bf16_t* O, const bf16_t* dO, float* Di, i64 rows, int S) { \
        mqa::dot_impl<D>(O, dO, Di, rows, S);                                                                  \
    }
MQA_DOT(256)
MQA_DOT(512)

// dbg (bench only, bits): 1 no wgmma, 2 no loads after the first tile, 4 no P / dS
// arithmetic, 8 no cluster exchange, 16 no dS stores.
#define MQA_DKV(D, CL, CLATTR, SUF, TG, DBG)                                                                   \
    extern "C" __global__ void CLATTR __launch_bounds__(256, 1) mqa_dkv_d##D##_##SUF(                          \
        const bf16_t* Q, const bf16_t* K, const bf16_t* V, const bf16_t* dO, const float* LSE, const float* Di, \
        const int* ds, TG* dK, TG* dV, bf16_t* dS, int* kqend, int S, int window, float scale, int flags,   \
        int nw, long long per_batch) {                                                                         \
        mqa::dkv_impl<CL, TG, DBG>(Q, K, V, dO, LSE, Di, ds, dK, dV, dS, kqend, S, window, scale, flags, nw,   \
                                   per_batch);                                                                 \
    }
#define MQA_NOCLUSTER
#define MQA_CLUSTER2 __cluster_dims__(2, 1, 1)
MQA_DKV(256, 1, MQA_NOCLUSTER, bf16, bf16_t, 0)
MQA_DKV(256, 1, MQA_NOCLUSTER, f32, float, 0)
MQA_DKV(512, 2, MQA_CLUSTER2, bf16, bf16_t, 0)
MQA_DKV(512, 2, MQA_CLUSTER2, f32, float, 0)
MQA_DKV(256, 1, MQA_NOCLUSTER, f32_dbg1, float, 1)
MQA_DKV(512, 2, MQA_CLUSTER2, f32_dbg1, float, 1)
MQA_DKV(256, 1, MQA_NOCLUSTER, f32_dbg2, float, 2)
MQA_DKV(512, 2, MQA_CLUSTER2, f32_dbg2, float, 2)
MQA_DKV(256, 1, MQA_NOCLUSTER, f32_dbg3, float, 3)
MQA_DKV(512, 2, MQA_CLUSTER2, f32_dbg3, float, 3)
MQA_DKV(256, 1, MQA_NOCLUSTER, f32_dbg4, float, 4)
MQA_DKV(512, 2, MQA_CLUSTER2, f32_dbg4, float, 4)
MQA_DKV(256, 1, MQA_NOCLUSTER, f32_dbg7, float, 7)
MQA_DKV(512, 2, MQA_CLUSTER2, f32_dbg7, float, 7)
MQA_DKV(256, 1, MQA_NOCLUSTER, f32_dbg8, float, 8)
MQA_DKV(512, 2, MQA_CLUSTER2, f32_dbg8, float, 8)
MQA_DKV(256, 1, MQA_NOCLUSTER, f32_dbg15, float, 15)
MQA_DKV(512, 2, MQA_CLUSTER2, f32_dbg15, float, 15)
MQA_DKV(256, 1, MQA_NOCLUSTER, f32_dbg16, float, 16)
MQA_DKV(512, 2, MQA_CLUSTER2, f32_dbg16, float, 16)
MQA_DKV(256, 1, MQA_NOCLUSTER, f32_dbg31, float, 31)
MQA_DKV(512, 2, MQA_CLUSTER2, f32_dbg31, float, 31)

// Warp-specialized dK/dV (384 threads).
#define MQA_DKV_WS(D, CL, CLATTR, SUF, TG, DBG)                                                                \
    extern "C" __global__ void CLATTR __launch_bounds__(mqa::WS_THREADS, 1) mqa_dkvws_d##D##_##SUF(            \
        const bf16_t* Q, const bf16_t* K, const bf16_t* V, const bf16_t* dO, const float* LSE, const float* Di, \
        const int* ds, TG* dK, TG* dV, bf16_t* dS, int* kqend, int S, int window, float scale, int flags,   \
        int nw, long long per_batch) {                                                                         \
        mqa::dkv_ws_impl<CL, TG, DBG>(Q, K, V, dO, LSE, Di, ds, dK, dV, dS, kqend, S, window, scale, flags, nw, \
                                      per_batch);                                                              \
    }
MQA_DKV_WS(256, 1, MQA_NOCLUSTER, bf16, bf16_t, 0)
MQA_DKV_WS(256, 1, MQA_NOCLUSTER, f32, float, 0)
MQA_DKV_WS(512, 2, MQA_CLUSTER2, bf16, bf16_t, 0)
MQA_DKV_WS(512, 2, MQA_CLUSTER2, f32, float, 0)
MQA_DKV_WS(256, 1, MQA_NOCLUSTER, f32_dbg1, float, 1)
MQA_DKV_WS(512, 2, MQA_CLUSTER2, f32_dbg1, float, 1)
MQA_DKV_WS(256, 1, MQA_NOCLUSTER, f32_dbg2, float, 2)
MQA_DKV_WS(512, 2, MQA_CLUSTER2, f32_dbg2, float, 2)
MQA_DKV_WS(256, 1, MQA_NOCLUSTER, f32_dbg3, float, 3)
MQA_DKV_WS(512, 2, MQA_CLUSTER2, f32_dbg3, float, 3)
MQA_DKV_WS(256, 1, MQA_NOCLUSTER, f32_dbg4, float, 4)
MQA_DKV_WS(512, 2, MQA_CLUSTER2, f32_dbg4, float, 4)
MQA_DKV_WS(256, 1, MQA_NOCLUSTER, f32_dbg7, float, 7)
MQA_DKV_WS(512, 2, MQA_CLUSTER2, f32_dbg7, float, 7)
MQA_DKV_WS(256, 1, MQA_NOCLUSTER, f32_dbg8, float, 8)
MQA_DKV_WS(512, 2, MQA_CLUSTER2, f32_dbg8, float, 8)
MQA_DKV_WS(256, 1, MQA_NOCLUSTER, f32_dbg15, float, 15)
MQA_DKV_WS(512, 2, MQA_CLUSTER2, f32_dbg15, float, 15)
MQA_DKV_WS(256, 1, MQA_NOCLUSTER, f32_dbg16, float, 16)
MQA_DKV_WS(512, 2, MQA_CLUSTER2, f32_dbg16, float, 16)
MQA_DKV_WS(256, 1, MQA_NOCLUSTER, f32_dbg31, float, 31)
MQA_DKV_WS(512, 2, MQA_CLUSTER2, f32_dbg31, float, 31)

#define MQA_DQ(D, CL, SUF, DBG)                                                                                \
    extern "C" __global__ void __launch_bounds__(256, 1) mqa_dq_d##D##SUF(const bf16_t* K, const bf16_t* dS,  \
                                                                          const int* kqend, const int* ds,    \
                                                                          bf16_t* dQ, int S,                  \
                                                                          int window, float scale, int nw,    \
                                                                          long long per_batch) {              \
        mqa::dq_impl<CL, DBG>(K, dS, kqend, ds, dQ, S, window, scale, nw, per_batch);                                 \
    }
MQA_DQ(256, 1, , 0)
MQA_DQ(512, 2, , 0)
MQA_DQ(256, 1, _dbg1, 1)
MQA_DQ(512, 2, _dbg1, 1)
MQA_DQ(256, 1, _dbg2, 2)
MQA_DQ(512, 2, _dbg2, 2)
MQA_DQ(256, 1, _dbg3, 3)
MQA_DQ(512, 2, _dbg3, 3)
