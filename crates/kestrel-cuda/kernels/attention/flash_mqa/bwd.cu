// flash_mqa backward entry points: Di, dK/dV (key-major, writes the dS scratch), dQ (see
// mqa.cuh). KESTREL_SM90A: compiled for sm_90a (wgmma).
#include "attention/flash_mqa/mqa.cuh"

#define MQA_DOT(D)                                                                                             \
    extern "C" __global__ void mqa_dot_d##D(const bf16_t* O, const bf16_t* dO, float* Di, i64 rows, int S) { \
        mqa::dot_impl<D>(O, dO, Di, rows, S);                                                                  \
    }
MQA_DOT(256)
MQA_DOT(512)

#define MQA_DKV(D, CL, CLATTR, SUF, TG)                                                                       \
    extern "C" __global__ void CLATTR __launch_bounds__(256, 1) mqa_dkv_d##D##_##SUF(                          \
        const bf16_t* Q, const bf16_t* K, const bf16_t* V, const bf16_t* dO, const float* LSE, const float* Di, \
        const int* ds, TG* dK, TG* dV, bf16_t* dS, int S, int window, float scale, int flags, int nw,         \
        long long per_batch) {                                                                                 \
        mqa::dkv_impl<CL, TG>(Q, K, V, dO, LSE, Di, ds, dK, dV, dS, S, window, scale, flags, nw, per_batch);   \
    }
#define MQA_NOCLUSTER
MQA_DKV(256, 1, MQA_NOCLUSTER, bf16, bf16_t)
MQA_DKV(256, 1, MQA_NOCLUSTER, f32, float)
MQA_DKV(512, 2, __cluster_dims__(2, 1, 1), bf16, bf16_t)
MQA_DKV(512, 2, __cluster_dims__(2, 1, 1), f32, float)

#define MQA_DQ(D, CL)                                                                                          \
    extern "C" __global__ void __launch_bounds__(256, 1) mqa_dq_d##D(const bf16_t* K, const bf16_t* dS,       \
                                                                     const int* ds, bf16_t* dQ, int S,        \
                                                                     int window, float scale, int nw,         \
                                                                     long long per_batch) {                   \
        mqa::dq_impl<CL>(K, dS, ds, dQ, S, window, scale, nw, per_batch);                                      \
    }
MQA_DQ(256, 1)
MQA_DQ(512, 2)
