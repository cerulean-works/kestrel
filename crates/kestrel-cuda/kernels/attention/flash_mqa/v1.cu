// v1 kernels (commit dfb2301, frozen in v1/mqa.cuh) for the bench baseline `v1=1`.
// KESTREL_SM90A: compiled for sm_90a (wgmma).
#include "attention/flash_mqa/v1/mqa.cuh"

extern "C" __global__ void __launch_bounds__(256, 1)
    mqa1_fwd_d256(const bf16_t* Q, const bf16_t* K, const bf16_t* V, bf16_t* O, float* LSE, const int* ds, int S,
                  int window, float scale) {
    mqa1::fwd_impl<1>(Q, K, V, O, LSE, ds, S, window, scale);
}
extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1)
    mqa1_fwd_d512(const bf16_t* Q, const bf16_t* K, const bf16_t* V, bf16_t* O, float* LSE, const int* ds, int S,
                  int window, float scale) {
    mqa1::fwd_impl<2>(Q, K, V, O, LSE, ds, S, window, scale);
}
#define MQA1_DKV(D, CL, CLATTR)                                                                               \
    extern "C" __global__ void CLATTR __launch_bounds__(256, 1) mqa1_dkv_d##D##_f32(                           \
        const bf16_t* Q, const bf16_t* K, const bf16_t* V, const bf16_t* dO, const float* LSE, const float* Di, \
        const int* ds, float* dK, float* dV, bf16_t* dS, int S, int window, float scale, int flags, int nw,   \
        long long per_batch) {                                                                                 \
        mqa1::dkv_impl<CL, float>(Q, K, V, dO, LSE, Di, ds, dK, dV, dS, S, window, scale, flags, nw, per_batch); \
    }
#define MQA1_NOCLUSTER
MQA1_DKV(256, 1, MQA1_NOCLUSTER)
MQA1_DKV(512, 2, __cluster_dims__(2, 1, 1))
#define MQA1_DQ(D, CL)                                                                                         \
    extern "C" __global__ void __launch_bounds__(256, 1) mqa1_dq_d##D(const bf16_t* K, const bf16_t* dS,      \
                                                                      const int* ds, bf16_t* dQ, int S,       \
                                                                      int window, float scale, int nw,        \
                                                                      long long per_batch) {                  \
        mqa1::dq_impl<CL>(K, dS, ds, dQ, S, window, scale, nw, per_batch);                                     \
    }
MQA1_DQ(256, 1)
MQA1_DQ(512, 2)
