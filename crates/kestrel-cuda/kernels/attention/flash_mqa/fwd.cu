// flash_mqa forward entry points (see mqa.cuh). KESTREL_SM90A: compiled for sm_90a (wgmma).
#include "attention/flash_mqa/mqa.cuh"

extern "C" __global__ void __launch_bounds__(256, 1)
    mqa_fwd_d256(const bf16_t* Q, const bf16_t* K, const bf16_t* V, bf16_t* O, float* LSE, const int* ds, int S,
                 int window, float scale) {
    mqa::fwd_impl<1>(Q, K, V, O, LSE, ds, S, window, scale);
}
extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(256, 1)
    mqa_fwd_d512(const bf16_t* Q, const bf16_t* K, const bf16_t* V, bf16_t* O, float* LSE, const int* ds, int S,
                 int window, float scale) {
    mqa::fwd_impl<2>(Q, K, V, O, LSE, ds, S, window, scale);
}

// Layout probe for the check (one warpgroup).
extern "C" __global__ void __launch_bounds__(128, 1)
    mqa_probe(const bf16_t* A, const bf16_t* B, const bf16_t* P, const bf16_t* V, const bf16_t* T, float* C1,
              float* C2, float* C3) {
    mqa::probe_impl(A, B, P, V, T, C1, C2, C3);
}
