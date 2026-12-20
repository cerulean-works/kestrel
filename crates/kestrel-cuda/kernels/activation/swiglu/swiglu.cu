// SwiGLU gate: h = silu(g) * u, silu(g) = g * sigmoid(g). Math in FP32, stored as T.
//   backward: sig = sigmoid(g); du = dh * g * sig; dg = dh * u * sig * (1 + g * (1 - sig))
#include "common/kestrel.cuh"
using namespace kst;

template <typename T>
__device__ __forceinline__ void swiglu_fwd_impl(const T* __restrict__ g, const T* __restrict__ u, T* __restrict__ h, i64 n) {
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) {
        const float x = to_f32(g[i]);
        const float s = x / (1.0f + __expf(-x));
        h[i] = from_f32<T>(s * to_f32(u[i]));
    }
}

template <typename T>
__device__ __forceinline__ void swiglu_bwd_impl(const T* __restrict__ g, const T* __restrict__ u, const T* __restrict__ dh,
                                                T* __restrict__ dg, T* __restrict__ du, i64 n) {
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) {
        const float x = to_f32(g[i]);
        const float sig = 1.0f / (1.0f + __expf(-x));
        const float d = to_f32(dh[i]);
        du[i] = from_f32<T>(d * x * sig);
        dg[i] = from_f32<T>(d * to_f32(u[i]) * sig * (1.0f + x * (1.0f - sig)));
    }
}

extern "C" __global__ void swiglu_fwd_f32(const float* g, const float* u, float* h, i64 n) { swiglu_fwd_impl<float>(g, u, h, n); }
extern "C" __global__ void swiglu_fwd_bf16(const bf16_t* g, const bf16_t* u, bf16_t* h, i64 n) { swiglu_fwd_impl<bf16_t>(g, u, h, n); }
extern "C" __global__ void swiglu_bwd_f32(const float* g, const float* u, const float* dh, float* dg, float* du, i64 n) {
    swiglu_bwd_impl<float>(g, u, dh, dg, du, n);
}
extern "C" __global__ void swiglu_bwd_bf16(const bf16_t* g, const bf16_t* u, const bf16_t* dh, bf16_t* dg, bf16_t* du, i64 n) {
    swiglu_bwd_impl<bf16_t>(g, u, dh, dg, du, n);
}
