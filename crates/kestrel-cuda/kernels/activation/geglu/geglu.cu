// GeGLU (Gemma FFN): h = gelu_tanh(g) * u on row views (row t of g starts at g + t*ldg, ...),
// with the rounding points of HF under BF16 autocast (T = bf16_t) or plain FP32 (T = float):
//
//   forward:  a = T(gelu_tanh(g));  h = T(a * u)
//   backward: a = T(gelu_tanh(g));  da = T(dh * u);  du = T(dh * a);  dg = T(gelu_tanh'(g) * da)
//
// a is recomputed in backward (bit-identical to the forward's). gelu math: gelu_tanh.cuh (ATen's
// expression). `*_v8`: 8 elements per thread with 16-byte (BF16) / 2x16-byte (F32) accesses;
// needs F, the leading dimensions and the view offsets to be multiples of 8 elements.
// `*_s`: one element per thread, any shape. Backward may run in place (dg, du over g, u):
// each thread reads its elements before writing them.
#include "common/kestrel.cuh"
#include "activation/geglu/gelu_tanh.cuh"
using namespace kst;

template <typename T>
__device__ __forceinline__ void geglu_fwd_elem(float g, float u, float& h) {
    const float a = round_to<T>(gelu_tanh_fwd(g));
    h = a * u;
}

template <typename T>
__device__ __forceinline__ void geglu_bwd_elem(float g, float u, float dh, float& dg, float& du) {
    const float a = round_to<T>(gelu_tanh_fwd(g));
    const float da = round_to<T>(dh * u);
    du = dh * a;
    dg = gelu_tanh_bwd(g, da);
}

template <typename T>
__device__ __forceinline__ void geglu_fwd_v8(const T* __restrict__ g, i64 ldg, const T* __restrict__ u, i64 ldu,
                                             T* __restrict__ h, i64 ldh, int rows, int F) {
    const int nv = F >> 3;
    const i64 total = (i64)rows * nv;
    for (i64 v = (i64)blockIdx.x * blockDim.x + threadIdx.x; v < total; v += (i64)gridDim.x * blockDim.x) {
        const i64 t = v / nv;
        const int j = (int)(v - t * nv) << 3;
        float a[8], b[8], o[8];
        vld8(g + t * ldg + j, a);
        vld8(u + t * ldu + j, b);
#pragma unroll
        for (int k = 0; k < 8; ++k) geglu_fwd_elem<T>(a[k], b[k], o[k]);
        vst8(h + t * ldh + j, o);
    }
}

template <typename T>
__device__ __forceinline__ void geglu_bwd_v8(const T* g, i64 ldg, const T* u, i64 ldu, const T* dh, i64 lddh, T* dg,
                                             i64 lddg, T* du, i64 lddu, int rows, int F) {
    const int nv = F >> 3;
    const i64 total = (i64)rows * nv;
    for (i64 v = (i64)blockIdx.x * blockDim.x + threadIdx.x; v < total; v += (i64)gridDim.x * blockDim.x) {
        const i64 t = v / nv;
        const int j = (int)(v - t * nv) << 3;
        float a[8], b[8], d[8], og[8], ou[8];
        vld8(g + t * ldg + j, a);
        vld8(u + t * ldu + j, b);
        vld8(dh + t * lddh + j, d);
#pragma unroll
        for (int k = 0; k < 8; ++k) geglu_bwd_elem<T>(a[k], b[k], d[k], og[k], ou[k]);
        vst8(du + t * lddu + j, ou);
        vst8(dg + t * lddg + j, og);
    }
}

template <typename T>
__device__ __forceinline__ void geglu_fwd_s(const T* __restrict__ g, i64 ldg, const T* __restrict__ u, i64 ldu,
                                            T* __restrict__ h, i64 ldh, int rows, int F) {
    const i64 total = (i64)rows * F;
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (i64)gridDim.x * blockDim.x) {
        const i64 t = i / F;
        const i64 j = i - t * F;
        float o;
        geglu_fwd_elem<T>(to_f32(g[t * ldg + j]), to_f32(u[t * ldu + j]), o);
        h[t * ldh + j] = from_f32<T>(o);
    }
}

template <typename T>
__device__ __forceinline__ void geglu_bwd_s(const T* g, i64 ldg, const T* u, i64 ldu, const T* dh, i64 lddh, T* dg,
                                            i64 lddg, T* du, i64 lddu, int rows, int F) {
    const i64 total = (i64)rows * F;
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (i64)gridDim.x * blockDim.x) {
        const i64 t = i / F;
        const i64 j = i - t * F;
        float og, ou;
        geglu_bwd_elem<T>(to_f32(g[t * ldg + j]), to_f32(u[t * ldu + j]), to_f32(dh[t * lddh + j]), og, ou);
        du[t * lddu + j] = from_f32<T>(ou);
        dg[t * lddg + j] = from_f32<T>(og);
    }
}

#define GEGLU_KERNELS(SUF, T)                                                                                          \
    extern "C" __global__ void __launch_bounds__(256) geglu_fwd_v8_##SUF(const T* g, i64 ldg, const T* u, i64 ldu,     \
                                                                         T* h, i64 ldh, int rows, int F) {             \
        geglu_fwd_v8<T>(g, ldg, u, ldu, h, ldh, rows, F);                                                               \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256) geglu_fwd_s_##SUF(const T* g, i64 ldg, const T* u, i64 ldu,      \
                                                                        T* h, i64 ldh, int rows, int F) {              \
        geglu_fwd_s<T>(g, ldg, u, ldu, h, ldh, rows, F);                                                                \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256)                                                                  \
        geglu_bwd_v8_##SUF(const T* g, i64 ldg, const T* u, i64 ldu, const T* dh, i64 lddh, T* dg, i64 lddg, T* du,    \
                           i64 lddu, int rows, int F) {                                                                \
        geglu_bwd_v8<T>(g, ldg, u, ldu, dh, lddh, dg, lddg, du, lddu, rows, F);                                         \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256)                                                                  \
        geglu_bwd_s_##SUF(const T* g, i64 ldg, const T* u, i64 ldu, const T* dh, i64 lddh, T* dg, i64 lddg, T* du,     \
                          i64 lddu, int rows, int F) {                                                                 \
        geglu_bwd_s<T>(g, ldg, u, ldu, dh, lddh, dg, lddg, du, lddu, rows, F);                                          \
    }

GEGLU_KERNELS(bf16, bf16_t)
GEGLU_KERNELS(f32, float)
