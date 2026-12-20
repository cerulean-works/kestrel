// Row-strided SwiGLU (00.5 C005): h[t, j] = silu(g[t, j]) * u[t, j] for rows t < T, j < F, where
// g, u, h (and the gradients) are row views with their own leading dimensions. The fused
// gate_up layout [T, 2F] (Huginn fc.chunk(2), Llama 4 experts gate_up_proj.chunk(2): gate is
// the first half) is g = gu, u = gu + F, ld = 2F; separate tensors use ld = F.
//
// Same math as swiglu.cu (bit-identical results), with 8-element vector loads/stores:
//   forward:  s = g / (1 + exp(-g)); h = s * u
//   backward: sig = 1 / (1 + exp(-g)); du = dh * g * sig; dg = dh * u * sig * (1 + g * (1 - sig))
// Needs F % 8 == 0, leading dimensions and view offsets multiples of 8 elements. Backward may
// run in place (dg, du over g, u: each thread reads its 8 elements before writing them).
#include "common/kestrel.cuh"
using namespace kst;

__device__ __forceinline__ void ld8(const float* p, float* o) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
    o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
__device__ __forceinline__ void ld8(const bf16_t* p, float* o) {
    const uint4 q = *reinterpret_cast<const uint4*>(p);
    const unsigned w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        o[2 * k] = __uint_as_float(w[k] << 16);
        o[2 * k + 1] = __uint_as_float(w[k] & 0xffff0000u);
    }
}
__device__ __forceinline__ void st8(float* p, const float* v) {
    float4 a, b;
    a.x = v[0]; a.y = v[1]; a.z = v[2]; a.w = v[3];
    b.x = v[4]; b.y = v[5]; b.z = v[6]; b.w = v[7];
    *reinterpret_cast<float4*>(p) = a;
    *reinterpret_cast<float4*>(p + 4) = b;
}
__device__ __forceinline__ void st8(bf16_t* p, const float* v) {
    uint4 q;
    q.x = (unsigned)from_f32<bf16_t>(v[0]) | ((unsigned)from_f32<bf16_t>(v[1]) << 16);
    q.y = (unsigned)from_f32<bf16_t>(v[2]) | ((unsigned)from_f32<bf16_t>(v[3]) << 16);
    q.z = (unsigned)from_f32<bf16_t>(v[4]) | ((unsigned)from_f32<bf16_t>(v[5]) << 16);
    q.w = (unsigned)from_f32<bf16_t>(v[6]) | ((unsigned)from_f32<bf16_t>(v[7]) << 16);
    *reinterpret_cast<uint4*>(p) = q;
}

template <typename T>
__device__ __forceinline__ void swr_fwd(const T* __restrict__ g, i64 ldg, const T* __restrict__ u, i64 ldu,
                                        T* __restrict__ h, i64 ldh, int rows, int F) {
    const int nv = F >> 3;
    const i64 total = (i64)rows * nv;
    for (i64 v = (i64)blockIdx.x * blockDim.x + threadIdx.x; v < total; v += (i64)gridDim.x * blockDim.x) {
        const i64 t = v / nv;
        const int j = (int)(v - t * nv) << 3;
        float a[8], b[8], o[8];
        ld8(g + t * ldg + j, a);
        ld8(u + t * ldu + j, b);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float s = a[k] / (1.0f + __expf(-a[k]));
            o[k] = s * b[k];
        }
        st8(h + t * ldh + j, o);
    }
}

template <typename T>
__device__ __forceinline__ void swr_bwd(const T* g, i64 ldg, const T* u, i64 ldu, const T* dh, i64 lddh, T* dg,
                                        i64 lddg, T* du, i64 lddu, int rows, int F) {
    const int nv = F >> 3;
    const i64 total = (i64)rows * nv;
    for (i64 v = (i64)blockIdx.x * blockDim.x + threadIdx.x; v < total; v += (i64)gridDim.x * blockDim.x) {
        const i64 t = v / nv;
        const int j = (int)(v - t * nv) << 3;
        float a[8], b[8], d[8], og[8], ou[8];
        ld8(g + t * ldg + j, a);
        ld8(u + t * ldu + j, b);
        ld8(dh + t * lddh + j, d);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float x = a[k];
            const float sig = 1.0f / (1.0f + __expf(-x));
            ou[k] = d[k] * x * sig;
            og[k] = d[k] * b[k] * sig * (1.0f + x * (1.0f - sig));
        }
        st8(du + t * lddu + j, ou);
        st8(dg + t * lddg + j, og);
    }
}

extern "C" __global__ void __launch_bounds__(256) swiglu_rows_fwd_f32(const float* g, i64 ldg, const float* u, i64 ldu,
                                                                     float* h, i64 ldh, int rows, int F) {
    swr_fwd<float>(g, ldg, u, ldu, h, ldh, rows, F);
}
extern "C" __global__ void __launch_bounds__(256) swiglu_rows_fwd_bf16(const bf16_t* g, i64 ldg, const bf16_t* u, i64 ldu,
                                                                      bf16_t* h, i64 ldh, int rows, int F) {
    swr_fwd<bf16_t>(g, ldg, u, ldu, h, ldh, rows, F);
}
extern "C" __global__ void __launch_bounds__(256) swiglu_rows_bwd_f32(const float* g, i64 ldg, const float* u, i64 ldu,
                                                                     const float* dh, i64 lddh, float* dg, i64 lddg,
                                                                     float* du, i64 lddu, int rows, int F) {
    swr_bwd<float>(g, ldg, u, ldu, dh, lddh, dg, lddg, du, lddu, rows, F);
}
extern "C" __global__ void __launch_bounds__(256) swiglu_rows_bwd_bf16(const bf16_t* g, i64 ldg, const bf16_t* u, i64 ldu,
                                                                      const bf16_t* dh, i64 lddh, bf16_t* dg, i64 lddg,
                                                                      bf16_t* du, i64 lddu, int rows, int F) {
    swr_bwd<bf16_t>(g, ldg, u, ldu, dh, lddh, dg, lddg, du, lddu, rows, F);
}
