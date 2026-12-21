// torch `gelu(approximate='tanh')` in FP32 (opmath of BF16), written as ATen's CUDA kernels
// (aten/src/ATen/native/cuda/ActivationGeluKernel.cu, GeluCUDAKernelImpl and
// GeluBackwardCUDAKernelImpl) so that NVRTC sees the same expression tree (same tanhf, same
// fused multiply-add contractions under the default --fmad=true) and rounds identically:
//
//   forward:  inner = kBeta * (x + kKappa * x^3);  y = 0.5 * x * (1 + tanh(inner))
//   backward: dx = dy * (0.5 * (1 + t) + 0.5 * x * (1 - t^2) * kBeta * (1 + 3 * kKappa * x^2)),
//             t = tanh(inner)
//
// kBeta = float(M_SQRT2 * M_2_SQRTPI * 0.5) = 0x3F4C422A, kKappa = float(0.044715).
// Also the 4/8-wide vector load/store helpers shared by activation/geglu and embedding/ple.
#pragma once
#include "common/kestrel.cuh"

namespace kst {

#define KST_GELU_BETA 0.7978845608028654f
#define KST_GELU_KAPPA 0.044715f

__device__ __forceinline__ float gelu_tanh_fwd(float x) {
    const float kBeta = KST_GELU_BETA;
    const float kKappa = KST_GELU_KAPPA;
    const float x_cube = x * x * x;
    const float inner = kBeta * (x + kKappa * x_cube);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// d/dx gelu_tanh(x) * dy, in ATen's evaluation order.
__device__ __forceinline__ float gelu_tanh_bwd(float x, float dy) {
    const float kBeta = KST_GELU_BETA;
    const float kKappa = KST_GELU_KAPPA;
    const float x_sq = x * x;
    const float x_cube = x_sq * x;
    const float inner = kBeta * (x + kKappa * x_cube);
    const float tanh_inner = tanhf(inner);
    const float left = 0.5f * x;
    const float right = 1.0f + tanh_inner;
    const float left_derivative = 0.5f * right;
    const float tanh_derivative = 1.0f - tanh_inner * tanh_inner;
    const float inner_derivative = kBeta * (1.0f + 3.0f * kKappa * x_sq);
    const float right_derivative = left * tanh_derivative * inner_derivative;
    return dy * (left_derivative + right_derivative);
}

// ---- vector loads/stores (n contiguous elements, aligned to n elements) ----
__device__ __forceinline__ void vld4(const float* p, float* o) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
}
__device__ __forceinline__ void vld4(const bf16_t* p, float* o) {
    const uint2 q = *reinterpret_cast<const uint2*>(p);
    o[0] = __uint_as_float(q.x << 16); o[1] = __uint_as_float(q.x & 0xffff0000u);
    o[2] = __uint_as_float(q.y << 16); o[3] = __uint_as_float(q.y & 0xffff0000u);
}
__device__ __forceinline__ void vst4(float* p, const float* v) {
    float4 a;
    a.x = v[0]; a.y = v[1]; a.z = v[2]; a.w = v[3];
    *reinterpret_cast<float4*>(p) = a;
}
__device__ __forceinline__ void vst4(bf16_t* p, const float* v) {
    uint2 q;
    q.x = (unsigned)from_f32<bf16_t>(v[0]) | ((unsigned)from_f32<bf16_t>(v[1]) << 16);
    q.y = (unsigned)from_f32<bf16_t>(v[2]) | ((unsigned)from_f32<bf16_t>(v[3]) << 16);
    *reinterpret_cast<uint2*>(p) = q;
}
__device__ __forceinline__ void vld8(const float* p, float* o) { vld4(p, o); vld4(p + 4, o + 4); }
__device__ __forceinline__ void vld8(const bf16_t* p, float* o) {
    const uint4 q = *reinterpret_cast<const uint4*>(p);
    const unsigned w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        o[2 * k] = __uint_as_float(w[k] << 16);
        o[2 * k + 1] = __uint_as_float(w[k] & 0xffff0000u);
    }
}
__device__ __forceinline__ void vst8(float* p, const float* v) { vst4(p, v); vst4(p + 4, v + 4); }
__device__ __forceinline__ void vst8(bf16_t* p, const float* v) {
    uint4 q;
    q.x = (unsigned)from_f32<bf16_t>(v[0]) | ((unsigned)from_f32<bf16_t>(v[1]) << 16);
    q.y = (unsigned)from_f32<bf16_t>(v[2]) | ((unsigned)from_f32<bf16_t>(v[3]) << 16);
    q.z = (unsigned)from_f32<bf16_t>(v[4]) | ((unsigned)from_f32<bf16_t>(v[5]) << 16);
    q.w = (unsigned)from_f32<bf16_t>(v[6]) | ((unsigned)from_f32<bf16_t>(v[7]) << 16);
    *reinterpret_cast<uint4*>(p) = q;
}

// Rounds to the storage type T and back (identity for float): a T-typed intermediate.
template <typename T> __device__ __forceinline__ float round_to(float v) { return to_f32(from_f32<T>(v)); }

}  // namespace kst
