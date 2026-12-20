// RMSNorm over the last dimension (Llama / Qwen form, weight multiplies after the cast).
//
//   forward:  rstd[t] = 1 / sqrt(mean_i x[t,i]^2 + eps)
//             y[t,i]  = w[i] * (x[t,i] * rstd[t])                (math in FP32, y stored as T)
//   backward: xhat = x * rstd,  g = dy * w
//             dx[t,i] (+)= rstd[t] * (g[t,i] - xhat[t,i] * mean_j(g[t,j] * xhat[t,j]))
//             dw[i]   (+)= sum_t dy[t,i] * xhat[t,i]   (two passes: per-block partials, then colsum)
//
// x is the FP32 residual stream; w is FP32; rstd [T] is the only state saved for backward.
#include "common/kestrel.cuh"
using namespace kst;

template <typename T>
__device__ __forceinline__ void rmsnorm_fwd_impl(const float* __restrict__ x, const float* __restrict__ w,
                                                 T* __restrict__ y, float* __restrict__ rstd, int D, float eps) {
    __shared__ float scratch[32];
    const i64 row = blockIdx.x;
    const float* xr = x + row * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    ss = block_sum(ss, scratch);
    const float r = rsqrtf(ss / (float)D + eps);
    if (threadIdx.x == 0) rstd[row] = r;
    T* yr = y + row * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = from_f32<T>(w[i] * (xr[i] * r));
}

extern "C" __global__ void __launch_bounds__(1024) rmsnorm_fwd_f32(const float* x, const float* w, float* y, float* rstd, int D, float eps) {
    rmsnorm_fwd_impl<float>(x, w, y, rstd, D, eps);
}
extern "C" __global__ void __launch_bounds__(1024) rmsnorm_fwd_bf16(const float* x, const float* w, bf16_t* y, float* rstd, int D, float eps) {
    rmsnorm_fwd_impl<bf16_t>(x, w, y, rstd, D, eps);
}

// Each thread keeps the dw partial sums of up to MAXK columns in registers.
#define RMSNORM_MAXK 16

template <typename T>
__device__ __forceinline__ void rmsnorm_bwd_impl(const T* __restrict__ dy, const float* __restrict__ x,
                                                 const float* __restrict__ w, const float* __restrict__ rstd,
                                                 float* __restrict__ dx, float* __restrict__ dw_partial, int rows,
                                                 int D, int accumulate) {
    __shared__ float scratch[32];
    float dw_acc[RMSNORM_MAXK];
#pragma unroll
    for (int k = 0; k < RMSNORM_MAXK; ++k) dw_acc[k] = 0.0f;

    for (i64 row = blockIdx.x; row < rows; row += gridDim.x) {
        const float r = rstd[row];
        const float* xr = x + row * D;
        const T* dyr = dy + row * D;
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < RMSNORM_MAXK; ++k) {
            const int i = threadIdx.x + k * blockDim.x;
            if (i < D) {
                const float g = to_f32(dyr[i]) * w[i];
                dot = fmaf(g, xr[i] * r, dot);
            }
        }
        dot = block_sum(dot, scratch) / (float)D;
        float* dxr = dx + row * D;
#pragma unroll
        for (int k = 0; k < RMSNORM_MAXK; ++k) {
            const int i = threadIdx.x + k * blockDim.x;
            if (i < D) {
                const float d = to_f32(dyr[i]);
                const float xhat = xr[i] * r;
                const float v = r * (d * w[i] - xhat * dot);
                dxr[i] = accumulate ? dxr[i] + v : v;
                dw_acc[k] = fmaf(d, xhat, dw_acc[k]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < RMSNORM_MAXK; ++k) {
        const int i = threadIdx.x + k * blockDim.x;
        if (i < D) dw_partial[(i64)blockIdx.x * D + i] = dw_acc[k];
    }
}

extern "C" __global__ void __launch_bounds__(1024) rmsnorm_bwd_f32(const float* dy, const float* x, const float* w, const float* rstd,
                                           float* dx, float* dw_partial, int rows, int D, int accumulate) {
    rmsnorm_bwd_impl<float>(dy, x, w, rstd, dx, dw_partial, rows, D, accumulate);
}
extern "C" __global__ void __launch_bounds__(1024) rmsnorm_bwd_bf16(const bf16_t* dy, const float* x, const float* w, const float* rstd,
                                            float* dx, float* dw_partial, int rows, int D, int accumulate) {
    rmsnorm_bwd_impl<bf16_t>(dy, x, w, rstd, dx, dw_partial, rows, D, accumulate);
}

// dw[i] (+)= sum_b partial[b, i], summed in a fixed order (deterministic).
extern "C" __global__ void __launch_bounds__(1024) rmsnorm_colsum(const float* __restrict__ partial, float* __restrict__ dw, int blocks, int D,
                                          int accumulate) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    float s = 0.0f;
    for (int b = 0; b < blocks; ++b) s += partial[(i64)b * D + i];
    dw[i] = accumulate ? dw[i] + s : s;
}
