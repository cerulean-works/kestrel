// Fused residual add + RMSNorm:  h_out = h + r;  y = w * h_out * rstd,
// rstd = 1/sqrt(mean(h_out^2) + eps). h_out may alias h.
//
// Same arithmetic, in the same order, as elementwise/residual_add followed by
// norm/rmsnorm with the same block size, so the fused and unfused paths agree bit for
// bit. The backward is norm/rmsnorm's (the add passes the gradient through).
#include "common/kestrel.cuh"
using namespace kst;

template <typename T>
__device__ __forceinline__ void add_rmsnorm_fwd_impl(const float* h, const T* __restrict__ r, float* h_out,
                                                     const float* __restrict__ w, T* __restrict__ y,
                                                     float* __restrict__ rstd, int D, float eps) {
    __shared__ float scratch[32];
    const i64 row = blockIdx.x;
    const float* hin = h + row * D;
    float* hr = h_out + row * D;
    const T* rr = r + row * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = hin[i] + to_f32(rr[i]);
        hr[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = block_sum(ss, scratch);
    const float rs = rsqrtf(ss / (float)D + eps);
    if (threadIdx.x == 0) rstd[row] = rs;
    T* yr = y + row * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = from_f32<T>(w[i] * (hr[i] * rs));
}

extern "C" __global__ void __launch_bounds__(1024) add_rmsnorm_fwd_f32(const float* h, const float* r, float* h_out, const float* w, float* y,
                                               float* rstd, int D, float eps) {
    add_rmsnorm_fwd_impl<float>(h, r, h_out, w, y, rstd, D, eps);
}
extern "C" __global__ void __launch_bounds__(1024) add_rmsnorm_fwd_bf16(const float* h, const bf16_t* r, float* h_out, const float* w,
                                                bf16_t* y, float* rstd, int D, float eps) {
    add_rmsnorm_fwd_impl<bf16_t>(h, r, h_out, w, y, rstd, D, eps);
}
