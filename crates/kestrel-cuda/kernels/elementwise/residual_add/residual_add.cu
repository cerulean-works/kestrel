// out[i] = h[i] + r[i]: the residual connection. h and out are the F32 residual stream
// (out may alias h for an in-place add); r is the branch output (F32 or BF16).
#include "common/kestrel.cuh"
using namespace kst;

template <typename T>
__device__ __forceinline__ void residual_add_impl(const float* h, const T* __restrict__ r, float* out, i64 n) {
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x)
        out[i] = h[i] + to_f32(r[i]);
}

extern "C" __global__ void residual_add_f32(const float* h, const float* r, float* out, i64 n) {
    residual_add_impl<float>(h, r, out, n);
}
extern "C" __global__ void residual_add_bf16(const float* h, const bf16_t* r, float* out, i64 n) {
    residual_add_impl<bf16_t>(h, r, out, n);
}
