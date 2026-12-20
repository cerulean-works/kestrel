// Precision casts: y = (T_out) x, rounding to nearest even.
#include "common/kestrel.cuh"
using namespace kst;

extern "C" __global__ void cast_f32_bf16(const float* __restrict__ x, bf16_t* __restrict__ y, i64 n) {
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x)
        y[i] = from_f32<bf16_t>(x[i]);
}
extern "C" __global__ void cast_bf16_f32(const bf16_t* __restrict__ x, float* __restrict__ y, i64 n) {
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x)
        y[i] = to_f32(x[i]);
}
