// Test-data helpers for moe/layer: index-addressable pseudo-random fill (identical to
// registry::rand_vec on the host, so the CPU reference can regenerate any expert's
// weights without the device copy), and per-expert projection statistics of large
// gradients (sum_i x_i r_i and sum_i x_i^2, with r_i the same hash), so dW of every expert
// can be checked without copying tens of GB to the host.
#include "common/kestrel.cuh"
using namespace kst;

__device__ __forceinline__ float hash_val(unsigned long long seed, unsigned long long i, float scale) {
    unsigned long long z = seed + (i + 1ull) * 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    const float u = (float)(z >> 40) / 16777216.0f * 2.0f - 1.0f;
    return __fmul_rn(u, scale);
}

template <typename T>
__device__ __forceinline__ void fill_impl(T* out, i64 n, unsigned long long seed, float scale) {
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x)
        out[i] = from_f32<T>(hash_val(seed, (unsigned long long)i, scale));
}

extern "C" __global__ void moe_fill_hash_f32(float* out, i64 n, unsigned long long seed, float scale) {
    fill_impl<float>(out, n, seed, scale);
}
extern "C" __global__ void moe_fill_hash_bf16(bf16_t* out, i64 n, unsigned long long seed, float scale) {
    fill_impl<bf16_t>(out, n, seed, scale);
}

// grid (B, E), 256 threads: partial[(e*B + b)*2 + {0,1}] = (sum x r, sum x^2) over block b's
// share of expert e's `per` elements (r_i = hash(seed, i) with i local to the expert).
extern "C" __global__ void moe_proj_stats(const float* __restrict__ x, i64 per, unsigned long long seed,
                                          float* __restrict__ partial) {
    __shared__ double s0[256], s1[256];
    const int b = blockIdx.x, B = gridDim.x, e = blockIdx.y;
    const float* xe = x + (i64)e * per;
    const i64 lo = per * b / B, hi = per * (b + 1) / B;
    double a = 0.0, q = 0.0;
    for (i64 i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        const double v = xe[i];
        a += v * (double)hash_val(seed, (unsigned long long)i, 1.0f);
        q += v * v;
    }
    s0[threadIdx.x] = a;
    s1[threadIdx.x] = q;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (threadIdx.x < o) {
            s0[threadIdx.x] += s0[threadIdx.x + o];
            s1[threadIdx.x] += s1[threadIdx.x + o];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partial[((i64)e * B + b) * 2] = (float)s0[0];
        partial[((i64)e * B + b) * 2 + 1] = (float)s1[0];
    }
}
