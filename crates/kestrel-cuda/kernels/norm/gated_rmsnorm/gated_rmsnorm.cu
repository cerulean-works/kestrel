// Qwen3.5 / Qwen4 gated RMSNorm (C147, HF Qwen3_5RMSNormGated) over groups of D = 128:
//   xf = x.float(); r = rsqrt(mean(xf^2) + eps)
//   y  = ((w * T(xf * r)) * silu(z.float())).to(T)          (w F32 [128], plain w)
// x: GDN output [T, H*128] dense; z: columns [col, col + H*128) of a [T, ld] matrix; y dense.
// Saved: rstd [T*H] F32.
//
// Backward (autograd; T = BF16 rounds where torch keeps BF16 tensors):
//   q = w * nb (nb = T(xf*r)), s = silu(zf), dp = dy.float()
//   dq = dp * s;  ds = dp * q;  dz = T(ds * sig * (1 + zf * (1 - sig)))
//   dw += sum dq * nb;  dn = float(T(dq * w))
//   dxf = dn * r + 2 * xf * ((-0.5 * sum(dn * xf) * r^3) / D);  dx = T(dxf)
// dw: per-block partials over a fixed group partition, then a fixed-order column sum.
//
// A group of 128 elements is handled by L = 128 / V lanes of V consecutive elements (V = 8:
// 16-byte BF16 vectors; V = 4 when the z view is only 4-element aligned).
#include "common/kestrel.cuh"
using namespace kst;

#define GD 128
#define GR_THREADS 256

template <typename T> __device__ __forceinline__ float rnd(float v) { return to_f32(from_f32<T>(v)); }

template <int V> __device__ __forceinline__ void ldv(const float* p, float* o) {
#pragma unroll
    for (int k = 0; k < V; k += 4) {
        const float4 a = *reinterpret_cast<const float4*>(p + k);
        o[k] = a.x; o[k + 1] = a.y; o[k + 2] = a.z; o[k + 3] = a.w;
    }
}
template <int V> __device__ __forceinline__ void ldv(const bf16_t* p, float* o) {
    if (V == 8) {
        const uint4 q = *reinterpret_cast<const uint4*>(p);
        const unsigned w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            o[2 * k] = __uint_as_float(w[k] << 16);
            o[2 * k + 1] = __uint_as_float(w[k] & 0xffff0000u);
        }
    } else {
        const uint2 q = *reinterpret_cast<const uint2*>(p);
        const unsigned w[2] = {q.x, q.y};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            o[2 * k] = __uint_as_float(w[k] << 16);
            o[2 * k + 1] = __uint_as_float(w[k] & 0xffff0000u);
        }
    }
}
template <int V> __device__ __forceinline__ void stv(float* p, const float* v) {
#pragma unroll
    for (int k = 0; k < V; k += 4) {
        float4 a;
        a.x = v[k]; a.y = v[k + 1]; a.z = v[k + 2]; a.w = v[k + 3];
        *reinterpret_cast<float4*>(p + k) = a;
    }
}
__device__ __forceinline__ unsigned pack2(float a, float b) {
    return (unsigned)from_f32<bf16_t>(a) | ((unsigned)from_f32<bf16_t>(b) << 16);
}
template <int V> __device__ __forceinline__ void stv(bf16_t* p, const float* v) {
    if (V == 8) {
        uint4 q;
        q.x = pack2(v[0], v[1]); q.y = pack2(v[2], v[3]); q.z = pack2(v[4], v[5]); q.w = pack2(v[6], v[7]);
        *reinterpret_cast<uint4*>(p) = q;
    } else {
        uint2 q;
        q.x = pack2(v[0], v[1]); q.y = pack2(v[2], v[3]);
        *reinterpret_cast<uint2*>(p) = q;
    }
}

// Sum over the L lanes of a group (L = 16 or 32 consecutive lanes of a warp).
template <int L> __device__ __forceinline__ float group_sum(float v) {
#pragma unroll
    for (int o = L / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

template <typename T, int V>
__device__ __forceinline__ void gr_fwd(const T* __restrict__ x, const T* __restrict__ z, i64 ldz,
                                       const float* __restrict__ w, T* __restrict__ y, float* __restrict__ rstd,
                                       i64 groups, int heads, float eps) {
    constexpr int L = GD / V, GPB = GR_THREADS / L;  // lanes per group, groups per block pass
    const int lane = threadIdx.x % L, slot = threadIdx.x / L;
    const int c0 = lane * V;
    float wv[V];
    ldv<V>(w + c0, wv);
    // Block-uniform loop so every lane of a warp reaches the shuffles; tail groups idle.
    for (i64 base = (i64)blockIdx.x * GPB; base < groups; base += (i64)gridDim.x * GPB) {
        const i64 gi = base + slot;
        const bool ok = gi < groups;
        const i64 t = ok ? gi / heads : 0;
        const int h = ok ? (int)(gi - t * heads) : 0;
        float xv[V], zv[V], o[V];
        if (ok) {
            ldv<V>(x + gi * GD + c0, xv);
            ldv<V>(z + t * ldz + (i64)h * GD + c0, zv);
        } else {
#pragma unroll
            for (int k = 0; k < V; ++k) xv[k] = zv[k] = 0.0f;
        }
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < V; ++k) ss += xv[k] * xv[k];
        ss = group_sum<L>(ss);
        const float r = rsqrtf(ss / (float)GD + eps);
#pragma unroll
        for (int k = 0; k < V; ++k) o[k] = (wv[k] * rnd<T>(xv[k] * r)) * silu(zv[k]);
        if (ok) {
            stv<V>(y + gi * GD + c0, o);
            if (lane == 0) rstd[gi] = r;
        }
    }
}

template <typename T, int V>
__device__ __forceinline__ void gr_bwd(const T* __restrict__ dy, const T* __restrict__ x, const T* __restrict__ z,
                                       i64 ldz, const float* __restrict__ w, const float* __restrict__ rstd,
                                       T* __restrict__ dx, T* __restrict__ dz, i64 lddz, float* __restrict__ partial,
                                       i64 groups, int heads) {
    constexpr int L = GD / V, GPB = GR_THREADS / L;
    __shared__ float s_dw[GPB][GD + 1];
    const int lane = threadIdx.x % L, slot = threadIdx.x / L;
    const int c0 = lane * V;
    float wv[V], dwacc[V];
    ldv<V>(w + c0, wv);
#pragma unroll
    for (int k = 0; k < V; ++k) dwacc[k] = 0.0f;
    for (i64 base = (i64)blockIdx.x * GPB; base < groups; base += (i64)gridDim.x * GPB) {
        const i64 gi = base + slot;
        const bool ok = gi < groups;
        const i64 t = ok ? gi / heads : 0;
        const int h = ok ? (int)(gi - t * heads) : 0;
        float dv[V], xv[V], zv[V], ox[V], oz[V], dn[V];
        if (ok) {
            ldv<V>(dy + gi * GD + c0, dv);
            ldv<V>(x + gi * GD + c0, xv);
            ldv<V>(z + t * ldz + (i64)h * GD + c0, zv);
        } else {
#pragma unroll
            for (int k = 0; k < V; ++k) dv[k] = xv[k] = zv[k] = 0.0f;
        }
        const float r = ok ? rstd[gi] : 0.0f;
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < V; ++k) {
            const float nb = rnd<T>(xv[k] * r);
            const float q = wv[k] * nb;
            const float sig = 1.0f / (1.0f + expf(-zv[k]));
            const float s = zv[k] / (1.0f + expf(-zv[k]));
            const float dq = dv[k] * s;
            const float ds = dv[k] * q;
            oz[k] = ds * sig * (1.0f + zv[k] * (1.0f - sig));
            dwacc[k] += dq * nb;
            dn[k] = rnd<T>(dq * wv[k]);
            dot += dn[k] * xv[k];
        }
        dot = group_sum<L>(dot);
        const float c = (-0.5f * dot * (r * r * r)) / (float)GD;
#pragma unroll
        for (int k = 0; k < V; ++k) ox[k] = dn[k] * r + 2.0f * xv[k] * c;
        if (ok) {
            stv<V>(dx + gi * GD + c0, ox);
            stv<V>(dz + t * lddz + (i64)h * GD + c0, oz);
        }
    }
#pragma unroll
    for (int k = 0; k < V; ++k) s_dw[slot][c0 + k] = dwacc[k];
    __syncthreads();
    if (threadIdx.x < GD) {
        float s = 0.0f;
#pragma unroll
        for (int g = 0; g < GPB; ++g) s += s_dw[g][threadIdx.x];
        partial[(i64)blockIdx.x * GD + threadIdx.x] = s;
    }
}

// dw[j] (+)= sum over blocks of partial[b][j], fixed order (32 x 16 threads, 4 blocks of 32 cols).
#define GR_CS_ROWS 16
extern "C" __global__ void __launch_bounds__(32 * GR_CS_ROWS) gated_rmsnorm_colsum(const float* __restrict__ partial,
                                                                                  float* __restrict__ dw, int blocks) {
    __shared__ float part[GR_CS_ROWS][33];
    const int j = blockIdx.x * 32 + threadIdx.x;
    float s = 0.0f;
    for (int b = threadIdx.y; b < blocks; b += GR_CS_ROWS) s += partial[(i64)b * GD + j];
    part[threadIdx.y][threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.y == 0) {
        float t = 0.0f;
#pragma unroll
        for (int r = 0; r < GR_CS_ROWS; ++r) t += part[r][threadIdx.x];
        dw[j] += t;
    }
}

#define GR_ENTRY(S, T, V)                                                                                           \
    extern "C" __global__ void __launch_bounds__(GR_THREADS)                                                        \
        gated_rmsnorm_fwd_v##V##_##S(const T* x, const T* z, i64 ldz, const float* w, T* y, float* rstd, i64 groups, \
                                     int heads, float eps) {                                                        \
        gr_fwd<T, V>(x, z, ldz, w, y, rstd, groups, heads, eps);                                                    \
    }                                                                                                               \
    extern "C" __global__ void __launch_bounds__(GR_THREADS)                                                        \
        gated_rmsnorm_bwd_v##V##_##S(const T* dy, const T* x, const T* z, i64 ldz, const float* w,                  \
                                     const float* rstd, T* dx, T* dz, i64 lddz, float* partial, i64 groups,         \
                                     int heads) {                                                                   \
        gr_bwd<T, V>(dy, x, z, ldz, w, rstd, dx, dz, lddz, partial, groups, heads);                                 \
    }
GR_ENTRY(bf16, bf16_t, 8)
GR_ENTRY(bf16, bf16_t, 4)
GR_ENTRY(f32, float, 8)
GR_ENTRY(f32, float, 4)
