// Cross-entropy over LM-head logits, forward and backward in place, with an optional
// final-logit softcap (Gemma): logits are the raw head outputs x; with cap > 0 the
// loss sees z = cap * tanh(x / cap) and the gradient carries dz/dx = 1 - (z / cap)^2.
//
//   row_loss[t] = logsumexp(z[t,:]) - z[t, target[t]]        (0 when target[t] < 0)
//   x[t, j]  <-  (softmax(z[t])_j - [j == target[t]]) * grad_scale * dz/dx
//
// Two algorithms over the same math (FP32 throughout, BF16 or F32 storage):
//   lce_ce3_*     three passes over the row (max, sum, gradient): the algorithm of
//                 loss/cross_entropy; with cap = 0 the code path is that kernel's.
//   lce_online_*  online softmax: one pass for (max, sum) with rescaling, one pass for
//                 the gradient; BF16 rows with V % 8 == 0 use 16-byte vector access.
#include "common/kestrel.cuh"
using namespace kst;

#define NEG_INF (-__int_as_float(0x7f800000))

// tanh(y) = 1 - 2 / (1 + e^{2y}) with the SFU exponential and division: absolute error
// ~1e-6 (the softmax sees absolute logit error; HF rounds the capped logits to BF16, 4e-3
// relative). Saturates to +-1 for large |y|.
__device__ __forceinline__ float fast_tanh(float y) { return 1.0f - __fdividef(2.0f, 1.0f + __expf(2.0f * y)); }

template <bool CAP>
__device__ __forceinline__ float capped(float x, float cap, float inv_cap) {
    return CAP ? cap * fast_tanh(x * inv_cap) : x;
}

// d z / d x at capped value z.
template <bool CAP>
__device__ __forceinline__ float cap_grad(float z, float inv_cap) {
    if (!CAP) return 1.0f;
    const float u = z * inv_cap;
    return 1.0f - u * u;
}

template <typename T, bool CAP>
__device__ __forceinline__ void ce3_impl(T* __restrict__ z, const int* __restrict__ target, float* __restrict__ row_loss,
                                         int V, float grad_scale, float cap) {
    __shared__ float scratch[32];
    const float inv_cap = CAP ? 1.0f / cap : 0.0f;
    const i64 row = blockIdx.x;
    T* zr = z + row * V;
    const int tgt = target[row];
    if (tgt < 0 || tgt >= V) {
        for (int j = threadIdx.x; j < V; j += blockDim.x) zr[j] = from_f32<T>(0.0f);
        if (threadIdx.x == 0) row_loss[row] = 0.0f;
        return;
    }
    float m = NEG_INF;
    for (int j = threadIdx.x; j < V; j += blockDim.x) m = fmaxf(m, capped<CAP>(to_f32(zr[j]), cap, inv_cap));
    m = block_max(m, scratch);
    float s = 0.0f;
    for (int j = threadIdx.x; j < V; j += blockDim.x) s += expf(capped<CAP>(to_f32(zr[j]), cap, inv_cap) - m);
    s = block_sum(s, scratch);
    const float lse = m + logf(s);
    const float zt = capped<CAP>(to_f32(zr[tgt]), cap, inv_cap);
    __syncthreads();  // every thread has read zr[tgt] before it is overwritten
    if (threadIdx.x == 0) row_loss[row] = lse - zt;
    const float inv = 1.0f / s;
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        const float zj = capped<CAP>(to_f32(zr[j]), cap, inv_cap);
        const float p = expf(zj - m) * inv;
        zr[j] = from_f32<T>((p - (j == tgt ? 1.0f : 0.0f)) * grad_scale * cap_grad<CAP>(zj, inv_cap));
    }
}

extern "C" __global__ void lce_ce3_f32(float* z, const int* t, float* l, int V, float gs, float cap) {
    if (cap > 0.0f) ce3_impl<float, true>(z, t, l, V, gs, cap); else ce3_impl<float, false>(z, t, l, V, gs, cap);
}
extern "C" __global__ void lce_ce3_bf16(bf16_t* z, const int* t, float* l, int V, float gs, float cap) {
    if (cap > 0.0f) ce3_impl<bf16_t, true>(z, t, l, V, gs, cap); else ce3_impl<bf16_t, false>(z, t, l, V, gs, cap);
}

// ---- online softmax ------------------------------------------------------------------

// Merges (m2, s2) into (m, s): s is a sum of exp(z - m).
__device__ __forceinline__ void lse_merge(float& m, float& s, float m2, float s2) {
    if (m2 == NEG_INF) return;
    if (m == NEG_INF) { m = m2; s = s2; return; }
    if (m2 > m) { s = s * expf(m - m2) + s2; m = m2; }
    else s += s2 * expf(m2 - m);
}

__device__ __forceinline__ void block_lse(float& m, float& s, float* sm, float* ss) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, m, o);
        const float s2 = __shfl_xor_sync(0xffffffffu, s, o);
        lse_merge(m, s, m2, s2);
    }
    __syncthreads();
    if (lane == 0) { sm[warp] = m; ss[warp] = s; }
    __syncthreads();
    if (warp == 0) {
        m = lane < warps ? sm[lane] : NEG_INF;
        s = lane < warps ? ss[lane] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float m2 = __shfl_xor_sync(0xffffffffu, m, o);
            const float s2 = __shfl_xor_sync(0xffffffffu, s, o);
            lse_merge(m, s, m2, s2);
        }
        if (lane == 0) { sm[0] = m; ss[0] = s; }
    }
    __syncthreads();
    m = sm[0];
    s = ss[0];
}

__device__ __forceinline__ void unpack8(const uint4 u, float f[8]) {
    const unsigned w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = __uint_as_float(w[i] << 16);
        f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

__device__ __forceinline__ uint4 pack8(const float f[8]) {
    unsigned w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        w[i] = (unsigned)from_f32<bf16_t>(f[2 * i]) | ((unsigned)from_f32<bf16_t>(f[2 * i + 1]) << 16);
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// BF16 rows, V % 8 == 0 (16-byte aligned rows).
template <bool CAP>
__device__ __forceinline__ void online_vec_impl(bf16_t* __restrict__ z, const int* __restrict__ target,
                                                float* __restrict__ row_loss, int V, float grad_scale, float cap) {
    __shared__ float sm[32], ss[32];
    __shared__ float zt_sh;
    const float inv_cap = CAP ? 1.0f / cap : 0.0f;
    const i64 row = blockIdx.x;
    uint4* zr = reinterpret_cast<uint4*>(z + row * V);
    const int nv = V >> 3;
    const int tgt = target[row];
    if (tgt < 0 || tgt >= V) {
        for (int j = threadIdx.x; j < nv; j += blockDim.x) zr[j] = make_uint4(0, 0, 0, 0);
        if (threadIdx.x == 0) row_loss[row] = 0.0f;
        return;
    }
    if (threadIdx.x == 0) zt_sh = capped<CAP>(to_f32(z[row * V + tgt]), cap, inv_cap);
    float m = NEG_INF, s = 0.0f;
    for (int j = threadIdx.x; j < nv; j += blockDim.x) {
        float f[8];
        unpack8(zr[j], f);
        float lm = NEG_INF;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            f[i] = capped<CAP>(f[i], cap, inv_cap);
            lm = fmaxf(lm, f[i]);
        }
        if (lm > m) {
            s = (m == NEG_INF) ? 0.0f : s * expf(m - lm);
            m = lm;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) s += expf(f[i] - m);
    }
    block_lse(m, s, sm, ss);  // syncs: zt_sh is visible, every read of the target is done
    if (threadIdx.x == 0) row_loss[row] = m + logf(s) - zt_sh;
    const float inv = 1.0f / s;
    for (int j = threadIdx.x; j < nv; j += blockDim.x) {
        float f[8];
        unpack8(zr[j], f);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float zj = capped<CAP>(f[i], cap, inv_cap);
            const float p = expf(zj - m) * inv;
            f[i] = (p - ((j << 3) + i == tgt ? 1.0f : 0.0f)) * grad_scale * cap_grad<CAP>(zj, inv_cap);
        }
        zr[j] = pack8(f);
    }
}

// Any storage type and V (scalar access).
template <typename T, bool CAP>
__device__ __forceinline__ void online_impl(T* __restrict__ z, const int* __restrict__ target, float* __restrict__ row_loss,
                                            int V, float grad_scale, float cap) {
    __shared__ float sm[32], ss[32];
    __shared__ float zt_sh;
    const float inv_cap = CAP ? 1.0f / cap : 0.0f;
    const i64 row = blockIdx.x;
    T* zr = z + row * V;
    const int tgt = target[row];
    if (tgt < 0 || tgt >= V) {
        for (int j = threadIdx.x; j < V; j += blockDim.x) zr[j] = from_f32<T>(0.0f);
        if (threadIdx.x == 0) row_loss[row] = 0.0f;
        return;
    }
    if (threadIdx.x == 0) zt_sh = capped<CAP>(to_f32(zr[tgt]), cap, inv_cap);
    float m = NEG_INF, s = 0.0f;
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        const float x = capped<CAP>(to_f32(zr[j]), cap, inv_cap);
        if (x > m) {
            s = (m == NEG_INF) ? 0.0f : s * expf(m - x);
            m = x;
        }
        s += expf(x - m);
    }
    block_lse(m, s, sm, ss);
    if (threadIdx.x == 0) row_loss[row] = m + logf(s) - zt_sh;
    const float inv = 1.0f / s;
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        const float zj = capped<CAP>(to_f32(zr[j]), cap, inv_cap);
        const float p = expf(zj - m) * inv;
        zr[j] = from_f32<T>((p - (j == tgt ? 1.0f : 0.0f)) * grad_scale * cap_grad<CAP>(zj, inv_cap));
    }
}

extern "C" __global__ void lce_online_vec_bf16(bf16_t* z, const int* t, float* l, int V, float gs, float cap) {
    if (cap > 0.0f) online_vec_impl<true>(z, t, l, V, gs, cap); else online_vec_impl<false>(z, t, l, V, gs, cap);
}
extern "C" __global__ void lce_online_bf16(bf16_t* z, const int* t, float* l, int V, float gs, float cap) {
    if (cap > 0.0f) online_impl<bf16_t, true>(z, t, l, V, gs, cap); else online_impl<bf16_t, false>(z, t, l, V, gs, cap);
}
extern "C" __global__ void lce_online_f32(float* z, const int* t, float* l, int V, float gs, float cap) {
    if (cap > 0.0f) online_impl<float, true>(z, t, l, V, gs, cap); else online_impl<float, false>(z, t, l, V, gs, cap);
}

// out[0] (+)= scale * sum(row_loss[0..n]), summed in a fixed order (one block).
extern "C" __global__ void lce_loss_sum(const float* __restrict__ row_loss, float* __restrict__ out, i64 n, float scale,
                                        int accumulate) {
    __shared__ float scratch[32];
    float s = 0.0f;
    for (i64 i = threadIdx.x; i < n; i += blockDim.x) s += row_loss[i];
    s = block_sum(s, scratch);
    if (threadIdx.x == 0) out[0] = accumulate ? out[0] + s * scale : s * scale;
}

// ---- test and benchmark helpers ------------------------------------------------------

// Deterministic test values, reproduced bit for bit on the host (`hash_value`):
// v[i] = bf16(scale * (u24(fmix32(i ^ seed)) * 2^-23 - 1)), scale a power of two.
__device__ __forceinline__ unsigned fmix32(unsigned h) {
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

extern "C" __global__ void lce_hash_fill_bf16(bf16_t* __restrict__ out, i64 n, unsigned seed, float scale) {
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) {
        const unsigned h = fmix32((unsigned)i ^ seed);
        const float u = __fmul_rn((float)(h >> 8), 1.1920928955078125e-7f);  // 2^-23
        out[i] = from_f32<bf16_t>(__fmul_rn(__fsub_rn(u, 1.0f), scale));
    }
}

// Per block b: part[3b] = max |a - r|, part[3b+1] = sum (a - r)^2, part[3b+2] = sum r^2.
extern "C" __global__ void lce_diff_stats(const float* __restrict__ a, const float* __restrict__ r, i64 n,
                                          float* __restrict__ part) {
    __shared__ float scratch[32];
    float mx = 0.0f, d2 = 0.0f, r2 = 0.0f;
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) {
        const float d = a[i] - r[i];
        mx = fmaxf(mx, (d == d) ? fabsf(d) : __int_as_float(0x7f800000));
        d2 += d * d;
        r2 += r[i] * r[i];
    }
    mx = block_max(mx, scratch);
    d2 = block_sum(d2, scratch);
    r2 = block_sum(r2, scratch);
    if (threadIdx.x == 0) {
        part[3 * blockIdx.x] = mx;
        part[3 * blockIdx.x + 1] = d2;
        part[3 * blockIdx.x + 2] = r2;
    }
}
