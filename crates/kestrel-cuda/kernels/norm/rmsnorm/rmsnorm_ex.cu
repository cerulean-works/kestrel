// General RMSNorm (00.5 C004 RMSNorm, C002 QK-Norm): every HF variant of the host models.
//
// Geometry: `rows` rows of `heads` groups of `G` contiguous elements. Element (t, h, i) of a
// tensor lives at `t * row_stride + h * head_stride + i`, so a per-head QK-norm can read q
// straight out of a fused projection output (Qwen3.5 q|gate per head) and write dq back in place.
// Plain RMSNorm is heads = 1, G = D.
//
//   rstd[t,h] = 1 / sqrt(mean_i x[t,h,i]^2 + eps)                     (FP32, saved for backward)
//   w_eff[i]  = offset + w[col]     col = i (weight shared by heads) or h*G + i (full width);
//               w == NULL means no weight (w_eff = 1, Gemma 4 v_norm, Llama 4 L2 norm)
//   cast == 0 (after):  y = T(x * rstd * w_eff)                  Gemma 4, Qwen3.5, Qwen4, DeepSeek V4, Nemotron-H
//   cast == 1 (before): y = T(bf16(x * rstd) * w_eff)            Llama 4, Huginn (HF casts x̂ to the input dtype first)
//   cast == 2 (rstd):   y = T(x * bf16(rstd) * w_eff)            DeepSeek V4 UnweightedRMSNorm (rstd cast to x.dtype)
//
// Optional fused residual add (dense layouts only): x <- x + res, written to h_out (F32, may
// alias x) before the norm, the add_rmsnorm pattern for every cast mode.
//
// Backward (x̂ = x * rstd, g = dy * w_eff):
//   dx[t,h,i] (+)= rstd * (g_i - x̂_i * mean_j(g_j x̂_j))
//   dw[col]   (+)= sum dy * x̂'      x̂' = bf16(x̂) for cast 1, x * bf16(rstd) for cast 2, else x̂
//                  (over t, and over h when the weight is shared; per-block partials + colsum, deterministic)
//
// Kernels: `warp` (one warp per group, G <= 512, 8 groups per block), `block` (one block per
// group, G <= 8192, x/dy cached in registers; `_vN` = N 4-element chunks per thread, the
// smallest that covers G, so narrow rows use few registers and more threads fit an SM) and `big` (one block per group, any G, re-reads
// memory; DeepSeek mHC input norm over 4 x 5120). All need G % 4 == 0 and 4-element aligned
// strides and pointers (vector loads).
#include "common/kestrel.cuh"
using namespace kst;

// MAXV (template): 4-element chunks per thread in the cached kernels (1, 2 or 4).
#define NX_WARPS 8 // groups per block in the warp kernel

__device__ __forceinline__ void ld4(const float* p, float* o) {
    const float4 q = *reinterpret_cast<const float4*>(p);
    o[0] = q.x;
    o[1] = q.y;
    o[2] = q.z;
    o[3] = q.w;
}
__device__ __forceinline__ void ld4(const bf16_t* p, float* o) {
    const uint2 q = *reinterpret_cast<const uint2*>(p);
    o[0] = __uint_as_float(q.x << 16);
    o[1] = __uint_as_float(q.x & 0xffff0000u);
    o[2] = __uint_as_float(q.y << 16);
    o[3] = __uint_as_float(q.y & 0xffff0000u);
}
__device__ __forceinline__ void st4(float* p, const float* v) {
    float4 q;
    q.x = v[0];
    q.y = v[1];
    q.z = v[2];
    q.w = v[3];
    *reinterpret_cast<float4*>(p) = q;
}
__device__ __forceinline__ void st4(bf16_t* p, const float* v) {
    uint2 q;
    q.x = (unsigned)from_f32<bf16_t>(v[0]) | ((unsigned)from_f32<bf16_t>(v[1]) << 16);
    q.y = (unsigned)from_f32<bf16_t>(v[2]) | ((unsigned)from_f32<bf16_t>(v[3]) << 16);
    *reinterpret_cast<uint2*>(p) = q;
}
// dx (+)= v
template <typename T>
__device__ __forceinline__ void st4_acc(T* p, const float* v, int acc) {
    float o[4] = {v[0], v[1], v[2], v[3]};
    if (acc) {
        float old[4];
        ld4(p, old);
#pragma unroll
        for (int k = 0; k < 4; ++k) o[k] = old[k] + v[k];
    }
    st4(p, o);
}

// TEAM = 32: a warp per group. TEAM = 0: the whole block per group.
template <int TEAM> __device__ __forceinline__ int team_lane() { return TEAM ? (threadIdx.x & 31) : threadIdx.x; }
template <int TEAM> __device__ __forceinline__ int team_size() { return TEAM ? 32 : blockDim.x; }
template <int TEAM> __device__ __forceinline__ int team_id() { return TEAM ? (threadIdx.x >> 5) : 0; }
template <int TEAM> __device__ __forceinline__ int teams() { return TEAM ? (blockDim.x >> 5) : 1; }
template <int TEAM> __device__ __forceinline__ float team_sum(float v, float* scratch) {
    return TEAM ? warp_sum(v) : block_sum(v, scratch);
}

// rs = rstd as applied (bf16-rounded for cast 2).
__device__ __forceinline__ float norm_out(float x, float rs, float weff, int cast) {
    float xh = x * rs;
    if (cast == 1) xh = round_bf16(xh);
    return xh * weff;
}

// w_eff = offset + w[i..i+4], or 1 without a weight.
__device__ __forceinline__ void load_weff(const float* wg, int i, float offset, float* o) {
    if (wg) {
        ld4(wg + i, o);
#pragma unroll
        for (int k = 0; k < 4; ++k) o[k] += offset;
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) o[k] = 1.0f;
    }
}

// ---------------------------------------------------------------- forward (cached)
template <typename TX, typename TY, int TEAM, int MAXV>
__device__ __forceinline__ void nx_fwd(const TX* x, i64 x_rs, i64 x_hs, const TY* __restrict__ res, float* h_out,
                                       const float* __restrict__ w, int w_full, float offset, TY* __restrict__ y,
                                       i64 y_rs, i64 y_hs, float* __restrict__ rstd, i64 groups, int heads, int G,
                                       float eps, int cast) {
    __shared__ float scratch[32];
    const int lane = team_lane<TEAM>(), ts = team_size<TEAM>();
    const i64 step = (i64)gridDim.x * teams<TEAM>();
    for (i64 gi = (i64)blockIdx.x * teams<TEAM>() + team_id<TEAM>(); gi < groups; gi += step) {
        const i64 t = gi / heads;
        const int h = (int)(gi - t * heads);
        const i64 xo = t * x_rs + (i64)h * x_hs;
        const float* wg = w ? w + (w_full ? (i64)h * G : 0) : nullptr;
        float v[MAXV][4], wv[MAXV][4];
        float ss = 0.0f;
#pragma unroll
        for (int c = 0; c < MAXV; ++c) {
            const int i = (lane + c * ts) * 4;
            if (i < G) {
                ld4(x + xo + i, v[c]);
                // MAXV <= 2: weights load with x, off the critical path after the reduction
                // (with 4 chunks the extra registers cost more occupancy than they save).
                if (MAXV <= 2) load_weff(wg, i, offset, wv[c]);
                if (res) {
                    float r4[4];
                    ld4(res + xo + i, r4);
#pragma unroll
                    for (int k = 0; k < 4; ++k) v[c][k] += r4[k];
                    st4(h_out + xo + i, v[c]);
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) ss = fmaf(v[c][k], v[c][k], ss);
            }
        }
        ss = team_sum<TEAM>(ss, scratch);
        const float r = rsqrtf(ss / (float)G + eps);
        if (lane == 0) rstd[gi] = r;
        const float rs = cast == 2 ? round_bf16(r) : r;
        TY* yg = y + t * y_rs + (i64)h * y_hs;
#pragma unroll
        for (int c = 0; c < MAXV; ++c) {
            const int i = (lane + c * ts) * 4;
            if (i < G) {
                if (MAXV > 2) load_weff(wg, i, offset, wv[c]);
                float o[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) o[k] = norm_out(v[c][k], rs, wv[c][k], cast);
                st4(yg + i, o);
            }
        }
    }
}

// ---------------------------------------------------------------- forward (big G, uncached)
template <typename TX, typename TY>
__device__ __forceinline__ void nx_fwd_big(const TX* x, i64 x_rs, i64 x_hs, const TY* __restrict__ res, float* h_out,
                                           const float* __restrict__ w, int w_full, float offset, TY* __restrict__ y,
                                           i64 y_rs, i64 y_hs, float* __restrict__ rstd, i64 groups, int heads, int G,
                                           float eps, int cast) {
    __shared__ float scratch[32];
    for (i64 gi = blockIdx.x; gi < groups; gi += gridDim.x) {
        const i64 t = gi / heads;
        const int h = (int)(gi - t * heads);
        const i64 xo = t * x_rs + (i64)h * x_hs;
        // With a residual the sum is written to h_out and read back from there.
        const float* hx = res ? h_out + xo : nullptr;
        float ss = 0.0f;
        for (int i = threadIdx.x * 4; i < G; i += blockDim.x * 4) {
            float v[4];
            ld4(x + xo + i, v);
            if (res) {
                float r4[4];
                ld4(res + xo + i, r4);
#pragma unroll
                for (int k = 0; k < 4; ++k) v[k] += r4[k];
                st4(h_out + xo + i, v);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) ss = fmaf(v[k], v[k], ss);
        }
        ss = block_sum(ss, scratch);  // syncs the block, so h_out is visible below
        const float r = rsqrtf(ss / (float)G + eps);
        if (threadIdx.x == 0) rstd[gi] = r;
        const float rs = cast == 2 ? round_bf16(r) : r;
        const float* wg = w ? w + (w_full ? (i64)h * G : 0) : nullptr;
        TY* yg = y + t * y_rs + (i64)h * y_hs;
        for (int i = threadIdx.x * 4; i < G; i += blockDim.x * 4) {
            float v[4];
            if (hx) ld4(hx + i, v);
            else ld4(x + xo + i, v);
            float wv[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            if (wg) {
                ld4(wg + i, wv);
#pragma unroll
                for (int k = 0; k < 4; ++k) wv[k] += offset;
            }
            float o[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) o[k] = norm_out(v[k], rs, wv[k], cast);
            st4(yg + i, o);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------- backward (cached)
// Weight shared by heads (or heads == 1): blocks loop over all groups and dw columns are i.
// Full-width weight with heads > 1: blockIdx.y = h, blocks loop over rows, columns h*G + i.
// dw_partial is [gridDim.x, P] with P = G (shared) or heads*G (full); NULL when there is no weight.
template <typename TX, typename TY, typename TD, int TEAM, int MAXV>
__device__ __forceinline__ void nx_bwd(const TY* __restrict__ dy, i64 dy_rs, i64 dy_hs, const TX* __restrict__ x,
                                       i64 x_rs, i64 x_hs, const float* __restrict__ w, int w_full, float offset,
                                       const float* __restrict__ rstd, TD* dx, i64 dx_rs, i64 dx_hs, int acc_dx,
                                       float* __restrict__ dw_partial, int rows, int heads, int G, int cast) {
    __shared__ float scratch[32];
    __shared__ float sdw[TEAM ? NX_WARPS * 32 * 4 * MAXV : 1];
    const int lane = team_lane<TEAM>(), ts = team_size<TEAM>();
    const bool full = w_full && heads > 1;
    const i64 count = full ? (i64)rows : (i64)rows * heads;
    const int hfix = full ? blockIdx.y : 0;
    float acc[MAXV][4];
#pragma unroll
    for (int c = 0; c < MAXV; ++c)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[c][k] = 0.0f;

    const i64 step = (i64)gridDim.x * teams<TEAM>();
    for (i64 s = (i64)blockIdx.x * teams<TEAM>() + team_id<TEAM>(); s < count; s += step) {
        const i64 gi = full ? s * heads + hfix : s;
        const i64 t = gi / heads;
        const int h = (int)(gi - t * heads);
        const TX* xg = x + t * x_rs + (i64)h * x_hs;
        const TY* dyg = dy + t * dy_rs + (i64)h * dy_hs;
        const float* wg = w ? (w_full ? w + (i64)h * G : w) : nullptr;
        const float r = rstd[gi];
        const float rs = cast == 2 ? round_bf16(r) : r;
        float xv[MAXV][4], gv[MAXV][4];
        float dot = 0.0f;
#pragma unroll
        for (int c = 0; c < MAXV; ++c) {
            const int i = (lane + c * ts) * 4;
            if (i < G) {
                float d4[4], w4[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                ld4(xg + i, xv[c]);
                ld4(dyg + i, d4);
                if (wg) {
                    ld4(wg + i, w4);
#pragma unroll
                    for (int k = 0; k < 4; ++k) w4[k] += offset;
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float xh = xv[c][k] * r;
                    if (dw_partial) {
                        float xq = xv[c][k] * rs;
                        if (cast == 1) xq = round_bf16(xq);
                        acc[c][k] = fmaf(d4[k], xq, acc[c][k]);
                    }
                    gv[c][k] = d4[k] * w4[k];
                    dot = fmaf(gv[c][k], xh, dot);
                }
            }
        }
        dot = team_sum<TEAM>(dot, scratch) / (float)G;
        TD* dxg = dx + t * dx_rs + (i64)h * dx_hs;
#pragma unroll
        for (int c = 0; c < MAXV; ++c) {
            const int i = (lane + c * ts) * 4;
            if (i < G) {
                float o[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) o[k] = r * (gv[c][k] - xv[c][k] * r * dot);
                st4_acc(dxg + i, o, acc_dx);
            }
        }
    }
    if (!dw_partial) return;
    const i64 P = full ? (i64)heads * G : (i64)G;
    float* part = dw_partial + (i64)blockIdx.x * P + (full ? (i64)hfix * G : 0);
    if (TEAM) {
        // Warps add their columns in warp order (deterministic).
        const int warp = team_id<TEAM>();
#pragma unroll
        for (int c = 0; c < MAXV; ++c)
#pragma unroll
            for (int k = 0; k < 4; ++k) sdw[warp * (32 * 4 * MAXV) + (lane + c * 32) * 4 + k] = acc[c][k];
        __syncthreads();
        const int nw = teams<TEAM>();
        for (int i = threadIdx.x; i < G; i += blockDim.x) {
            float sum = 0.0f;
            for (int v = 0; v < nw; ++v) sum += sdw[v * (32 * 4 * MAXV) + i];
            part[i] = sum;
        }
    } else {
#pragma unroll
        for (int c = 0; c < MAXV; ++c) {
            const int i = (lane + c * ts) * 4;
            if (i < G) st4(part + i, acc[c]);
        }
    }
}

// ---------------------------------------------------------------- backward (big G, uncached)
template <typename TX, typename TY, typename TD>
__device__ __forceinline__ void nx_bwd_big(const TY* __restrict__ dy, i64 dy_rs, i64 dy_hs, const TX* __restrict__ x,
                                           i64 x_rs, i64 x_hs, const float* __restrict__ w, int w_full, float offset,
                                           const float* __restrict__ rstd, TD* dx, i64 dx_rs, i64 dx_hs, int acc_dx,
                                           float* __restrict__ dw_partial, int rows, int heads, int G, int cast) {
    __shared__ float scratch[32];
    const bool full = w_full && heads > 1;
    const i64 count = full ? (i64)rows : (i64)rows * heads;
    const int hfix = full ? blockIdx.y : 0;
    const i64 P = full ? (i64)heads * G : (i64)G;
    float* part = dw_partial ? dw_partial + (i64)blockIdx.x * P + (full ? (i64)hfix * G : 0) : nullptr;
    if (part) {
        const float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        // Each thread owns the same 4-column chunks below, so no synchronisation is needed.
        for (int i = threadIdx.x * 4; i < G; i += blockDim.x * 4) st4(part + i, z);
    }
    for (i64 s = blockIdx.x; s < count; s += gridDim.x) {
        const i64 gi = full ? s * heads + hfix : s;
        const i64 t = gi / heads;
        const int h = (int)(gi - t * heads);
        const TX* xg = x + t * x_rs + (i64)h * x_hs;
        const TY* dyg = dy + t * dy_rs + (i64)h * dy_hs;
        const float* wg = w ? (w_full ? w + (i64)h * G : w) : nullptr;
        const float r = rstd[gi];
        const float rs = cast == 2 ? round_bf16(r) : r;
        float dot = 0.0f;
        for (int i = threadIdx.x * 4; i < G; i += blockDim.x * 4) {
            float x4[4], d4[4], w4[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            ld4(xg + i, x4);
            ld4(dyg + i, d4);
            if (wg) {
                ld4(wg + i, w4);
#pragma unroll
                for (int k = 0; k < 4; ++k) w4[k] += offset;
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) dot = fmaf(d4[k] * w4[k], x4[k] * r, dot);
        }
        dot = block_sum(dot, scratch) / (float)G;
        TD* dxg = dx + t * dx_rs + (i64)h * dx_hs;
        for (int i = threadIdx.x * 4; i < G; i += blockDim.x * 4) {
            float x4[4], d4[4], w4[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            ld4(xg + i, x4);
            ld4(dyg + i, d4);
            if (wg) {
                ld4(wg + i, w4);
#pragma unroll
                for (int k = 0; k < 4; ++k) w4[k] += offset;
            }
            float o[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) o[k] = r * (d4[k] * w4[k] - x4[k] * r * dot);
            st4_acc(dxg + i, o, acc_dx);
            if (part) {
                float p4[4];
                ld4(part + i, p4);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float xq = x4[k] * rs;
                    if (cast == 1) xq = round_bf16(xq);
                    p4[k] = fmaf(d4[k], xq, p4[k]);
                }
                st4(part + i, p4);
            }
        }
    }
}

// dw[j] (+)= sum_b partial[b, j]. Block (32, NX_CS_ROWS): threadIdx.x picks the column
// (coalesced), threadIdx.y sums rows y, y + NX_CS_ROWS, ...; the row sums are then added in y
// order. The partition is fixed, so the result is deterministic. (A single thread per column
// summing hundreds of partial rows serially was the dγ bottleneck: Nest 32fa4d77.)
#define NX_CS_ROWS 16
extern "C" __global__ void __launch_bounds__(32 * NX_CS_ROWS) nx_colsum(const float* __restrict__ partial,
                                                                       float* __restrict__ dw, int blocks, int P,
                                                                       int accumulate) {
    __shared__ float part[NX_CS_ROWS][33];
    const int j = blockIdx.x * 32 + threadIdx.x;
    float s = 0.0f;
    if (j < P)
        for (int b = threadIdx.y; b < blocks; b += NX_CS_ROWS) s += partial[(i64)b * P + j];
    part[threadIdx.y][threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.y == 0 && j < P) {
        float t = 0.0f;
#pragma unroll
        for (int r = 0; r < NX_CS_ROWS; ++r) t += part[r][threadIdx.x];
        dw[j] = accumulate ? dw[j] + t : t;
    }
}

// ---------------------------------------------------------------- entry points
#define NX_FWD_ARGS(TX, TY)                                                                                         \
    const TX *x, i64 x_rs, i64 x_hs, const TY *res, float *h_out, const float *w, int w_full, float offset, TY *y, \
        i64 y_rs, i64 y_hs, float *rstd, i64 groups, int heads, int G, float eps, int cast
#define NX_FWD_PASS x, x_rs, x_hs, res, h_out, w, w_full, offset, y, y_rs, y_hs, rstd, groups, heads, G, eps, cast

#define NX_FWD_V(SX, SY, TX, TY, V)                                                                              \
    extern "C" __global__ void __launch_bounds__(32 * NX_WARPS) nx_fwd_warp_v##V##_##SX##_##SY(NX_FWD_ARGS(TX, TY)) { \
        nx_fwd<TX, TY, 32, V>(NX_FWD_PASS);                                                                         \
    }                                                                                                               \
    extern "C" __global__ void __launch_bounds__(512) nx_fwd_block_v##V##_##SX##_##SY(NX_FWD_ARGS(TX, TY)) {        \
        nx_fwd<TX, TY, 0, V>(NX_FWD_PASS);                                                                          \
    }
#define NX_FWD(SX, SY, TX, TY)                                                                                     \
    NX_FWD_V(SX, SY, TX, TY, 1)                                                                                    \
    NX_FWD_V(SX, SY, TX, TY, 2)                                                                                    \
    NX_FWD_V(SX, SY, TX, TY, 4)                                                                                    \
    extern "C" __global__ void __launch_bounds__(1024) nx_fwd_big_##SX##_##SY(NX_FWD_ARGS(TX, TY)) {              \
        nx_fwd_big<TX, TY>(NX_FWD_PASS);                                                                           \
    }

NX_FWD(f32, f32, float, float)
NX_FWD(f32, bf16, float, bf16_t)
NX_FWD(bf16, f32, bf16_t, float)
NX_FWD(bf16, bf16, bf16_t, bf16_t)

#define NX_BWD_ARGS(TX, TY, TD)                                                                                      \
    const TY *dy, i64 dy_rs, i64 dy_hs, const TX *x, i64 x_rs, i64 x_hs, const float *w, int w_full, float offset, \
        const float *rstd, TD *dx, i64 dx_rs, i64 dx_hs, int acc_dx, float *dw_partial, int rows, int heads, int G,  \
        int cast
#define NX_BWD_PASS \
    dy, dy_rs, dy_hs, x, x_rs, x_hs, w, w_full, offset, rstd, dx, dx_rs, dx_hs, acc_dx, dw_partial, rows, heads, G, cast

#define NX_BWD_V(SX, SY, SD, TX, TY, TD, V)                                                                         \
    extern "C" __global__ void __launch_bounds__(32 * NX_WARPS)                                                       \
        nx_bwd_warp_v##V##_##SX##_##SY##_##SD(NX_BWD_ARGS(TX, TY, TD)) {                                              \
        nx_bwd<TX, TY, TD, 32, V>(NX_BWD_PASS);                                                                       \
    }                                                                                                                 \
    extern "C" __global__ void __launch_bounds__(512) nx_bwd_block_v##V##_##SX##_##SY##_##SD(NX_BWD_ARGS(TX, TY, TD)) { \
        nx_bwd<TX, TY, TD, 0, V>(NX_BWD_PASS);                                                                        \
    }
#define NX_BWD(SX, SY, SD, TX, TY, TD)                                                                                  \
    NX_BWD_V(SX, SY, SD, TX, TY, TD, 1)                                                                                 \
    NX_BWD_V(SX, SY, SD, TX, TY, TD, 2)                                                                                 \
    NX_BWD_V(SX, SY, SD, TX, TY, TD, 4)                                                                                 \
    extern "C" __global__ void __launch_bounds__(1024) nx_bwd_big_##SX##_##SY##_##SD(NX_BWD_ARGS(TX, TY, TD)) {        \
        nx_bwd_big<TX, TY, TD>(NX_BWD_PASS);                                                                            \
    }

NX_BWD(f32, f32, f32, float, float, float)
NX_BWD(f32, f32, bf16, float, float, bf16_t)
NX_BWD(f32, bf16, f32, float, bf16_t, float)
NX_BWD(f32, bf16, bf16, float, bf16_t, bf16_t)
NX_BWD(bf16, f32, f32, bf16_t, float, float)
NX_BWD(bf16, f32, bf16, bf16_t, float, bf16_t)
NX_BWD(bf16, bf16, f32, bf16_t, bf16_t, float)
NX_BWD(bf16, bf16, bf16, bf16_t, bf16_t, bf16_t)
