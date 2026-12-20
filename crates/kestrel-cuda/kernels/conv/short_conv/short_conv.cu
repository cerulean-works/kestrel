// Depthwise causal convolution over tokens (Qwen3.5/Qwen4 GDN conv1d, Nemotron Mamba-2 conv1d),
// with document resets (C154): inputs before the token's document start are zero padding.
//
//   z[t,c] = bias[c] + sum_{k<W} w[c,k] * x[t-(W-1)+k, c]      (x[u] = 0 when u is before t's doc)
//   y[t,c] = act(z[t,c])                                        (act: identity or SiLU)
//
//   backward: dz = dy * act'(z) (z recomputed from x), then
//     dx[t,c] (+)= sum_{m<W} w[c,W-1-m] * dz[t+m,c]   (only outputs t+m whose window read x[t])
//     dw[c,k]  += sum_t dz[t,c] * x[t-(W-1)+k, c]      (per-block partials, then a fixed-order sum)
//     db[c]    += sum_t dz[t,c]
//
// Tokens are rows of `s`; doc_start[t] (row-local index of the first token of t's document) may be
// null, meaning one document per row. x and dx are column slices of a [T, ld] matrix (Nemotron's conv
// input is a slice of in_proj's output). Math in FP32.
#include "common/kestrel.cuh"
using namespace kst;

#define CONV_MAXW 4
#define CONV_TT 32  // tokens per thread per tile

__device__ __forceinline__ float silu_f(float z) { return z / (1.0f + __expf(-z)); }
__device__ __forceinline__ float silu_grad(float z) {
    const float sg = 1.0f / (1.0f + __expf(-z));
    return sg * (1.0f + z * (1.0f - sg));
}

// How many previous tokens of its own document token t may read (its position in the document).
__device__ __forceinline__ int doc_pos(const int* __restrict__ doc_start, i64 t, int s) {
    const int p = (int)(t % s);
    return doc_start ? p - doc_start[t] : p;
}

template <typename TX, typename TY>
__device__ __forceinline__ void conv_fwd_impl(const TX* __restrict__ x, int ldx, const float* __restrict__ w,
                                              const float* __restrict__ bias, const int* __restrict__ doc_start,
                                              TY* __restrict__ y, int C, int W, i64 T, int s, int act) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float wc[CONV_MAXW];
#pragma unroll
    for (int k = 0; k < CONV_MAXW; ++k) wc[k] = k < W ? w[c * W + k] : 0.0f;
    const float b = bias ? bias[c] : 0.0f;
    const i64 t0 = (i64)blockIdx.y * CONV_TT;
    const i64 t1 = t0 + CONV_TT < T ? t0 + CONV_TT : T;
    for (i64 t = t0; t < t1; ++t) {
        const int pos = doc_pos(doc_start, t, s);
        float z = b;
#pragma unroll
        for (int m = 0; m < CONV_MAXW; ++m) {  // m tokens back uses w[W-1-m]
            if (m < W && m <= pos) z = fmaf(wc[W - 1 - m], to_f32(x[(t - m) * ldx + c]), z);
        }
        y[t * C + c] = from_f32<TY>(act ? silu_f(z) : z);
    }
}

#define CONV_FWD(NAME, TX, TY)                                                                                  \
    extern "C" __global__ void __launch_bounds__(128)                                                           \
        NAME(const TX* x, int ldx, const float* w, const float* bias, const int* doc_start, TY* y, int C, int W, \
             i64 T, int s, int act) {                                                                           \
        conv_fwd_impl<TX, TY>(x, ldx, w, bias, doc_start, y, C, W, T, s, act);                                  \
    }
CONV_FWD(short_conv_fwd_bf16_bf16, bf16_t, bf16_t)
CONV_FWD(short_conv_fwd_bf16_f32, bf16_t, float)
CONV_FWD(short_conv_fwd_f32_f32, float, float)
CONV_FWD(short_conv_fwd_f32_bf16, float, bf16_t)

// One thread per channel; the grid's y dimension strides over token tiles, so dw/db partials have
// gridDim.y rows. A tile [t0, t0+TT) walks tokens u = t0 .. t0+TT+W-2 once, recomputing dz[u] and
// keeping the last CONV_MAXW of them (with each one's in-document position) in a sliding window:
// dx[u-(MAXW-1)] is complete once dz[u] is known. Weights are right-aligned in a MAXW window
// (wc[MAXW-1-m] multiplies the token m back; zero for m >= W).
template <typename TX, typename TD, typename TDX>
__device__ __forceinline__ void conv_bwd_impl(const TD* __restrict__ dy, const TX* __restrict__ x, int ldx,
                                              const float* __restrict__ w, const float* __restrict__ bias,
                                              const int* __restrict__ doc_start, TDX* __restrict__ dx, int lddx,
                                              int accumulate, float* __restrict__ part, int C, int W, i64 T,
                                              int s, int act) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float wc[CONV_MAXW];
#pragma unroll
    for (int m = 0; m < CONV_MAXW; ++m) wc[CONV_MAXW - 1 - m] = m < W ? w[c * W + W - 1 - m] : 0.0f;
    const float b = bias ? bias[c] : 0.0f;
    float dw_acc[CONV_MAXW];
#pragma unroll
    for (int k = 0; k < CONV_MAXW; ++k) dw_acc[k] = 0.0f;
    float db_acc = 0.0f;
    const i64 tiles = (T + CONV_TT - 1) / CONV_TT;
    for (i64 tile = blockIdx.y; tile < tiles; tile += gridDim.y) {
        const i64 t0 = tile * CONV_TT;
        // Window slot j holds token u-(MAXW-1)+j; tokens before t0 never reach dx of this tile.
        float dzw[CONV_MAXW];
        int posw[CONV_MAXW];
#pragma unroll
        for (int j = 0; j < CONV_MAXW; ++j) {
            dzw[j] = 0.0f;
            posw[j] = -1;
        }
#pragma unroll 1
        for (i64 u = t0; u < t0 + CONV_TT + CONV_MAXW - 1; ++u) {
#pragma unroll
            for (int j = 0; j + 1 < CONV_MAXW; ++j) {
                dzw[j] = dzw[j + 1];
                posw[j] = posw[j + 1];
            }
            float g = 0.0f;
            int p = -1;
            if (u < T) {
                p = doc_pos(doc_start, u, s);
                float xv[CONV_MAXW];
                float z = b;
#pragma unroll
                for (int m = 0; m < CONV_MAXW; ++m) {
                    xv[m] = (m < W && m <= p) ? to_f32(x[(u - m) * ldx + c]) : 0.0f;
                    z = fmaf(wc[CONV_MAXW - 1 - m], xv[m], z);
                }
                g = to_f32(dy[u * C + c]);
                if (act) g *= silu_grad(z);
                if (u < t0 + CONV_TT) {
                    db_acc += g;
#pragma unroll
                    for (int m = 0; m < CONV_MAXW; ++m) dw_acc[CONV_MAXW - 1 - m] = fmaf(g, xv[m], dw_acc[CONV_MAXW - 1 - m]);
                }
            }
            dzw[CONV_MAXW - 1] = g;
            posw[CONV_MAXW - 1] = p;
            // dx of token t = u-(MAXW-1): outputs t+m whose window reached back to t.
            const i64 t = u - (CONV_MAXW - 1);
            if (t >= t0 && t < T) {
                float acc = 0.0f;
#pragma unroll
                for (int m = 0; m < CONV_MAXW; ++m)
                    if (posw[m] >= m) acc = fmaf(wc[CONV_MAXW - 1 - m], dzw[m], acc);
                TDX* d = dx + t * lddx + c;
                *d = from_f32<TDX>(accumulate ? to_f32(*d) + acc : acc);
            }
        }
    }
    // Partial row: dw in HF order (k = W-1-m), then db.
    float* pr = part + ((i64)blockIdx.y * C + c) * (W + 1);
#pragma unroll
    for (int m = 0; m < CONV_MAXW; ++m)
        if (m < W) pr[W - 1 - m] = dw_acc[CONV_MAXW - 1 - m];
    pr[W] = db_acc;
}

#define CONV_BWD(NAME, TX, TD, TDX)                                                                              \
    extern "C" __global__ void __launch_bounds__(128)                                                            \
        NAME(const TD* dy, const TX* x, int ldx, const float* w, const float* bias, const int* doc_start, TDX* dx, \
             int lddx, int accumulate, float* part, int C, int W, i64 T, int s, int act) {                       \
        conv_bwd_impl<TX, TD, TDX>(dy, x, ldx, w, bias, doc_start, dx, lddx, accumulate, part, C, W, T, s, act); \
    }
CONV_BWD(short_conv_bwd_bf16_bf16_bf16, bf16_t, bf16_t, bf16_t)
CONV_BWD(short_conv_bwd_bf16_bf16_f32, bf16_t, bf16_t, float)
CONV_BWD(short_conv_bwd_bf16_f32_f32, bf16_t, float, float)
CONV_BWD(short_conv_bwd_bf16_f32_bf16, bf16_t, float, bf16_t)
CONV_BWD(short_conv_bwd_f32_f32_f32, float, float, float)
CONV_BWD(short_conv_bwd_f32_bf16_f32, float, bf16_t, float)

// dw[c,k] (+)= sum_r part[r,c,k], db[c] (+)= sum_r part[r,c,W], in a fixed order (deterministic).
extern "C" __global__ void __launch_bounds__(256) short_conv_wsum(const float* __restrict__ part, float* __restrict__ dw,
                                                                 float* __restrict__ db, int rows, int C, int W,
                                                                 int accumulate) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;  // over C*(W+1)
    if (i >= C * (W + 1)) return;
    float s = 0.0f;
    for (int r = 0; r < rows; ++r) s += part[(i64)r * C * (W + 1) + i];
    const int c = i / (W + 1), k = i % (W + 1);
    if (k < W) {
        dw[c * W + k] = accumulate ? dw[c * W + k] + s : s;
    } else if (db) {
        db[c] = accumulate ? db[c] + s : s;
    }
}

// ------------------------------------------------------------------------------------------------
// Vectorized path (4 channels per thread, sliding windows; needs C, ld, col multiples of 4). Each
// thread walks a tile of CONV_VT tokens once, after reading the CONV_MAXW-1 tokens before it, so x is
// read about once instead of W times.
#define CONV_VT 64

__device__ __forceinline__ void ld4(const bf16_t* p, float* o) {
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    o[0] = to_f32((bf16_t)(v.x & 0xffffu));
    o[1] = to_f32((bf16_t)(v.x >> 16));
    o[2] = to_f32((bf16_t)(v.y & 0xffffu));
    o[3] = to_f32((bf16_t)(v.y >> 16));
}
__device__ __forceinline__ void ld4(const float* p, float* o) {
    const float4 v = *reinterpret_cast<const float4*>(p);
    o[0] = v.x;
    o[1] = v.y;
    o[2] = v.z;
    o[3] = v.w;
}
__device__ __forceinline__ void st4(bf16_t* p, const float* o) {
    uint2 v;
    v.x = (unsigned)from_f32<bf16_t>(o[0]) | ((unsigned)from_f32<bf16_t>(o[1]) << 16);
    v.y = (unsigned)from_f32<bf16_t>(o[2]) | ((unsigned)from_f32<bf16_t>(o[3]) << 16);
    *reinterpret_cast<uint2*>(p) = v;
}
__device__ __forceinline__ void st4(float* p, const float* o) {
    *reinterpret_cast<float4*>(p) = make_float4(o[0], o[1], o[2], o[3]);
}

// Right-aligned weights of 4 channels: wr[q][CONV_MAXW-1-m] multiplies the token m back.
__device__ __forceinline__ void load_w4(const float* __restrict__ w, int c4, int W, float wr[4][CONV_MAXW]) {
#pragma unroll
    for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int m = 0; m < CONV_MAXW; ++m) wr[q][CONV_MAXW - 1 - m] = m < W ? w[(c4 + q) * W + W - 1 - m] : 0.0f;
}

template <typename TX, typename TY>
__device__ __forceinline__ void conv_fwd_v4_impl(const TX* __restrict__ x, int ldx, const float* __restrict__ w,
                                                 const float* __restrict__ bias, const int* __restrict__ doc_start,
                                                 TY* __restrict__ y, int C, int W, i64 T, int s, int act) {
    const int c4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c4 >= C) return;
    float wr[4][CONV_MAXW], b[4];
    load_w4(w, c4, W, wr);
#pragma unroll
    for (int q = 0; q < 4; ++q) b[q] = bias ? bias[c4 + q] : 0.0f;
    const i64 t0 = (i64)blockIdx.y * CONV_VT;
    // xw[j]: token u-(MAXW-1)+j; before t0 only the MAXW-1 previous tokens.
    float xw[CONV_MAXW][4];
#pragma unroll
    for (int j = 0; j + 1 < CONV_MAXW; ++j) {
        const i64 u = t0 - (CONV_MAXW - 1) + j;
        if (u >= 0) ld4(x + u * ldx + c4, xw[j + 1]);
        else
#pragma unroll
            for (int q = 0; q < 4; ++q) xw[j + 1][q] = 0.0f;
    }
    const i64 t1 = t0 + CONV_VT < T ? t0 + CONV_VT : T;
#pragma unroll 1
    for (i64 u = t0; u < t1; ++u) {
#pragma unroll
        for (int j = 0; j + 1 < CONV_MAXW; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) xw[j][q] = xw[j + 1][q];
        ld4(x + u * ldx + c4, xw[CONV_MAXW - 1]);
        const int p = doc_pos(doc_start, u, s);
        float out[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float z = b[q];
#pragma unroll
            for (int m = 0; m < CONV_MAXW; ++m)
                if (m <= p) z = fmaf(wr[q][CONV_MAXW - 1 - m], xw[CONV_MAXW - 1 - m][q], z);
            out[q] = act ? silu_f(z) : z;
        }
        st4(y + u * C + c4, out);
    }
}

#define CONV_FWD_V4(NAME, TX, TY)                                                                                \
    extern "C" __global__ void __launch_bounds__(128)                                                            \
        NAME(const TX* x, int ldx, const float* w, const float* bias, const int* doc_start, TY* y, int C, int W,  \
             i64 T, int s, int act) {                                                                            \
        conv_fwd_v4_impl<TX, TY>(x, ldx, w, bias, doc_start, y, C, W, T, s, act);                                \
    }
CONV_FWD_V4(short_conv_fwd_v4_bf16_bf16, bf16_t, bf16_t)
CONV_FWD_V4(short_conv_fwd_v4_bf16_f32, bf16_t, float)
CONV_FWD_V4(short_conv_fwd_v4_f32_f32, float, float)
CONV_FWD_V4(short_conv_fwd_v4_f32_bf16, float, bf16_t)

template <typename TX, typename TD, typename TDX>
__device__ __forceinline__ void conv_bwd_v4_impl(const TD* __restrict__ dy, const TX* __restrict__ x, int ldx,
                                                 const float* __restrict__ w, const float* __restrict__ bias,
                                                 const int* __restrict__ doc_start, TDX* __restrict__ dx, int lddx,
                                                 int accumulate, float* __restrict__ part, int C, int W, i64 T,
                                                 int s, int act) {
    const int c4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c4 >= C) return;
    float wr[4][CONV_MAXW], b[4], dw_acc[4][CONV_MAXW], db_acc[4];
    load_w4(w, c4, W, wr);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        b[q] = bias ? bias[c4 + q] : 0.0f;
        db_acc[q] = 0.0f;
#pragma unroll
        for (int m = 0; m < CONV_MAXW; ++m) dw_acc[q][m] = 0.0f;
    }
    const i64 tiles = (T + CONV_VT - 1) / CONV_VT;
    for (i64 tile = blockIdx.y; tile < tiles; tile += gridDim.y) {
        const i64 t0 = tile * CONV_VT;
        float xw[CONV_MAXW][4], dzw[CONV_MAXW][4];
        int posw[CONV_MAXW];
#pragma unroll
        for (int j = 0; j < CONV_MAXW; ++j) {
            posw[j] = -1;
#pragma unroll
            for (int q = 0; q < 4; ++q) dzw[j][q] = xw[j][q] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j + 1 < CONV_MAXW; ++j) {
            const i64 u = t0 - (CONV_MAXW - 1) + j;
            if (u >= 0) ld4(x + u * ldx + c4, xw[j + 1]);
        }
        const i64 uend = t0 + CONV_VT + CONV_MAXW - 1;
#pragma unroll 1
        for (i64 u = t0; u < uend; ++u) {
#pragma unroll
            for (int j = 0; j + 1 < CONV_MAXW; ++j) {
                posw[j] = posw[j + 1];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    xw[j][q] = xw[j + 1][q];
                    dzw[j][q] = dzw[j + 1][q];
                }
            }
            int p = -1;
            float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (u < T) {
                p = doc_pos(doc_start, u, s);
                ld4(x + u * ldx + c4, xw[CONV_MAXW - 1]);
                ld4(dy + u * C + c4, g);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float z = b[q];
#pragma unroll
                    for (int m = 0; m < CONV_MAXW; ++m)
                        if (m <= p) z = fmaf(wr[q][CONV_MAXW - 1 - m], xw[CONV_MAXW - 1 - m][q], z);
                    if (act) g[q] *= silu_grad(z);
                }
                if (u < t0 + CONV_VT) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        db_acc[q] += g[q];
#pragma unroll
                        for (int m = 0; m < CONV_MAXW; ++m)
                            if (m <= p) dw_acc[q][CONV_MAXW - 1 - m] = fmaf(g[q], xw[CONV_MAXW - 1 - m][q], dw_acc[q][CONV_MAXW - 1 - m]);
                    }
                }
            }
            posw[CONV_MAXW - 1] = p;
#pragma unroll
            for (int q = 0; q < 4; ++q) dzw[CONV_MAXW - 1][q] = g[q];
            const i64 t = u - (CONV_MAXW - 1);
            if (t >= t0 && t < T) {
                float out[4];
                if (accumulate) ld4(dx + t * lddx + c4, out);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float acc = 0.0f;
#pragma unroll
                    for (int m = 0; m < CONV_MAXW; ++m)
                        if (posw[m] >= m) acc = fmaf(wr[q][CONV_MAXW - 1 - m], dzw[m][q], acc);
                    out[q] = accumulate ? out[q] + acc : acc;
                }
                st4(dx + t * lddx + c4, out);
            }
        }
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        float* pr = part + ((i64)blockIdx.y * C + c4 + q) * (W + 1);
#pragma unroll
        for (int m = 0; m < CONV_MAXW; ++m)
            if (m < W) pr[W - 1 - m] = dw_acc[q][CONV_MAXW - 1 - m];
        pr[W] = db_acc[q];
    }
}

#define CONV_BWD_V4(NAME, TX, TD, TDX)                                                                               \
    extern "C" __global__ void __launch_bounds__(128)                                                                \
        NAME(const TD* dy, const TX* x, int ldx, const float* w, const float* bias, const int* doc_start, TDX* dx,     \
             int lddx, int accumulate, float* part, int C, int W, i64 T, int s, int act) {                           \
        conv_bwd_v4_impl<TX, TD, TDX>(dy, x, ldx, w, bias, doc_start, dx, lddx, accumulate, part, C, W, T, s, act); \
    }
CONV_BWD_V4(short_conv_bwd_v4_bf16_bf16_bf16, bf16_t, bf16_t, bf16_t)
CONV_BWD_V4(short_conv_bwd_v4_bf16_bf16_f32, bf16_t, bf16_t, float)
CONV_BWD_V4(short_conv_bwd_v4_bf16_f32_f32, bf16_t, float, float)
CONV_BWD_V4(short_conv_bwd_v4_bf16_f32_bf16, bf16_t, float, bf16_t)
CONV_BWD_V4(short_conv_bwd_v4_f32_f32_f32, float, float, float)
CONV_BWD_V4(short_conv_bwd_v4_f32_bf16_f32, float, bf16_t, float)
