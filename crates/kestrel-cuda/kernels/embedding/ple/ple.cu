// Gemma 4 per-layer embeddings (PLE). Shapes: T tokens, L layers, P per-layer width
// (P = 128 * NC), W = L * P. The rounding points follow HF under BF16 autocast (see mod.rs):
//
//   combine forward (warp per (t, l) row of P):
//     x    = bf16(proj * k)                                  k = D^-0.5
//     r    = rsqrt(sum(x*x) / P + eps)                       (torch.pow(ms, -0.5) -> rsqrtf)
//     n    = bf16((x * r) * w)
//     ple  = (n + table[id] * tok_scale) * out_scale         tok_scale = sqrt(P), out_scale = 2^-0.5
//   combine backward, per row (warp per row, persistent; dw partials per block):
//     dn   = bf16(dple * out_scale);  g = dn * w;  dw += dn * (x * r)
//     dx   = g * r + (2/P) * (-0.5 * r^3 * sum(g * x)) * x;   dproj = bf16(bf16(dx) * k)
//   table scatter (sorted, deterministic; one thread per (distinct id, 4 columns)):
//     table_grad[id] += tok_scale * sum over the id's positions, in position order, of dple * out_scale
//   gate (per layer i, ple row slice i):
//     forward:  a = bf16(gelu_tanh(gate));  m = bf16(a * ple_i)
//     backward: da = bf16(dm * ple_i);  dgate = bf16(gelu_tanh'(gate) * da);  dple_i += dm * a
//
// FP32 operations are written with __f*_rn where the reference computes them as separate
// tensor ops, so no multiply-add contraction changes their rounding.
#include "common/kestrel.cuh"
#include "activation/geglu/gelu_tanh.cuh"
using namespace kst;

#define PLE_WARPS 8

template <int NC>
__device__ __forceinline__ void ple_fwd(const int* __restrict__ ids, const float* __restrict__ table,
                                        const bf16_t* __restrict__ proj, const float* __restrict__ w,
                                        float* __restrict__ ple, float* __restrict__ rstd, int T, int L, int V, float k,
                                        float inv_p, float eps, float tok_scale, float out_scale) {
    constexpr int P = NC * 128;
    const i64 row = (i64)blockIdx.x * PLE_WARPS + (threadIdx.x >> 5);
    if (row >= (i64)T * L) return;
    const int lane = threadIdx.x & 31;
    const i64 t = row / L;
    const int l = (int)(row - t * L);
    const i64 W = (i64)L * P;
    const i64 base = t * W + (i64)l * P + lane * 4;
    const int id = ids[t];
    const bool valid = id >= 0 && id < V;
    const float* trow = table + (i64)(valid ? id : 0) * W + (i64)l * P + lane * 4;
    float x[NC][4], tb[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        vld4(proj + base + c * 128, x[c]);
        if (valid) {
            vld4(trow + c * 128, tb[c]);
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) tb[c][e] = 0.0f;
        }
    }
    float ss = 0.0f;
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            x[c][e] = round_bf16(__fmul_rn(x[c][e], k));
            ss = __fadd_rn(ss, __fmul_rn(x[c][e], x[c][e]));
        }
    ss = warp_sum(ss);
    const float r = rsqrtf(__fadd_rn(__fmul_rn(ss, inv_p), eps));
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float wv[4], o[4];
        vld4(w + c * 128 + lane * 4, wv);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float n = round_bf16(__fmul_rn(__fmul_rn(x[c][e], r), wv[e]));
            o[e] = __fmul_rn(__fadd_rn(n, __fmul_rn(tb[c][e], tok_scale)), out_scale);
        }
        vst4(ple + base + c * 128, o);
    }
    if (lane == 0) rstd[row] = r;
}

template <int NC>
__device__ __forceinline__ void ple_bwd_rows(const bf16_t* __restrict__ proj, const float* __restrict__ w,
                                             const float* __restrict__ rstd, const float* __restrict__ dple,
                                             bf16_t* __restrict__ dproj, float* __restrict__ partial, int T, int L,
                                             float k, float inv_p, float out_scale) {
    constexpr int P = NC * 128;
    __shared__ float red[PLE_WARPS][P];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const i64 rows = (i64)T * L;
    float wv[NC][4], dw[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        vld4(w + c * 128 + lane * 4, wv[c]);
#pragma unroll
        for (int e = 0; e < 4; ++e) dw[c][e] = 0.0f;
    }
    for (i64 row = (i64)blockIdx.x * PLE_WARPS + warp; row < rows; row += (i64)gridDim.x * PLE_WARPS) {
        const i64 t = row / L;
        const int l = (int)(row - t * L);
        const i64 base = t * (i64)L * P + (i64)l * P + lane * 4;
        float x[NC][4], g[NC][4];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            vld4(proj + base + c * 128, x[c]);
            vld4(dple + base + c * 128, g[c]);
        }
        const float r = rstd[row];
        float dot = 0.0f;
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                x[c][e] = round_bf16(__fmul_rn(x[c][e], k));
                const float dn = round_bf16(__fmul_rn(g[c][e], out_scale));
                dw[c][e] = __fadd_rn(dw[c][e], __fmul_rn(dn, __fmul_rn(x[c][e], r)));
                g[c][e] = __fmul_rn(dn, wv[c][e]);
                dot = __fadd_rn(dot, __fmul_rn(g[c][e], x[c][e]));
            }
        dot = warp_sum(dot);
        // grad_ms = dot * (-0.5 * ms^-1.5); grad_x2 = grad_ms / P * 2 * x.
        const float gms = __fmul_rn(dot, __fmul_rn(-0.5f, __fmul_rn(__fmul_rn(r, r), r)));
        const float coef = __fmul_rn(__fmul_rn(gms, inv_p), 2.0f);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float o[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float dx = __fadd_rn(__fmul_rn(g[c][e], r), __fmul_rn(coef, x[c][e]));
                o[e] = __fmul_rn(round_bf16(dx), k);
            }
            vst4(dproj + base + c * 128, o);
        }
    }
    // dw partial of this block: warps summed in index order.
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) red[warp][c * 128 + lane * 4 + e] = dw[c][e];
    __syncthreads();
    for (int j = threadIdx.x; j < P; j += blockDim.x) {
        float s = red[0][j];
#pragma unroll
        for (int q = 1; q < PLE_WARPS; ++q) s = __fadd_rn(s, red[q][j]);
        partial[(i64)blockIdx.x * P + j] = s;
    }
}

#define PLE_NC(NC)                                                                                                     \
    extern "C" __global__ void __launch_bounds__(32 * PLE_WARPS)                                                       \
        ple_combine_fwd_nc##NC(const int* ids, const float* table, const bf16_t* proj, const float* w, float* ple,      \
                               float* rstd, int T, int L, int V, float k, float inv_p, float eps, float tok_scale,      \
                               float out_scale) {                                                                      \
        ple_fwd<NC>(ids, table, proj, w, ple, rstd, T, L, V, k, inv_p, eps, tok_scale, out_scale);                     \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(32 * PLE_WARPS)                                                       \
        ple_combine_bwd_nc##NC(const bf16_t* proj, const float* w, const float* rstd, const float* dple,               \
                               bf16_t* dproj, float* partial, int T, int L, float k, float inv_p, float out_scale) {   \
        ple_bwd_rows<NC>(proj, w, rstd, dple, dproj, partial, T, L, k, inv_p, out_scale);                              \
    }

PLE_NC(1)
PLE_NC(2)
PLE_NC(4)

// dw[j] += sum over blocks b (in order of b) of partial[b][j]. Block (32, PLE_CS_ROWS):
// row y sums b = y, y + PLE_CS_ROWS, ...; rows then combined in order of y.
#define PLE_CS_ROWS 16
extern "C" __global__ void __launch_bounds__(32 * PLE_CS_ROWS) ple_colsum(const float* __restrict__ partial,
                                                                         float* __restrict__ dw, int nblocks, int P) {
    __shared__ float red[PLE_CS_ROWS][32];
    const int j = blockIdx.x * 32 + threadIdx.x;
    float s = 0.0f;
    if (j < P)
        for (int b = threadIdx.y; b < nblocks; b += PLE_CS_ROWS) s = __fadd_rn(s, partial[(i64)b * P + j]);
    red[threadIdx.y][threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.y == 0 && j < P) {
        float acc = red[0][threadIdx.x];
#pragma unroll
        for (int y = 1; y < PLE_CS_ROWS; ++y) acc = __fadd_rn(acc, red[y][threadIdx.x]);
        dw[j] = __fadd_rn(dw[j], acc);
    }
}

// table_grad[uniq[u]] += tok_scale * sum_{j in offsets[u]..offsets[u+1]} dple[order[j]] * out_scale.
// Thread = (u, 4 columns); consecutive threads cover consecutive columns of one id (coalesced).
// Rows of `skip` (padding_idx; -1 = none) are left untouched.
extern "C" __global__ void __launch_bounds__(256) ple_scatter(const int* __restrict__ uniq,
                                                              const int* __restrict__ offsets,
                                                              const int* __restrict__ order,
                                                              const float* __restrict__ dple,
                                                              float* __restrict__ table_grad, int n_uniq, int W,
                                                              float tok_scale, float out_scale, int skip) {
    const int w4 = W >> 2;
    const i64 idx = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    const i64 u = idx / w4;
    if (u >= n_uniq) return;
    const int col = (int)(idx - u * w4) << 2;
    const int id = uniq[u];
    if (id == skip) return;
    const int lo = offsets[u], hi = offsets[u + 1];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int j = lo;
    for (; j + 2 <= hi; j += 2) {
        float a[4], b[4];
        vld4(dple + (i64)order[j] * W + col, a);
        vld4(dple + (i64)order[j + 1] * W + col, b);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            acc[e] = __fadd_rn(acc[e], __fmul_rn(a[e], out_scale));
            acc[e] = __fadd_rn(acc[e], __fmul_rn(b[e], out_scale));
        }
    }
    if (j < hi) {
        float a[4];
        vld4(dple + (i64)order[j] * W + col, a);
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] = __fadd_rn(acc[e], __fmul_rn(a[e], out_scale));
    }
    float* row = table_grad + (i64)id * W + col;
    float cur[4];
    vld4(row, cur);
#pragma unroll
    for (int e = 0; e < 4; ++e) cur[e] = __fadd_rn(cur[e], __fmul_rn(acc[e], tok_scale));
    vst4(row, cur);
}

// Gate of layer `layer`: gate, m, dm, dgate [T, P] BF16; ple, dple rows of width W = L*P,
// layer slice at column layer*P. One thread per 4 elements.
extern "C" __global__ void __launch_bounds__(256) ple_gate_fwd(const bf16_t* __restrict__ gate,
                                                               const float* __restrict__ ple, bf16_t* __restrict__ m,
                                                               int T, int P, int W, int layer) {
    const int p4 = P >> 2;
    const i64 total = (i64)T * p4;
    for (i64 v = (i64)blockIdx.x * blockDim.x + threadIdx.x; v < total; v += (i64)gridDim.x * blockDim.x) {
        const i64 t = v / p4;
        const int j = (int)(v - t * p4) << 2;
        float g[4], pl[4], o[4];
        vld4(gate + t * P + j, g);
        vld4(ple + t * W + (i64)layer * P + j, pl);
#pragma unroll
        for (int e = 0; e < 4; ++e) o[e] = __fmul_rn(round_bf16(gelu_tanh_fwd(g[e])), pl[e]);
        vst4(m + t * P + j, o);
    }
}

extern "C" __global__ void __launch_bounds__(256) ple_gate_bwd(const bf16_t* __restrict__ gate,
                                                               const float* __restrict__ ple,
                                                               const bf16_t* __restrict__ dm,
                                                               bf16_t* __restrict__ dgate, float* __restrict__ dple,
                                                               int T, int P, int W, int layer) {
    const int p4 = P >> 2;
    const i64 total = (i64)T * p4;
    for (i64 v = (i64)blockIdx.x * blockDim.x + threadIdx.x; v < total; v += (i64)gridDim.x * blockDim.x) {
        const i64 t = v / p4;
        const int j = (int)(v - t * p4) << 2;
        const i64 pi = t * W + (i64)layer * P + j;
        float g[4], pl[4], d[4], acc[4], og[4];
        vld4(gate + t * P + j, g);
        vld4(ple + pi, pl);
        vld4(dm + t * P + j, d);
        vld4(dple + pi, acc);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float a = round_bf16(gelu_tanh_fwd(g[e]));
            const float da = round_bf16(__fmul_rn(d[e], pl[e]));
            og[e] = gelu_tanh_bwd(g[e], da);
            acc[e] = __fadd_rn(acc[e], __fmul_rn(d[e], a));
        }
        vst4(dgate + t * P + j, og);
        vst4(dple + pi, acc);
    }
}
