// Multi-stream residual state (hyper-connections), the data operations Qwen4's gated
// residual and DeepSeek's mHC share. State x [T, R, D] (F32 or BF16), R <= 4 streams,
// D a multiple of 4 (rows are read as 4-element vectors). Coefficients are F32 unless noted.
//
//   expand:     x[t,r,:]  = e[t,:]
//   read:       h[t,:]    = scale * sum_r A[t,r,(:)] * x[t,r,:]
//               A: none (1), per stream [T,R] F32, or elementwise [T,R,D] (F32 | BF16)
//   read bwd:   dx[t,r,:] (+)= scale * A * dh;  dA[t,r] = scale * <dh, x[t,r]>  (or
//               elementwise dA = scale * dh * x, in A's dtype)
//   write:      out[t,r,:] = (M ? sum_s M[t,s,r] * x[t,s,:] : x[t,r,:]) + b[t,r] * y[t,:]
//               (M in DeepSeek's `comb` layout [T, R_in, R_out]; out may alias x)
//               optional ss[t,r] = sum_d out^2 (for the next sublayer's RMS norm) and a
//               BF16 copy of out (for the next coefficient GEMM)
//   write bwd:  g = d out (+ 2*dss*out when ss was used);
//               dx[t,s] (+)= M ? sum_r M[s,r] g[r] : g[s];  dM[t,s,r] = <g[r], x[s]>;
//               db[t,r] = <g[r], y>;  dy[t] (+)= sum_r b[r] g[r]   (dx may alias g)
//
// Per-token reductions use one block per token and a fixed reduction order, so every
// kernel here is deterministic.
#include "common/kestrel.cuh"
using namespace kst;

#define SR_MAXR 4

__device__ __forceinline__ void ld4(const float* p, float v[4]) {
    const float4 q = *reinterpret_cast<const float4*>(p);
    v[0] = q.x; v[1] = q.y; v[2] = q.z; v[3] = q.w;
}
__device__ __forceinline__ void ld4(const bf16_t* p, float v[4]) {
    const uint2 q = *reinterpret_cast<const uint2*>(p);
    v[0] = __uint_as_float(q.x << 16);
    v[1] = __uint_as_float(q.x & 0xffff0000u);
    v[2] = __uint_as_float(q.y << 16);
    v[3] = __uint_as_float(q.y & 0xffff0000u);
}
__device__ __forceinline__ void st4(float* p, const float v[4]) {
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void st4(bf16_t* p, const float v[4]) {
    uint2 q;
    q.x = (unsigned)from_f32<bf16_t>(v[0]) | ((unsigned)from_f32<bf16_t>(v[1]) << 16);
    q.y = (unsigned)from_f32<bf16_t>(v[2]) | ((unsigned)from_f32<bf16_t>(v[3]) << 16);
    *reinterpret_cast<uint2*>(p) = q;
}
// Value as stored in T (rounded for BF16).
__device__ __forceinline__ float stored(float v, float) { return v; }
__device__ __forceinline__ float stored(float v, bf16_t) { return round_bf16(v); }

// Sums N values over the block (fixed order); every thread gets the results.
// `red` holds >= 33*N floats; blockDim.x is a multiple of 32.
template <int N>
__device__ __forceinline__ void block_sum_n(float (&v)[N], float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = warp_sum(v[i]);
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < N; ++i) red[warp * N + i] = v[i];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float s = 0.0f;
        for (int w = 0; w < warps; ++w) s += red[w * N + i];
        red[32 * N + i] = s;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = red[32 * N + i];
}

// ---------------------------------------------------------------- expand
template <typename ET, typename XS>
__device__ __forceinline__ void expand_impl(const ET* __restrict__ e, XS* __restrict__ x, i64 T, int R, int D) {
    const int D4 = D >> 2;
    for (i64 q = (i64)blockIdx.x * blockDim.x + threadIdx.x; q < T * D4; q += (i64)gridDim.x * blockDim.x) {
        const i64 t = q / D4;
        const int d = (int)(q - t * D4) * 4;
        float v[4];
        ld4(e + t * D + d, v);
        for (int r = 0; r < R; ++r) st4(x + (t * R + r) * D + d, v);
    }
}

// ---------------------------------------------------------------- read
// kind: 0 = no coefficient, 1 = per stream ap[T,R], 2 = elementwise ae[T,R,D].
template <typename XS, typename AE, typename OT>
__device__ __forceinline__ void read_fwd_impl(const XS* __restrict__ x, const float* __restrict__ ap,
                                              const AE* __restrict__ ae, OT* __restrict__ h, i64 T, int R,
                                              int D, int kind, float scale) {
    const int D4 = D >> 2;
    for (i64 q = (i64)blockIdx.x * blockDim.x + threadIdx.x; q < T * D4; q += (i64)gridDim.x * blockDim.x) {
        const i64 t = q / D4;
        const int d = (int)(q - t * D4) * 4;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int r = 0; r < SR_MAXR; ++r) {
            if (r < R) {
                const i64 off = (t * R + r) * D + d;
                float xv[4], c[4];
                ld4(x + off, xv);
                if (kind == 2) {
                    ld4(ae + off, c);
                } else {
                    const float s = kind == 1 ? ap[t * R + r] : 1.0f;
                    c[0] = c[1] = c[2] = c[3] = s;
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[k] = fmaf(c[k], xv[k], acc[k]);
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[k] *= scale;
        st4(h + t * D + d, acc);
    }
}

// One block per token. dx (optional) overwritten or accumulated; dap (kind 1) or dae
// (kind 2) optional.
template <typename XS, typename AE>
__device__ __forceinline__ void read_bwd_impl(const float* __restrict__ dh, const XS* __restrict__ x,
                                              const float* __restrict__ ap, const AE* __restrict__ ae,
                                              float* __restrict__ dx, int acc_dx, float* __restrict__ dap,
                                              AE* __restrict__ dae, int R, int D, int kind, float scale) {
    __shared__ float red[33 * SR_MAXR];
    const i64 t = blockIdx.x;
    float part[SR_MAXR] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int d = threadIdx.x * 4; d < D; d += blockDim.x * 4) {
        float g[4];
        ld4(dh + t * D + d, g);
#pragma unroll
        for (int r = 0; r < SR_MAXR; ++r) {
            if (r < R) {
                const i64 off = (t * R + r) * D + d;
                if (dx) {
                    float c[4], o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (kind == 2) {
                        ld4(ae + off, c);
                    } else {
                        const float s = kind == 1 ? ap[t * R + r] : 1.0f;
                        c[0] = c[1] = c[2] = c[3] = s;
                    }
                    if (acc_dx) ld4(dx + off, o);
#pragma unroll
                    for (int k = 0; k < 4; ++k) o[k] = fmaf(scale * c[k], g[k], o[k]);
                    st4(dx + off, o);
                }
                if (kind == 1 && dap) {
                    float xv[4];
                    ld4(x + off, xv);
#pragma unroll
                    for (int k = 0; k < 4; ++k) part[r] = fmaf(g[k], xv[k], part[r]);
                }
                if (kind == 2 && dae) {
                    float xv[4], v[4];
                    ld4(x + off, xv);
#pragma unroll
                    for (int k = 0; k < 4; ++k) v[k] = scale * g[k] * xv[k];
                    st4(dae + off, v);
                }
            }
        }
    }
    if (kind == 1 && dap) {
        block_sum_n<SR_MAXR>(part, red);
        if (threadIdx.x == 0)
            for (int r = 0; r < R; ++r) dap[t * R + r] = scale * part[r];
    }
}

// ---------------------------------------------------------------- write
// One block per token. M (optional, [T,R,R] as M[t, s_in, r_out]), b (optional [T,R]),
// y (optional [T,D]); out may alias x; ss [T,R] and copy [T,R,D] BF16 optional.
template <typename XS, typename YT>
__device__ __forceinline__ void write_fwd_impl(const XS* x, const float* __restrict__ M,
                                               const float* __restrict__ b, const YT* __restrict__ y, XS* out,
                                               float* __restrict__ ss, bf16_t* __restrict__ copy, int R, int D) {
    __shared__ float sM[SR_MAXR * SR_MAXR], sb[SR_MAXR];
    __shared__ float red[33 * SR_MAXR];
    const i64 t = blockIdx.x;
    if (threadIdx.x < R * R) sM[threadIdx.x] = M ? M[t * R * R + threadIdx.x] : 0.0f;
    if (threadIdx.x < R) sb[threadIdx.x] = (b && y) ? b[t * R + threadIdx.x] : 0.0f;
    __syncthreads();
    float part[SR_MAXR] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int d = threadIdx.x * 4; d < D; d += blockDim.x * 4) {
        float xs[SR_MAXR][4], yv[4] = {0.0f, 0.0f, 0.0f, 0.0f}, o[SR_MAXR][4];
#pragma unroll
        for (int s = 0; s < SR_MAXR; ++s)
            if (s < R) ld4(x + (t * R + s) * D + d, xs[s]);
        if (y) ld4(y + t * D + d, yv);
#pragma unroll
        for (int r = 0; r < SR_MAXR; ++r) {
            if (r < R) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float v;
                    if (M) {
                        v = 0.0f;
#pragma unroll
                        for (int s = 0; s < SR_MAXR; ++s)
                            if (s < R) v = fmaf(sM[s * R + r], xs[s][k], v);
                    } else {
                        v = xs[r][k];
                    }
                    o[r][k] = fmaf(sb[r], yv[k], v);
                }
            }
        }
        // All inputs of this column are in registers: safe to overwrite x in place.
#pragma unroll
        for (int r = 0; r < SR_MAXR; ++r) {
            if (r < R) {
                const i64 off = (t * R + r) * D + d;
                st4(out + off, o[r]);
                if (ss || copy) {
                    float q[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        q[k] = stored(o[r][k], XS());
                        part[r] = fmaf(q[k], q[k], part[r]);
                    }
                    if (copy) st4(copy + off, q);
                }
            }
        }
    }
    if (ss) {
        block_sum_n<SR_MAXR>(part, red);
        if (threadIdx.x == 0)
            for (int r = 0; r < R; ++r) ss[t * R + r] = part[r];
    }
}

// One block per token. g [T,R,D] F32 is d(out); dx may alias g.
template <typename XS, typename YT>
__device__ __forceinline__ void write_bwd_impl(const float* g, const XS* __restrict__ x,
                                               const float* __restrict__ M, const float* __restrict__ b,
                                               const YT* __restrict__ y, const float* __restrict__ dss, float* dx,
                                               int acc_dx, float* __restrict__ dM, float* __restrict__ db,
                                               float* __restrict__ dy, int acc_dy, int R, int D) {
    constexpr int NP = SR_MAXR * SR_MAXR + SR_MAXR;
    __shared__ float sM[SR_MAXR * SR_MAXR], sb[SR_MAXR], sd[SR_MAXR];
    __shared__ float red[33 * NP];
    const i64 t = blockIdx.x;
    if (threadIdx.x < R * R) sM[threadIdx.x] = M ? M[t * R * R + threadIdx.x] : 0.0f;
    if (threadIdx.x < R) {
        sb[threadIdx.x] = (b && y) ? b[t * R + threadIdx.x] : 0.0f;
        sd[threadIdx.x] = dss ? dss[t * R + threadIdx.x] : 0.0f;
    }
    __syncthreads();
    const bool need_x = dM || dss;
    const bool need_y = y && (db || dss);
    float part[NP];
#pragma unroll
    for (int i = 0; i < NP; ++i) part[i] = 0.0f;
    for (int d = threadIdx.x * 4; d < D; d += blockDim.x * 4) {
        float gv[SR_MAXR][4], xs[SR_MAXR][4], yv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int r = 0; r < SR_MAXR; ++r) {
            if (r < R) {
                ld4(g + (t * R + r) * D + d, gv[r]);
                if (need_x) ld4(x + (t * R + r) * D + d, xs[r]);
            }
        }
        if (need_y) ld4(y + t * D + d, yv);
        if (dss) {
            // d ss / d out = 2 * out (the stored value the forward squared).
#pragma unroll
            for (int r = 0; r < SR_MAXR; ++r) {
                if (r < R) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float v;
                        if (M) {
                            v = 0.0f;
#pragma unroll
                            for (int s = 0; s < SR_MAXR; ++s)
                                if (s < R) v = fmaf(sM[s * R + r], xs[s][k], v);
                        } else {
                            v = xs[r][k];
                        }
                        v = stored(fmaf(sb[r], yv[k], v), XS());
                        gv[r][k] = fmaf(2.0f * sd[r], v, gv[r][k]);
                    }
                }
            }
        }
        if (dM) {
#pragma unroll
            for (int s = 0; s < SR_MAXR; ++s)
#pragma unroll
                for (int r = 0; r < SR_MAXR; ++r)
                    if (s < R && r < R)
#pragma unroll
                        for (int k = 0; k < 4; ++k)
                            part[s * SR_MAXR + r] = fmaf(gv[r][k], xs[s][k], part[s * SR_MAXR + r]);
        }
        if (db && y) {
#pragma unroll
            for (int r = 0; r < SR_MAXR; ++r)
                if (r < R)
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        part[SR_MAXR * SR_MAXR + r] = fmaf(gv[r][k], yv[k], part[SR_MAXR * SR_MAXR + r]);
        }
        if (dy) {
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (acc_dy) ld4(dy + t * D + d, v);
#pragma unroll
            for (int r = 0; r < SR_MAXR; ++r)
                if (r < R)
#pragma unroll
                    for (int k = 0; k < 4; ++k) v[k] = fmaf(sb[r], gv[r][k], v[k]);
            st4(dy + t * D + d, v);
        }
        if (dx) {
            // gv holds every stream's gradient of this column: dx may overwrite g.
#pragma unroll
            for (int s = 0; s < SR_MAXR; ++s) {
                if (s < R) {
                    const i64 off = (t * R + s) * D + d;
                    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (acc_dx) ld4(dx + off, v);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float a;
                        if (M) {
                            a = 0.0f;
#pragma unroll
                            for (int r = 0; r < SR_MAXR; ++r)
                                if (r < R) a = fmaf(sM[s * R + r], gv[r][k], a);
                        } else {
                            a = gv[s][k];
                        }
                        v[k] += a;
                    }
                    st4(dx + off, v);
                }
            }
        }
    }
    if (dM || (db && y)) {
        block_sum_n<NP>(part, red);
        if (threadIdx.x == 0) {
            if (dM)
                for (int s = 0; s < R; ++s)
                    for (int r = 0; r < R; ++r) dM[t * R * R + s * R + r] = part[s * SR_MAXR + r];
            if (db && y)
                for (int r = 0; r < R; ++r) db[t * R + r] = part[SR_MAXR * SR_MAXR + r];
        }
    } else if (db) {
        if (threadIdx.x < R) db[t * R + threadIdx.x] = 0.0f;
    }
}

// ---------------------------------------------------------------- instantiations
#define SR_EXPAND(EN, ET, XN, XT)                                                                     \
    extern "C" __global__ void stream_expand_##EN##_##XN(const ET* e, XT* x, i64 T, int R, int D) { \
        expand_impl<ET, XT>(e, x, T, R, D);                                                           \
    }
SR_EXPAND(f32, float, f32, float)
SR_EXPAND(f32, float, bf16, bf16_t)
SR_EXPAND(bf16, bf16_t, f32, float)
SR_EXPAND(bf16, bf16_t, bf16, bf16_t)

#define SR_READ_FWD(XN, XT, AN, AT, ON, OT)                                                                  \
    extern "C" __global__ void stream_read_fwd_##XN##_##AN##_##ON(const XT* x, const float* ap, const AT* ae, \
                                                                   OT* h, i64 T, int R, int D, int kind,     \
                                                                   float scale) {                            \
        read_fwd_impl<XT, AT, OT>(x, ap, ae, h, T, R, D, kind, scale);                                       \
    }
SR_READ_FWD(f32, float, f32, float, f32, float)
SR_READ_FWD(f32, float, f32, float, bf16, bf16_t)
SR_READ_FWD(f32, float, bf16, bf16_t, f32, float)
SR_READ_FWD(f32, float, bf16, bf16_t, bf16, bf16_t)
SR_READ_FWD(bf16, bf16_t, f32, float, f32, float)
SR_READ_FWD(bf16, bf16_t, f32, float, bf16, bf16_t)
SR_READ_FWD(bf16, bf16_t, bf16, bf16_t, f32, float)
SR_READ_FWD(bf16, bf16_t, bf16, bf16_t, bf16, bf16_t)

#define SR_READ_BWD(XN, XT, AN, AT)                                                                     \
    extern "C" __global__ void stream_read_bwd_##XN##_##AN(const float* dh, const XT* x, const float* ap, \
                                                            const AT* ae, float* dx, int acc_dx, float* dap, \
                                                            AT* dae, int R, int D, int kind, float scale) { \
        read_bwd_impl<XT, AT>(dh, x, ap, ae, dx, acc_dx, dap, dae, R, D, kind, scale);                     \
    }
SR_READ_BWD(f32, float, f32, float)
SR_READ_BWD(f32, float, bf16, bf16_t)
SR_READ_BWD(bf16, bf16_t, f32, float)
SR_READ_BWD(bf16, bf16_t, bf16, bf16_t)

#define SR_WRITE(XN, XT, YN, YT)                                                                             \
    extern "C" __global__ void stream_write_fwd_##XN##_##YN(const XT* x, const float* M, const float* b,      \
                                                             const YT* y, XT* out, float* ss, bf16_t* copy,    \
                                                             int R, int D) {                                   \
        write_fwd_impl<XT, YT>(x, M, b, y, out, ss, copy, R, D);                                               \
    }                                                                                                          \
    extern "C" __global__ void stream_write_bwd_##XN##_##YN(                                                  \
        const float* g, const XT* x, const float* M, const float* b, const YT* y, const float* dss, float* dx, \
        int acc_dx, float* dM, float* db, float* dy, int acc_dy, int R, int D) {                               \
        write_bwd_impl<XT, YT>(g, x, M, b, y, dss, dx, acc_dx, dM, db, dy, acc_dy, R, D);                      \
    }
SR_WRITE(f32, float, f32, float)
SR_WRITE(f32, float, bf16, bf16_t)
SR_WRITE(bf16, bf16_t, f32, float)
SR_WRITE(bf16, bf16_t, bf16, bf16_t)
