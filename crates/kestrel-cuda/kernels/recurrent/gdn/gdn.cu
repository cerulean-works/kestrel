// Gated DeltaNet / gated linear attention (Qwen3.5, Qwen4), chunked (C = 64), FP32 math, with document
// resets (C154). Per value head h (key head h / (Hv/Hk)), the recurrence is
//
//   S_t = exp(g_t) S_{t-1} + k_t beta_t (v_t - exp(g_t) S_{t-1}^T k_t)^T     (delta rule)
//   S_t = exp(g_t) S_{t-1} + beta_t k_t v_t^T                                (linear attention)
//   o_t = S_t^T q_t,    q = scale * l2norm(q), k = l2norm(k)
//
// Chunk form (WY/UT transform, as in HF torch_chunk_gated_delta_rule and FLA). Chunks are fixed 64-token
// windows of a row; a document that starts inside a chunk opens a new *segment* there. Tokens only mix
// with their own segment, and only the first segment of a chunk may read the incoming state, and only
// when its document started before the chunk ("carry"). gc is the cumulative log decay from the
// segment start (inclusive), so every exponent below is <= 0:
//
//   E_ij = exp(gc_i - gc_j) for j <= i in the same segment, else 0
//   A_ij = beta_i (k_i.k_j) E_ij (j < i),   T = (I + A)^-1,   P_ij = (q_i.k_j) E_ij (j <= i)
//   U = T diag(beta) V,   W = T diag(beta c e^gc) K,   c_i = carry_i
//   Vn = U - W S,   O = diag(c e^gc) Q S + P Vn,   S' = a S + Kd^T Vn
//   a = c_last e^{gc_last},   Kd_j = [seg_j = seg_last] e^{gc_last - gc_j} k_j
//
// Linear attention is the same with A = 0 and W = 0. Workspaces are head-major F32: [B, Hv, Sp, 128]
// (Sp = row length rounded up to 64; padding tokens have q = k = v = 0, beta = 0, g = 0 and continue
// the row's last segment), per-chunk matrices [B*Hv*NC, 64, 64|128], states [B*Hv*NC, 128, 128].
#include "common/kestrel.cuh"
using namespace kst;

#define GDN_D 128   // key and value head dim
#define GDN_C 64    // chunk length
#define GDN_BV 32   // value columns per scan block
#define GDN_NVT (GDN_D / GDN_BV)
#define GDN_EPS 1e-6f

__device__ __forceinline__ bool gdn_carry(int code) { return (code >> 8) != 0; }

// ------------------------------------------------------------------------------------------------
// Preparation

// q^ = scale * l2norm(q), k^ = l2norm(k), written for every value head of the key head.
// grid (Sp, B), block 32*Hv: warp h is value head h.
template <typename TQ>
__device__ __forceinline__ void prep_qk_impl(const TQ* __restrict__ qkv, int ld, float* __restrict__ Qh,
                                             float* __restrict__ Kh, int S, int Sp, int Hk, int Hv, int l2norm,
                                             float scale) {
    const int i = blockIdx.x, b = blockIdx.y, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kh = h / (Hv / Hk);
    float q[4], k[4];
    float sq = 0.0f, sk = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        q[e] = k[e] = 0.0f;
        if (i < S) {
            const TQ* row = qkv + (i64)(b * S + i) * ld;
            q[e] = to_f32(row[kh * GDN_D + lane + 32 * e]);
            k[e] = to_f32(row[(Hk + kh) * GDN_D + lane + 32 * e]);
        }
        sq = fmaf(q[e], q[e], sq);
        sk = fmaf(k[e], k[e], sk);
    }
    float rq = 1.0f, rk = 1.0f;
    if (l2norm) {
        rq = rsqrtf(warp_sum(sq) + GDN_EPS);
        rk = rsqrtf(warp_sum(sk) + GDN_EPS);
    }
    const i64 o = ((i64)(b * Hv + h) * Sp + i) * GDN_D;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        Qh[o + lane + 32 * e] = q[e] * rq * scale;
        Kh[o + lane + 32 * e] = k[e] * rk;
    }
}
extern "C" __global__ void gdn_prep_qk_bf16(const bf16_t* qkv, int ld, float* Qh, float* Kh, int S, int Sp, int Hk,
                                            int Hv, int l2norm, float scale) {
    prep_qk_impl(qkv, ld, Qh, Kh, S, Sp, Hk, Hv, l2norm, scale);
}
extern "C" __global__ void gdn_prep_qk_f32(const float* qkv, int ld, float* Qh, float* Kh, int S, int Sp, int Hk,
                                           int Hv, int l2norm, float scale) {
    prep_qk_impl(qkv, ld, Qh, Kh, S, Sp, Hk, Hv, l2norm, scale);
}

// dst[b, h, i, :] = src[b*S + i, col0 + h*128 + :] (0 for padding). grid (Sp, B), block 32*Hv.
template <typename T>
__device__ __forceinline__ void to_heads_impl(const T* __restrict__ src, int ld, int col0, float* __restrict__ dst,
                                              int S, int Sp, int Hv) {
    const int i = blockIdx.x, b = blockIdx.y, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const i64 o = ((i64)(b * Hv + h) * Sp + i) * GDN_D;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int d = lane + 32 * e;
        dst[o + d] = i < S ? to_f32(src[(i64)(b * S + i) * ld + col0 + h * GDN_D + d]) : 0.0f;
    }
}
extern "C" __global__ void gdn_to_heads_bf16(const bf16_t* src, int ld, int col0, float* dst, int S, int Sp, int Hv) {
    to_heads_impl(src, ld, col0, dst, S, Sp, Hv);
}
extern "C" __global__ void gdn_to_heads_f32(const float* src, int ld, int col0, float* dst, int S, int Sp, int Hv) {
    to_heads_impl(src, ld, col0, dst, S, Sp, Hv);
}

// Segment codes, gc and beta per (b, h, chunk): one thread walks the chunk's 64 tokens.
// code = (segment start within the chunk) | (carry << 8).
extern "C" __global__ void gdn_prep_g(const float* __restrict__ g, const float* __restrict__ beta,
                                      const int* __restrict__ doc_start, float* __restrict__ GC,
                                      float* __restrict__ BT, int* __restrict__ CODE, int B, int S, int Sp, int Hv,
                                      int NC) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * Hv * NC) return;
    const int n = idx % NC, h = (idx / NC) % Hv, b = idx / (NC * Hv);
    const int c0 = n * GDN_C;
    float acc = 0.0f;
    int prev = -1;
    for (int j = 0; j < GDN_C; ++j) {
        const int i = c0 + j;
        int code;
        float gv = 0.0f, bv = 0.0f;
        if (i < S) {
            const int ds = doc_start ? doc_start[(i64)b * S + i] : 0;
            const int local = (ds > c0 ? ds : c0) - c0;
            code = local | ((ds < c0 ? 1 : 0) << 8);
            gv = g[((i64)b * S + i) * Hv + h];
            bv = beta[((i64)b * S + i) * Hv + h];
        } else {
            code = prev;  // padding continues the last segment
        }
        acc = (code == prev ? acc : 0.0f) + gv;
        const i64 o = (i64)(b * Hv + h) * Sp + i;
        GC[o] = acc;
        BT[o] = bv;
        if (h == 0) CODE[(i64)b * Sp + i] = code;
        prev = code;
    }
}

// ------------------------------------------------------------------------------------------------
// Chunk-local matrices: P (in place over QK), T = (I + A)^-1, Tb = T diag(beta), Tw = T diag(beta c e^gc).
// grid B*Hv*NC, block 256.
extern "C" __global__ void __launch_bounds__(256) gdn_tri_fwd(const float* __restrict__ KK, float* __restrict__ P,
                                                              const float* __restrict__ GC,
                                                              const float* __restrict__ BT,
                                                              const int* __restrict__ CODE, float* __restrict__ Tout,
                                                              float* __restrict__ Tb, float* __restrict__ Tw, int Hv,
                                                              int NC, int Sp, int delta) {
    __shared__ float gc[GDN_C], bt[GDN_C];
    __shared__ int cd[GDN_C];
    __shared__ __align__(16) float A[GDN_C][GDN_C];
    const int cidx = blockIdx.x, n = cidx % NC, bh = cidx / NC, b = bh / Hv;
    const int tid = threadIdx.x;
    if (tid < GDN_C) {
        gc[tid] = GC[(i64)bh * Sp + n * GDN_C + tid];
        bt[tid] = BT[(i64)bh * Sp + n * GDN_C + tid];
        cd[tid] = CODE[(i64)b * Sp + n * GDN_C + tid];
    }
    __syncthreads();
    const i64 m0 = (i64)cidx * GDN_C * GDN_C;
    for (int e = tid; e < GDN_C * GDN_C; e += blockDim.x) {
        const int i = e >> 6, j = e & 63;
        const bool vis = cd[i] == cd[j] && j <= i;
        const float E = vis ? expf(gc[i] - gc[j]) : 0.0f;
        P[m0 + e] = vis ? P[m0 + e] * E : 0.0f;
        A[i][j] = (delta && vis && j < i) ? bt[i] * KK[m0 + e] * E : 0.0f;
    }
    __syncthreads();
    if (tid >= GDN_C) return;
    // Forward substitution, one column per thread with the column in registers:
    // T[i][j] = [i = j] - sum_{m < i} A[i][m] T[m][j] (T[m][j] = 0 for m < j, so rows above j stay 0).
    // A[i][m] is the same address for every thread (broadcast).
    const int j = tid;
    float t[GDN_C];
#pragma unroll
    for (int i = 0; i < GDN_C; ++i) t[i] = i == j ? 1.0f : 0.0f;
    if (delta) {
#pragma unroll
        for (int i = 1; i < GDN_C; ++i) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int m = 0; m < (i & ~3); m += 4) {
                const float4 a = *reinterpret_cast<const float4*>(&A[i][m]);
                s0 = fmaf(a.x, t[m], s0);
                s1 = fmaf(a.y, t[m + 1], s1);
                s0 = fmaf(a.z, t[m + 2], s0);
                s1 = fmaf(a.w, t[m + 3], s1);
            }
#pragma unroll
            for (int m = i & ~3; m < i; ++m) s0 = fmaf(A[i][m], t[m], s0);
            if (i != j) t[i] = -(s0 + s1);
        }
    }
    const float bj = bt[j], wj = delta && gdn_carry(cd[j]) ? bt[j] * expf(gc[j]) : 0.0f;
#pragma unroll
    for (int i = 0; i < GDN_C; ++i) {
        const i64 o = m0 + i * GDN_C + j;
        if (Tout) Tout[o] = t[i];
        Tb[o] = t[i] * bj;
        Tw[o] = t[i] * wj;
    }
}

// ------------------------------------------------------------------------------------------------
// Sequential scan over chunks. grid (NVT, Hv, B), block 256; dynamic smem (SCAN_*_SMEM in mod.rs).
// A block owns 32 value columns of one head and row. Per chunk it multiplies 64x128 matrices (W, Q, K)
// with the state tile: small GEMMs on shared memory with register micro-tiles; thread (ty = tid/16,
// tx = tid%16) computes rows ty*TM.. and columns tx*2, tx*2+1. The matrices stream in with cp.async into
// two buffers used round-robin (load t+2 is issued as soon as phase t frees its buffer), so global
// latency overlaps the previous phase. Row scalings (e^gc factors) are applied to results or to the
// small right operands instead of the streamed matrices.

#define GDN_LDM (GDN_D + 4)   // padded row of a streamed 64x128 matrix
#define GDN_LDP (GDN_C + 4)   // padded row of P

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }

// Row-major [rows][W] global block (row stride gld) -> shared rows of stride sld.
template <int W>
__device__ __forceinline__ void cp_rows(float* dst, int sld, const float* __restrict__ src, int gld, int rows) {
    for (int e = threadIdx.x; e < rows * W / 4; e += blockDim.x) {
        const int i = e / (W / 4), c4 = (e % (W / 4)) * 4;
        cp_async16(dst + i * sld + c4, src + (i64)i * gld + c4);
    }
}

// acc[r][c] += sum_k At[k*lda + i0 + r] * B[k*BV + j0 + c]   (left operand stored transposed)
template <int TM>
__device__ __forceinline__ void mm_acc(float (&acc)[TM][2], const float* At, int lda, const float* B, int K, int i0,
                                       int j0) {
#pragma unroll 4
    for (int k = 0; k < K; ++k) {
        float a[TM];
#pragma unroll
        for (int r = 0; r < TM; r += 4) {
            const float4 v = *reinterpret_cast<const float4*>(At + k * lda + i0 + r);
            a[r] = v.x;
            a[r + 1] = v.y;
            a[r + 2] = v.z;
            a[r + 3] = v.w;
        }
        const float2 b = *reinterpret_cast<const float2*>(B + k * GDN_BV + j0);
#pragma unroll
        for (int r = 0; r < TM; ++r) {
            acc[r][0] = fmaf(a[r], b.x, acc[r][0]);
            acc[r][1] = fmaf(a[r], b.y, acc[r][1]);
        }
    }
}

// acc[r][c] += sum_k A[(i0 + r)*lda + k] * B[k*BV + j0 + c]   (left operand row-major, padded rows)
template <int TM>
__device__ __forceinline__ void mm_acc_n(float (&acc)[TM][2], const float* A, int lda, const float* B, int K, int i0,
                                         int j0) {
#pragma unroll 2
    for (int k = 0; k < K; k += 4) {
        float4 a[TM];
#pragma unroll
        for (int r = 0; r < TM; ++r) a[r] = *reinterpret_cast<const float4*>(A + (i0 + r) * lda + k);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const float2 b = *reinterpret_cast<const float2*>(B + (k + kk) * GDN_BV + j0);
#pragma unroll
            for (int r = 0; r < TM; ++r) {
                const float av = kk == 0 ? a[r].x : kk == 1 ? a[r].y : kk == 2 ? a[r].z : a[r].w;
                acc[r][0] = fmaf(av, b.x, acc[r][0]);
                acc[r][1] = fmaf(av, b.y, acc[r][1]);
            }
        }
    }
}

template <int TM>
__device__ __forceinline__ void zero(float (&acc)[TM][2]) {
#pragma unroll
    for (int r = 0; r < TM; ++r) acc[r][0] = acc[r][1] = 0.0f;
}

// Per-chunk scale factors in shared memory: qs_i = c_i e^{gc_i} (rows of Qd), ks_i = [seg_i = seg_last]
// e^{gc_last - gc_i} (rows of Kd), and a = c_last e^{gc_last}.
__device__ __forceinline__ void chunk_scales(const float* __restrict__ GC, const int* __restrict__ CODE, i64 goff,
                                             i64 coff, float* qs, float* ks, float* a) {
    const int t = threadIdx.x;
    if (t < GDN_C) {
        const int cl = CODE[coff + GDN_C - 1], ci = CODE[coff + t];
        const float gl = GC[goff + GDN_C - 1], gi = GC[goff + t];
        qs[t] = gdn_carry(ci) ? expf(gi) : 0.0f;
        ks[t] = ci == cl ? expf(gl - gi) : 0.0f;
        if (t == 0) *a = gdn_carry(cl) ? expf(gl) : 0.0f;
    }
}

// Forward scan. Phases per chunk: W (Vn = U - W S), Q (O = qs (Q S) + P Vn; skipped without O),
// K (S = a S + K^T (ks Vn)).
template <typename TO>
__device__ __forceinline__ void scan_fwd_impl(const float* __restrict__ W, const float* __restrict__ U,
                                              const float* __restrict__ Qh, const float* __restrict__ Kh,
                                              const float* __restrict__ P, const float* __restrict__ GC,
                                              const int* __restrict__ CODE, TO* __restrict__ O, int ldo,
                                              float* __restrict__ states, float* __restrict__ Vn_out,
                                              float* __restrict__ fin, int S, int Sp, int Hv, int NC) {
    extern __shared__ float4 smem4[];
    float* Ss = reinterpret_cast<float*>(smem4);      // [128][BV]
    float* Mb[2] = {Ss + GDN_D * GDN_BV, Ss + GDN_D * GDN_BV + GDN_C * GDN_LDM};
    float* Vs = Mb[1] + GDN_C * GDN_LDM;               // [64][BV]
    float* Ps = Vs + GDN_C * GDN_BV;                    // [64][LDP], only with O
    __shared__ float qs[GDN_C], ks[GDN_C], a_s;
    const int vt = blockIdx.x, h = blockIdx.y, b = blockIdx.z, bh = b * Hv + h;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int j0 = tx * 2, c0 = vt * GDN_BV;
    const int kinds = O ? 3 : 2;  // matrices per chunk: W, (Q), K
    const int total = NC * kinds;
    // Issues load t (matrix t%kinds of chunk t/kinds) into buffer t%2, with U (for W) or P (for Q).
    auto issue = [&](int t) {
        if (t < total) {
            const int n = t / kinds, kind = t % kinds;
            const i64 cidx = (i64)bh * NC + n;
            const i64 hm = ((i64)bh * Sp + n * GDN_C) * GDN_D;
            float* dst = Mb[t & 1];
            if (kind == 0) {
                cp_rows<GDN_D>(dst, GDN_LDM, W + cidx * GDN_C * GDN_D, GDN_D, GDN_C);
            } else if (kind == 1 && O) {
                cp_rows<GDN_D>(dst, GDN_LDM, Qh + hm, GDN_D, GDN_C);
                cp_rows<GDN_C>(Ps, GDN_LDP, P + cidx * GDN_C * GDN_C, GDN_C, GDN_C);
            } else {
                cp_rows<GDN_D>(dst, GDN_LDM, Kh + hm, GDN_D, GDN_C);
            }
        }
        cp_async_commit();
    };
    for (int e = tid; e < GDN_D * GDN_BV; e += blockDim.x) Ss[e] = 0.0f;
    // U rows of this thread for the next W phase, loaded one phase ahead (registers).
    float2 ureg[4];
    auto prefetch_u = [&](int n) {
        const i64 cidx = (i64)bh * NC + n;
#pragma unroll
        for (int r = 0; r < 4; ++r)
            ureg[r] = *reinterpret_cast<const float2*>(U + cidx * GDN_C * GDN_D + (ty * 4 + r) * GDN_D + c0 + j0);
    };
    prefetch_u(0);
    issue(0);
    issue(1);
    for (int t = 0; t < total; ++t) {
        const int n = t / kinds, kind = t % kinds;
        const i64 cidx = (i64)bh * NC + n;
        const float* Mc = Mb[t & 1];
        if (kind == 0) {
            if (states) {
                for (int e = tid; e < GDN_D * GDN_BV; e += blockDim.x)
                    states[cidx * GDN_D * GDN_D + (e >> 5) * GDN_D + c0 + (e & 31)] = Ss[e];
            }
            chunk_scales(GC, CODE, (i64)bh * Sp + n * GDN_C, (i64)b * Sp + n * GDN_C, qs, ks, &a_s);
        }
        cp_async_wait1();
        __syncthreads();
        if (kind == 0) {
            // Vn = U - W S
            float acc[4][2];
            zero(acc);
            mm_acc_n<4>(acc, Mc, GDN_LDM, Ss, GDN_D, ty * 4, j0);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int i = ty * 4 + r;
                const float2 u = ureg[r];
                const float2 v = make_float2(u.x - acc[r][0], u.y - acc[r][1]);
                *reinterpret_cast<float2*>(Vs + i * GDN_BV + j0) = v;
                if (Vn_out) *reinterpret_cast<float2*>(Vn_out + cidx * GDN_C * GDN_D + i * GDN_D + c0 + j0) = v;
            }
        } else if (kind == 1 && O) {
            // O = qs (Q S) + P Vn
            float acc[4][2], acc2[4][2];
            zero(acc);
            zero(acc2);
            mm_acc_n<4>(acc, Mc, GDN_LDM, Ss, GDN_D, ty * 4, j0);
            mm_acc_n<4>(acc2, Ps, GDN_LDP, Vs, GDN_C, ty * 4, j0);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int i = ty * 4 + r, tok = n * GDN_C + i;
                if (tok < S) {
                    TO* dst = O + (i64)(b * S + tok) * ldo + h * GDN_D + c0 + j0;
                    dst[0] = from_f32<TO>(fmaf(qs[i], acc[r][0], acc2[r][0]));
                    dst[1] = from_f32<TO>(fmaf(qs[i], acc[r][1], acc2[r][1]));
                }
            }
            __syncthreads();
        } else {
            // S = a S + K^T (ks Vn): scale Vn rows in place first.
            for (int e = tid; e < GDN_C * GDN_BV; e += blockDim.x) Vs[e] *= ks[e >> 5];
            __syncthreads();
            float su[8][2];
            zero(su);
            mm_acc<8>(su, Mc, GDN_LDM, Vs, GDN_C, ty * 8, j0);
            const float a = a_s;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                float* sp = Ss + (ty * 8 + r) * GDN_BV + j0;
                sp[0] = fmaf(a, sp[0], su[r][0]);
                sp[1] = fmaf(a, sp[1], su[r][1]);
            }
        }
        __syncthreads();
        issue(t + 2);
        if (kind == kinds - 1 && n + 1 < NC) prefetch_u(n + 1);
    }
    cp_async_wait0();
    if (fin) {
        __syncthreads();
        for (int e = tid; e < GDN_D * GDN_BV; e += blockDim.x)
            fin[(i64)bh * GDN_D * GDN_D + (e >> 5) * GDN_D + c0 + (e & 31)] = Ss[e];
    }
}

#define SCAN_FWD(NAME, TO)                                                                                           \
    extern "C" __global__ void __launch_bounds__(256)                                                                \
        NAME(const float* W, const float* U, const float* Qh, const float* Kh, const float* P, const float* GC,        \
             const int* CODE, TO* O, int ldo, float* states, float* Vn_out, float* fin, int S, int Sp, int Hv, int NC) { \
        scan_fwd_impl<TO>(W, U, Qh, Kh, P, GC, CODE, O, ldo, states, Vn_out, fin, S, Sp, Hv, NC);                   \
    }
SCAN_FWD(gdn_scan_fwd_f32, float)
SCAN_FWD(gdn_scan_fwd_bf16, bf16_t)

// Reverse scan: carries dS (gradient of the state after the chunk). dVn holds P^T dO on entry (a batched
// GEMM) and dVn on exit. Phases per chunk (last chunk first):
//   K: dstates[n] = dS', da = <dS', S_n>, dVn += ks (K dS')
//   Q: dS1 = Q^T (qs dO)
//   W: dS = a dS' + dS1 - W^T dVn
extern "C" __global__ void __launch_bounds__(256) gdn_scan_bwd(const float* __restrict__ dOh,
                                                               const float* __restrict__ Qh,
                                                               const float* __restrict__ Kh,
                                                               const float* __restrict__ W,
                                                               const float* __restrict__ GC,
                                                               const int* __restrict__ CODE,
                                                               const float* __restrict__ states,
                                                               float* __restrict__ dstates, float* __restrict__ dVn,
                                                               float* __restrict__ da_part, int Sp, int Hv, int NC) {
    extern __shared__ float4 smem4[];
    float* Ss = reinterpret_cast<float*>(smem4);      // dS [128][BV]
    float* Mb[2] = {Ss + GDN_D * GDN_BV, Ss + GDN_D * GDN_BV + GDN_C * GDN_LDM};
    float* Vs = Mb[1] + GDN_C * GDN_LDM;               // dVn [64][BV]
    float* Ds = Vs + GDN_C * GDN_BV;                    // dO [64][BV]
    __shared__ float qs[GDN_C], ks[GDN_C], a_s, red[32];
    const int vt = blockIdx.x, h = blockIdx.y, b = blockIdx.z, bh = b * Hv + h;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int j0 = tx * 2, c0 = vt * GDN_BV;
    const int total = NC * 3;
    auto chunk_of = [&](int t) { return NC - 1 - t / 3; };
    auto issue = [&](int t) {
        if (t < total) {
            const int n = chunk_of(t), kind = t % 3;
            const i64 cidx = (i64)bh * NC + n;
            const i64 hm = ((i64)bh * Sp + n * GDN_C) * GDN_D;
            float* dst = Mb[t & 1];
            if (kind == 0) {
                cp_rows<GDN_D>(dst, GDN_LDM, Kh + hm, GDN_D, GDN_C);
            } else if (kind == 1) {
                cp_rows<GDN_D>(dst, GDN_LDM, Qh + hm, GDN_D, GDN_C);
                cp_rows<GDN_BV>(Ds, GDN_BV, dOh + hm + c0, GDN_D, GDN_C);
            } else {
                cp_rows<GDN_D>(dst, GDN_LDM, W + cidx * GDN_C * GDN_D, GDN_D, GDN_C);
            }
        }
        cp_async_commit();
    };
    for (int e = tid; e < GDN_D * GDN_BV; e += blockDim.x) Ss[e] = 0.0f;
    // State tile S_n and the P^T dO rows of this thread for the next K phase, loaded one phase ahead.
    float sreg[GDN_D * GDN_BV / 256];
    float2 preg[4];
    auto prefetch = [&](int n) {
        const i64 cidx = (i64)bh * NC + n;
#pragma unroll
        for (int q = 0; q < GDN_D * GDN_BV / 256; ++q) {
            const int e = tid + 256 * q;
            sreg[q] = states[cidx * GDN_D * GDN_D + (e >> 5) * GDN_D + c0 + (e & 31)];
        }
#pragma unroll
        for (int r = 0; r < 4; ++r)
            preg[r] = *reinterpret_cast<const float2*>(dVn + cidx * GDN_C * GDN_D + (ty * 4 + r) * GDN_D + c0 + j0);
    };
    prefetch(NC - 1);
    issue(0);
    issue(1);
    float s1[8][2];
    for (int t = 0; t < total; ++t) {
        const int n = chunk_of(t), kind = t % 3;
        const i64 cidx = (i64)bh * NC + n;
        const float* Mc = Mb[t & 1];
        if (kind == 0) {
            chunk_scales(GC, CODE, (i64)bh * Sp + n * GDN_C, (i64)b * Sp + n * GDN_C, qs, ks, &a_s);
            for (int e = tid; e < GDN_D * GDN_BV; e += blockDim.x)
                dstates[cidx * GDN_D * GDN_D + (e >> 5) * GDN_D + c0 + (e & 31)] = Ss[e];
        }
        cp_async_wait1();
        __syncthreads();
        if (kind == 0) {
            float da = 0.0f;
#pragma unroll
            for (int q = 0; q < GDN_D * GDN_BV / 256; ++q) da = fmaf(Ss[tid + 256 * q], sreg[q], da);
            da = block_sum(da, red);
            if (tid == 0) da_part[cidx * GDN_NVT + vt] = da;
            // dVn = P^T dO + ks (K dS')
            float acc2[4][2];
            zero(acc2);
            mm_acc_n<4>(acc2, Mc, GDN_LDM, Ss, GDN_D, ty * 4, j0);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int i = ty * 4 + r;
                float2* g = reinterpret_cast<float2*>(dVn + cidx * GDN_C * GDN_D + i * GDN_D + c0 + j0);
                const float2 p = preg[r];
                const float2 v = make_float2(fmaf(ks[i], acc2[r][0], p.x), fmaf(ks[i], acc2[r][1], p.y));
                *reinterpret_cast<float2*>(Vs + i * GDN_BV + j0) = v;
                *g = v;
            }
        } else if (kind == 1) {
            // dS1 = Q^T (qs dO): scale dO rows in place.
            for (int e = tid; e < GDN_C * GDN_BV; e += blockDim.x) Ds[e] *= qs[e >> 5];
            __syncthreads();
            zero(s1);
            mm_acc<8>(s1, Mc, GDN_LDM, Ds, GDN_C, ty * 8, j0);
        } else {
            float s2[8][2];
            zero(s2);
            mm_acc<8>(s2, Mc, GDN_LDM, Vs, GDN_C, ty * 8, j0);
            const float a = a_s;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                float* sp = Ss + (ty * 8 + r) * GDN_BV + j0;
                sp[0] = fmaf(a, sp[0], s1[r][0] - s2[r][0]);
                sp[1] = fmaf(a, sp[1], s1[r][1] - s2[r][1]);
            }
        }
        __syncthreads();
        issue(t + 2);
        if (kind == 2 && n > 0) prefetch(n - 1);
    }
    cp_async_wait0();
}

// 64x64x64 product on shared memory with 4x4 register tiles: thread (ty = tid/16, tx = tid%16) owns rows
// ty*4.. and columns tx + 16c. a(i, m) and b(m, j) read the operands (padded [64][65] layouts keep both
// row and column reads conflict-free).
template <typename FA, typename FB>
__device__ __forceinline__ void mm64(float (&acc)[4][4], FA a, FB b) {
    const int ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;
#pragma unroll 4
    for (int m = 0; m < GDN_C; ++m) {
        float av[4], bv[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) av[r] = a(ty * 4 + r, m);
#pragma unroll
        for (int c = 0; c < 4; ++c) bv[c] = b(m, tx + 16 * c);
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[r][c] = fmaf(av[r], bv[c], acc[r][c]);
    }
}

template <typename F>
__device__ __forceinline__ void store64(const float (&acc)[4][4], F f) {
    const int ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) f(ty * 4 + r, tx + 16 * c, acc[r][c]);
}

// ------------------------------------------------------------------------------------------------
// Chunk-local backward through T, A and P. grid B*Hv*NC, block 256, dynamic smem 4 x 64x65 floats.
//   inputs  dTb = dVn V^T,  dTwn = (dVn S^T) K^T = -dTw,  dP = dO Vn^T
//   outputs M1 = dP o E (masked), M2s = M2 + M2^T with M2_ij = dA_ij beta_i E_ij,
//           dB_part (dbeta), dGC_part (gradient of gc) per token.
extern "C" __global__ void __launch_bounds__(256) gdn_tri_bwd(
    const float* __restrict__ Tg, const float* __restrict__ KK, const float* __restrict__ P,
    const float* __restrict__ dP, const float* __restrict__ dTb, const float* __restrict__ dTwn,
    const float* __restrict__ GC, const float* __restrict__ BT, const int* __restrict__ CODE, float* __restrict__ M1,
    float* __restrict__ M2s, float* __restrict__ dB_part, float* __restrict__ dGC_part, int Hv, int NC, int Sp,
    int delta) {
    extern __shared__ float4 smem4[];
    typedef float Mat[GDN_C + 1];
    Mat* Tm = reinterpret_cast<Mat*>(smem4);
    Mat* DT = Tm + GDN_C;
    Mat* X = DT + GDN_C;
    Mat* Y = X + GDN_C;
    __shared__ float gc[GDN_C], bt[GDN_C], wv[GDN_C], db_s[GDN_C], dgc_s[GDN_C];
    __shared__ int cd[GDN_C];
    const int cidx = blockIdx.x, n = cidx % NC, bh = cidx / NC, b = bh / Hv;
    const int tid = threadIdx.x;
    const i64 m0 = (i64)cidx * GDN_C * GDN_C;
    if (tid < GDN_C) {
        gc[tid] = GC[(i64)bh * Sp + n * GDN_C + tid];
        bt[tid] = BT[(i64)bh * Sp + n * GDN_C + tid];
        cd[tid] = CODE[(i64)b * Sp + n * GDN_C + tid];
        wv[tid] = gdn_carry(cd[tid]) ? bt[tid] * expf(gc[tid]) : 0.0f;
    }
    for (int e = tid; e < GDN_C * GDN_C; e += blockDim.x) Tm[e >> 6][e & 63] = Tg[m0 + e];
    __syncthreads();
    // beta and w paths of Tb = T diag(beta), Tw = T diag(w): column sums of dTb o T and dTw o T.
    if (tid < GDN_C) {
        const int jj = tid;
        float sb = 0.0f, sw = 0.0f;
        for (int i = 0; i < GDN_C; ++i) {
            sb = fmaf(dTb[m0 + i * GDN_C + jj], Tm[i][jj], sb);
            sw = fmaf(-dTwn[m0 + i * GDN_C + jj], Tm[i][jj], sw);
        }
        const float cj = gdn_carry(cd[jj]) ? expf(gc[jj]) : 0.0f;
        db_s[jj] = sb + (delta ? sw * cj : 0.0f);
        dgc_s[jj] = delta ? sw * wv[jj] : 0.0f;
    }
    if (delta) {
        for (int e = tid; e < GDN_C * GDN_C; e += blockDim.x) {
            const int i = e >> 6, jj = e & 63;
            DT[i][jj] = dTb[m0 + e] * bt[jj] - dTwn[m0 + e] * wv[jj];
        }
        __syncthreads();
        // X = dT T^T
        {
            float acc[4][4];
            mm64(acc, [&](int i, int m) { return DT[i][m]; }, [&](int m, int jj) { return Tm[jj][m]; });
            store64(acc, [&](int i, int jj, float v) { X[i][jj] = v; });
        }
        __syncthreads();
        // dL = -T^T X  (into DT)
        {
            float acc[4][4];
            mm64(acc, [&](int i, int m) { return Tm[m][i]; }, [&](int m, int jj) { return X[m][jj]; });
            store64(acc, [&](int i, int jj, float v) { DT[i][jj] = -v; });
        }
        __syncthreads();
        // dA = dL on the strictly lower same-segment entries; A_ij = beta_i KK_ij E_ij.
        for (int e = tid; e < GDN_C * GDN_C; e += blockDim.x) {
            const int i = e >> 6, jj = e & 63;
            float ya = 0.0f, xa = 0.0f, m2 = 0.0f;
            if (jj < i && cd[i] == cd[jj]) {
                const float E = expf(gc[i] - gc[jj]);
                const float dA = DT[i][jj];
                const float kk = KK[m0 + e];
                ya = dA * bt[i] * kk * E;  // dA o A
                xa = dA * kk * E;          // -> dbeta_i
                m2 = dA * bt[i] * E;
            }
            Y[i][jj] = ya;
            X[i][jj] = xa;
            Tm[i][jj] = m2;
        }
        __syncthreads();
        for (int e = tid; e < GDN_C * GDN_C; e += blockDim.x) {
            const int i = e >> 6, jj = e & 63;
            M2s[m0 + e] = Tm[i][jj] + Tm[jj][i];
        }
        if (tid < GDN_C) {
            const int i = tid;
            float sx = 0.0f, sr = 0.0f, sc = 0.0f;
            for (int jj = 0; jj < GDN_C; ++jj) {
                sx += X[i][jj];
                sr += Y[i][jj];
                sc += Y[jj][i];
            }
            db_s[i] += sx;
            dgc_s[i] += sr - sc;
        }
        __syncthreads();
    } else {
        for (int e = tid; e < GDN_C * GDN_C; e += blockDim.x) M2s[m0 + e] = 0.0f;
        __syncthreads();
    }
    // P path: P_ij = (q_i.k_j) E_ij.
    for (int e = tid; e < GDN_C * GDN_C; e += blockDim.x) {
        const int i = e >> 6, jj = e & 63;
        const bool vis = jj <= i && cd[i] == cd[jj];
        const float d = dP[m0 + e];
        M1[m0 + e] = vis ? d * expf(gc[i] - gc[jj]) : 0.0f;
        Y[i][jj] = vis ? d * P[m0 + e] : 0.0f;
    }
    __syncthreads();
    if (tid < GDN_C) {
        const int i = tid;
        float sr = 0.0f, sc = 0.0f;
        for (int jj = 0; jj < GDN_C; ++jj) {
            sr += Y[i][jj];
            sc += Y[jj][i];
        }
        dB_part[(i64)cidx * GDN_C + i] = db_s[i];
        dGC_part[(i64)cidx * GDN_C + i] = dgc_s[i] + sr - sc;
    }
}

// ------------------------------------------------------------------------------------------------
// Per chunk: finish dq^, dk^ (in place over dQacc, dKacc), write dv, dg (segment-wise reverse cumsum of
// dgc) and dbeta. grid B*Hv*NC, block 256 (warp w takes tokens w, w+8, ...).
template <typename TG>
__device__ __forceinline__ void chunk_final_impl(float* __restrict__ dQacc, float* __restrict__ dKacc,
                                                 const float* __restrict__ dQd, const float* __restrict__ dKd,
                                                 const float* __restrict__ Qh, const float* __restrict__ Kh,
                                                 const float* __restrict__ dVh, const float* __restrict__ GC,
                                                 const int* __restrict__ CODE, const float* __restrict__ da_part,
                                                 const float* __restrict__ dB_part,
                                                 const float* __restrict__ dGC_part, TG* __restrict__ dqkv, int ldq,
                                                 float* __restrict__ dg, float* __restrict__ dbeta, int S, int Sp,
                                                 int Hk, int Hv, int NC) {
    __shared__ float gc[GDN_C], dgc[GDN_C], t2[GDN_C];
    __shared__ int cd[GDN_C];
    const int cidx = blockIdx.x, n = cidx % NC, bh = cidx / NC, b = bh / Hv, h = bh % Hv;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    if (tid < GDN_C) {
        gc[tid] = GC[(i64)bh * Sp + n * GDN_C + tid];
        cd[tid] = CODE[(i64)b * Sp + n * GDN_C + tid];
    }
    __syncthreads();
    const int clast = cd[GDN_C - 1];
    const float glast = gc[GDN_C - 1];
    for (int i = w; i < GDN_C; i += 8) {
        const i64 o = ((i64)bh * Sp + n * GDN_C + i) * GDN_D;
        const float eq = gdn_carry(cd[i]) ? expf(gc[i]) : 0.0f;
        const float ek = cd[i] == clast ? expf(glast - gc[i]) : 0.0f;
        float s1 = 0.0f, s2 = 0.0f;
        const int tok = n * GDN_C + i;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int d = lane + 32 * e;
            const float qd = dQd[o + d], kd = dKd[o + d];
            s1 = fmaf(Qh[o + d], qd, s1);
            s2 = fmaf(Kh[o + d], kd, s2);
            dQacc[o + d] += eq * qd;
            dKacc[o + d] += ek * kd;
            if (tok < S) dqkv[(i64)(b * S + tok) * ldq + (2 * Hk + h) * GDN_D + d] = from_f32<TG>(dVh[o + d]);
        }
        s1 = warp_sum(s1) * eq;
        s2 = warp_sum(s2) * ek;
        if (lane == 0) {
            dgc[i] = dGC_part[(i64)cidx * GDN_C + i] + s1 - s2;
            t2[i] = s2;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float x = 0.0f;
        for (int i = 0; i < GDN_C; ++i) x += t2[i];
        float da = 0.0f;
        for (int v = 0; v < GDN_NVT; ++v) da += da_part[(i64)cidx * GDN_NVT + v];
        const float a = gdn_carry(clast) ? expf(glast) : 0.0f;
        dgc[GDN_C - 1] += x + a * da;
        float acc = 0.0f;
        for (int i = GDN_C - 1; i >= 0; --i) {
            if (i == GDN_C - 1 || cd[i] != cd[i + 1]) acc = 0.0f;
            acc += dgc[i];
            const int tok = n * GDN_C + i;
            if (tok < S) {
                dg[(i64)(b * S + tok) * Hv + h] = acc;
                dbeta[(i64)(b * S + tok) * Hv + h] = dB_part[(i64)cidx * GDN_C + i];
            }
        }
    }
}

#define CHUNK_FINAL(NAME, TG)                                                                                       \
    extern "C" __global__ void __launch_bounds__(256)                                                               \
        NAME(float* dQacc, float* dKacc, const float* dQd, const float* dKd, const float* Qh, const float* Kh,        \
             const float* dVh, const float* GC, const int* CODE, const float* da_part, const float* dB_part,          \
             const float* dGC_part, TG* dqkv, int ldq, float* dg, float* dbeta, int S, int Sp, int Hk, int Hv, int NC) { \
        chunk_final_impl<TG>(dQacc, dKacc, dQd, dKd, Qh, Kh, dVh, GC, CODE, da_part, dB_part, dGC_part, dqkv, ldq,  \
                             dg, dbeta, S, Sp, Hk, Hv, NC);                                                         \
    }
CHUNK_FINAL(gdn_chunk_final_f32, float)
CHUNK_FINAL(gdn_chunk_final_bf16, bf16_t)

// Sum dq^, dk^ over each key head's value heads, then back through scale and l2norm into dqkv.
// grid (S, B), block 32*Hk.
template <typename TQ, typename TG>
__device__ __forceinline__ void qk_final_impl(const TQ* __restrict__ qkv, int ld, const float* __restrict__ dQh,
                                              const float* __restrict__ dKh, TG* __restrict__ dqkv, int S, int Sp,
                                              int Hk, int Hv, int l2norm, float scale) {
    const int i = blockIdx.x, b = blockIdx.y, kh = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int G = Hv / Hk;
    const TQ* row = qkv + (i64)(b * S + i) * ld;
    TG* drow = dqkv + (i64)(b * S + i) * ld;
#pragma unroll
    for (int which = 0; which < 2; ++which) {
        const float* dH = which ? dKh : dQh;
        const float sc = which ? 1.0f : scale;
        const int c0 = (which * Hk + kh) * GDN_D;
        float x[4], du[4];
        float ss = 0.0f, ud = 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int d = lane + 32 * e;
            x[e] = to_f32(row[c0 + d]);
            float s = 0.0f;
            for (int r = 0; r < G; ++r) s += dH[((i64)(b * Hv + kh * G + r) * Sp + i) * GDN_D + d];
            du[e] = s * sc;
            ss = fmaf(x[e], x[e], ss);
            ud = fmaf(x[e], du[e], ud);
        }
        float rn = 1.0f, u_du = 0.0f;
        if (l2norm) {
            rn = rsqrtf(warp_sum(ss) + GDN_EPS);
            u_du = warp_sum(ud) * rn;  // u . du with u = x rn
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) drow[c0 + lane + 32 * e] = from_f32<TG>(rn * (du[e] - x[e] * rn * u_du));
    }
}

#define QK_FINAL(NAME, TQ, TG)                                                                                  \
    extern "C" __global__ void NAME(const TQ* qkv, int ld, const float* dQh, const float* dKh, TG* dqkv, int S, \
                                    int Sp, int Hk, int Hv, int l2norm, float scale) {                         \
        qk_final_impl<TQ, TG>(qkv, ld, dQh, dKh, dqkv, S, Sp, Hk, Hv, l2norm, scale);                          \
    }
QK_FINAL(gdn_qk_final_bf16_bf16, bf16_t, bf16_t)
QK_FINAL(gdn_qk_final_bf16_f32, bf16_t, float)
QK_FINAL(gdn_qk_final_f32_f32, float, float)

// ------------------------------------------------------------------------------------------------
// Token-by-token forward (reference and fallback): one warp per (value tile of 32 columns, head, row);
// lane j keeps column j of the state (128 floats) in registers.
template <typename TQ, typename TO>
__device__ __forceinline__ void recurrent_fwd_impl(const TQ* __restrict__ qkv, int ld, const float* __restrict__ g,
                                                   const float* __restrict__ beta,
                                                   const int* __restrict__ doc_start, TO* __restrict__ O, int ldo,
                                                   float* __restrict__ fin, int S, int Hk, int Hv, int l2norm,
                                                   float scale, int delta) {
    __shared__ float qs[GDN_D], ks[GDN_D];
    const int vt = blockIdx.x, h = blockIdx.y, b = blockIdx.z, lane = threadIdx.x;
    const int kh = h / (Hv / Hk);
    const int col = vt * 32 + lane;
    float st[GDN_D];
#pragma unroll
    for (int k = 0; k < GDN_D; ++k) st[k] = 0.0f;
    for (int i = 0; i < S; ++i) {
        const i64 t = (i64)b * S + i;
        const TQ* row = qkv + t * ld;
        float q[4], k[4], sq = 0.0f, sk = 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            q[e] = to_f32(row[kh * GDN_D + lane + 32 * e]);
            k[e] = to_f32(row[(Hk + kh) * GDN_D + lane + 32 * e]);
            sq = fmaf(q[e], q[e], sq);
            sk = fmaf(k[e], k[e], sk);
        }
        const float rq = l2norm ? rsqrtf(warp_sum(sq) + GDN_EPS) : 1.0f;
        const float rk = l2norm ? rsqrtf(warp_sum(sk) + GDN_EPS) : 1.0f;
        __syncwarp();
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            qs[lane + 32 * e] = q[e] * rq * scale;
            ks[lane + 32 * e] = k[e] * rk;
        }
        __syncwarp();
        const bool reset = (doc_start ? i - doc_start[t] : i) == 0;
        const float dec = reset ? 0.0f : expf(g[t * Hv + h]);
        const float bv = beta[t * Hv + h];
        const float v = to_f32(row[2 * Hk * GDN_D + h * GDN_D + col]);
        float kv = 0.0f;
#pragma unroll
        for (int kk = 0; kk < GDN_D; ++kk) {
            st[kk] *= dec;
            kv = fmaf(st[kk], ks[kk], kv);
        }
        const float dl = bv * (delta ? v - kv : v);
        float o = 0.0f;
#pragma unroll
        for (int kk = 0; kk < GDN_D; ++kk) {
            st[kk] = fmaf(ks[kk], dl, st[kk]);
            o = fmaf(st[kk], qs[kk], o);
        }
        O[t * ldo + h * GDN_D + col] = from_f32<TO>(o);
    }
    if (fin) {
#pragma unroll
        for (int k = 0; k < GDN_D; ++k) fin[((i64)(b * Hv + h) * GDN_D + k) * GDN_D + col] = st[k];
    }
}

#define REC_FWD(NAME, TQ, TO)                                                                                      \
    extern "C" __global__ void __launch_bounds__(32)                                                               \
        NAME(const TQ* qkv, int ld, const float* g, const float* beta, const int* doc_start, TO* O, int ldo,       \
             float* fin, int S, int Hk, int Hv, int l2norm, float scale, int delta) {                              \
        recurrent_fwd_impl<TQ, TO>(qkv, ld, g, beta, doc_start, O, ldo, fin, S, Hk, Hv, l2norm, scale, delta);   \
    }
REC_FWD(gdn_recurrent_fwd_bf16_bf16, bf16_t, bf16_t)
REC_FWD(gdn_recurrent_fwd_bf16_f32, bf16_t, float)
REC_FWD(gdn_recurrent_fwd_f32_f32, float, float)
