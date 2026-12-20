// Flash attention (forward, dQ, dK/dV) on BF16 tensor cores (mma.sync m16n8k16), FP32
// softmax and accumulation. Saved state is the per-row log-sum-exp, never the S x S matrix.
//
// Mask (shared by every kernel): query q of a batch row sees key k iff
//     lo(q) <= k <= q,   lo(q) = max(doc_start[q], window > 0 ? q - window + 1 : 0)
// i.e. causal, never across a document, and at most `window` keys including q itself
// (Hugging Face `sliding_window_overlay`: kv_idx > q_idx - window). doc_start must be
// non-decreasing within a row with doc_start[q] <= q (packed documents, chunked masks);
// the tile bounds rely on it.
//
// Layouts: Q [B,Hq,S,D], K/V [B,Hkv,S,D] (rows of D contiguous), O and dO [B*S, Hq*D],
// LSE and Di [B,Hq,S] F32. Hkv divides Hq; query head h reads KV head h / (Hq/Hkv).
// Optional per-head sink logits (DeepSeek V4): an extra softmax column with no value.
#pragma once
#include "common/kestrel.cuh"

namespace fa {
using namespace kst;

constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2 = 0.6931471805599453f;
#define NEG_INF (__int_as_float(0xff800000))
constexpr int BIG = 0x3fffffff;

__device__ __forceinline__ unsigned smem_addr(const void* p) {
    unsigned r;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));
    return r;
}
// 16-byte async copy global -> shared; zero-fills when !valid.
__device__ __forceinline__ void cp_async16(unsigned dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void ldsm4(unsigned addr, unsigned (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldsm4t(unsigned addr, unsigned (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
// c += a * b, m16n8k16, A row-major, B col-major, BF16 in, F32 accumulate.
__device__ __forceinline__ void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Two floats -> packed bf16x2 (lo in the low half), round to nearest even.
__device__ __forceinline__ unsigned pack_bf16(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

// Copies ROWS x COLS BF16 (COLS % 8 == 0) from global (row stride gstride elements) into
// shared memory with row stride SST elements; rows >= valid are zero-filled.
template <int ROWS, int COLS, int SST, int NT>
__device__ __forceinline__ void load_tile(bf16_t* s, const bf16_t* g, i64 gstride, int valid) {
    constexpr int CPR = COLS / 8;
#pragma unroll 4
    for (int i = threadIdx.x; i < ROWS * CPR; i += NT) {
        const int r = i / CPR, c = (i - r * CPR) * 8;
        const bool ok = r < valid;
        cp_async16(smem_addr(s + r * SST + c), g + (ok ? (i64)r * gstride + c : 0), ok);
    }
}

// Lower bound of visible keys for query q (q < S).
__device__ __forceinline__ int lower_bound(const int* ds, int q, int window) {
    const int d = ds[q];
    return window > 0 ? max(d, q - window + 1) : d;
}

// Last query of the row that may see key k: doc_start is non-decreasing, so binary-search
// the first q > k with doc_start[q] > k; also bounded by the window and S.
__device__ __forceinline__ int last_query(const int* ds, int k, int S, int window) {
    int lo = k, hi = S;  // ds[k] <= k; find first index in (k, S) with ds > k
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (ds[mid] > k) hi = mid; else lo = mid;
    }
    int last = lo;
    if (window > 0) last = min(last, k + window - 1);
    return last;
}

// A fragment (16 x 16) from row-major smem rows [row0, row0+16), cols [col0, col0+16).
template <int SST>
__device__ __forceinline__ void frag_a(const bf16_t* s, int row0, int col0, int lane, unsigned (&a)[4]) {
    ldsm4(smem_addr(s + (row0 + (lane & 15)) * SST + col0 + ((lane >> 4) << 3)), a);
}
// B fragments of two n8 tiles (n0, n0+8) x k16 from smem stored [n][k] (e.g. K rows for Q K^T):
// b[0], b[1] for tile n0; b[2], b[3] for tile n0+8.
template <int SST>
__device__ __forceinline__ void frag_b_nk(const bf16_t* s, int n0, int k0, int lane, unsigned (&b)[4]) {
    ldsm4(smem_addr(s + (n0 + (lane & 7) + ((lane >> 4) << 3)) * SST + k0 + (((lane >> 3) & 1) << 3)), b);
}
// B fragments of two n8 tiles (n0, n0+8) x k16 from smem stored [k][n] (e.g. V rows for P V).
template <int SST>
__device__ __forceinline__ void frag_b_kn(const bf16_t* s, int k0, int n0, int lane, unsigned (&b)[4]) {
    ldsm4t(smem_addr(s + (k0 + (lane & 7) + (((lane >> 3) & 1) << 3)) * SST + n0 + ((lane >> 4) << 3)), b);
}

// acc[16 x 8*NT] (per warp) += A(rows row0.., smem sA) * B^T where B rows are n (smem sB [n][k]),
// over k in [0, KD).
template <int KD, int NT, int SA, int SB>
__device__ __forceinline__ void gemm_nk(float (&acc)[NT][4], const bf16_t* sA, int row0, const bf16_t* sB, int lane) {
// Unrolling by 2 (not fully) keeps D = 256/512 free of register spills.
#pragma unroll 2
    for (int kk = 0; kk < KD / 16; ++kk) {
        unsigned a[4];
        frag_a<SA>(sA, row0, kk * 16, lane, a);
#pragma unroll
        for (int nn = 0; nn < NT / 2; ++nn) {
            unsigned b[4];
            frag_b_nk<SB>(sB, nn * 16, kk * 16, lane, b);
            mma(acc[2 * nn], a, b[0], b[1]);
            mma(acc[2 * nn + 1], a, b[2], b[3]);
        }
    }
}

// acc[16 x 8*NT] += P(registers, 16 x 8*KT as C-fragments, rounded to BF16) * B where B is
// smem [k][n] rows k in [0, 8*KT), cols [col0, col0 + 8*NT).
template <int KT, int NT, int SB>
__device__ __forceinline__ void gemm_pk(float (&acc)[NT][4], const float (&p)[KT][4], const bf16_t* sB, int col0,
                                        int lane) {
#pragma unroll
    for (int kk = 0; kk < KT / 2; ++kk) {
        unsigned a[4];
        a[0] = pack_bf16(p[2 * kk][0], p[2 * kk][1]);
        a[1] = pack_bf16(p[2 * kk][2], p[2 * kk][3]);
        a[2] = pack_bf16(p[2 * kk + 1][0], p[2 * kk + 1][1]);
        a[3] = pack_bf16(p[2 * kk + 1][2], p[2 * kk + 1][3]);
#pragma unroll
        for (int dn = 0; dn < NT / 2; ++dn) {
            unsigned b[4];
            frag_b_kn<SB>(sB, kk * 16, col0 + dn * 16, lane, b);
            mma(acc[2 * dn], a, b[0], b[1]);
            mma(acc[2 * dn + 1], a, b[2], b[3]);
        }
    }
}

template <int N>
__device__ __forceinline__ void zero(float (&x)[N][4]) {
#pragma unroll
    for (int i = 0; i < N; ++i) x[i][0] = x[i][1] = x[i][2] = x[i][3] = 0.0f;
}

// acc[16 x 8*NT] += A (smem rows row0.., [m][k]) * B (smem [k][n], cols col0..), k in [0, KD).
template <int KD, int NT, int SA, int SB>
__device__ __forceinline__ void gemm_kn(float (&acc)[NT][4], const bf16_t* sA, int row0, const bf16_t* sB, int col0,
                                        int lane) {
#pragma unroll 2
    for (int kk = 0; kk < KD / 16; ++kk) {
        unsigned a[4];
        frag_a<SA>(sA, row0, kk * 16, lane, a);
#pragma unroll
        for (int dn = 0; dn < NT / 2; ++dn) {
            unsigned b[4];
            frag_b_kn<SB>(sB, kk * 16, col0 + dn * 16, lane, b);
            mma(acc[2 * dn], a, b[0], b[1]);
            mma(acc[2 * dn + 1], a, b[2], b[3]);
        }
    }
}

// Stores a 16 x 8*NT C-fragment tile as BF16 into smem rows row0.. (stride SS).
template <int NT, int SS>
__device__ __forceinline__ void store_frag(bf16_t* s, int row0, int col0, const float (&x)[NT][4], int lane) {
    const int g = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        *(unsigned*)(s + (row0 + g) * SS + col0 + j * 8 + 2 * tig) = pack_bf16(x[j][0], x[j][1]);
        *(unsigned*)(s + (row0 + g + 8) * SS + col0 + j * 8 + 2 * tig) = pack_bf16(x[j][2], x[j][3]);
    }
}

// Row max over the 4 lanes of a quad (one C-fragment row).
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// ---------------------------------------------------------------------------------------
// Forward. Grid (ceil(S/64), Hq, B); 128*WC threads. Warp w owns query rows 16*(w%4).. of
// the 64-row tile and output columns [(w/4)*D/WC, +D/WC). With WC = 1 the warp computes all
// 64 key columns of S and keeps P in registers; with WC > 1 (D = 512, whose 64 x 512 FP32
// accumulator does not fit one warp) the WC warps of a row group each compute 64/WC key
// columns, exchange the row max and P (BF16) through shared memory, and each multiplies P by
// its column slice of V: no score is computed twice. NB = 2 double-buffers the K/V tiles;
// NB = 1 overlaps the V load with Q K^T and the next K load with softmax and P V.
template <int D, int WC, int NB>
__device__ __forceinline__ void fwd_impl(const bf16_t* __restrict__ Q, const bf16_t* __restrict__ K,
                                         const bf16_t* __restrict__ V, bf16_t* __restrict__ O,
                                         float* __restrict__ LSE, const int* __restrict__ doc_start,
                                         const float* __restrict__ sinks, int S, int Hq, int Hkv, int window,
                                         float scale) {
    constexpr int BM = 64, BN = 64, ST = D + 8, NT = 128 * WC, WCOL = D / WC, BNW = BN / WC, SP = BN + 8;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    bf16_t* sQ = (bf16_t*)smem_raw;
    bf16_t* sK = sQ + BM * ST;       // [NB][BN][ST]
    bf16_t* sV = sK + NB * BN * ST;  // [NB][BN][ST]
    bf16_t* sP = sV + NB * BN * ST;  // [BM][SP] (WC > 1)
    float* sM = (float*)(sP + (WC > 1 ? BM * SP : 0));  // [WC][BM] row max / row sum exchange

    const int qt = gridDim.x - 1 - blockIdx.x;  // heavy (late) query tiles first
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int hk = h / (Hq / Hkv);
    const int q0 = qt * BM;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int wr = warp & 3, wc = warp >> 2;
    const int* ds = doc_start + (i64)b * S;
    const int qlast = min(q0 + BM, S) - 1;
    const int lo_min = lower_bound(ds, q0, window);
    const int lo_max = lower_bound(ds, qlast, window);

    const bf16_t* gQ = Q + (((i64)b * Hq + h) * S + q0) * D;
    const bf16_t* gK = K + ((i64)b * Hkv + hk) * S * D;
    const bf16_t* gV = V + ((i64)b * Hkv + hk) * S * D;
    const int kt0 = lo_min / BN, kt1 = qlast / BN;

    load_tile<BM, D, ST, NT>(sQ, gQ, D, S - q0);
    load_tile<BN, D, ST, NT>(sK, gK + (i64)kt0 * BN * D, D, S - kt0 * BN);
    if (NB == 2) load_tile<BN, D, ST, NT>(sV, gV + (i64)kt0 * BN * D, D, S - kt0 * BN);
    cp_commit();

    const int lr0 = wr * 16 + g, lr1 = lr0 + 8;  // rows within the tile
    const int r0 = q0 + lr0, r1 = q0 + lr1;
    const int lo0 = r0 < S ? lower_bound(ds, r0, window) : BIG;
    const int lo1 = r1 < S ? lower_bound(ds, r1, window) : BIG;
    const float sl2 = scale * LOG2E;
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.0f, l1 = 0.0f;
    if (sinks != nullptr) {
        m0 = m1 = sinks[h] * LOG2E;
        l0 = l1 = (tig == 0 && wc == 0) ? 1.0f : 0.0f;
    }
    float acc[WCOL / 8][4];
    zero(acc);

    for (int kt = kt0; kt <= kt1; ++kt) {
        const int n0 = kt * BN;
        const int buf = NB == 2 ? ((kt - kt0) & 1) : 0;
        const bf16_t* cK = sK + buf * BN * ST;
        const bf16_t* cV = sV + buf * BN * ST;
        if (NB == 2) {
            if (kt < kt1) {
                load_tile<BN, D, ST, NT>(sK + (buf ^ 1) * BN * ST, gK + (i64)(n0 + BN) * D, D, S - n0 - BN);
                load_tile<BN, D, ST, NT>(sV + (buf ^ 1) * BN * ST, gV + (i64)(n0 + BN) * D, D, S - n0 - BN);
            }
        } else {
            load_tile<BN, D, ST, NT>(sV, gV + (i64)n0 * D, D, S - n0);
        }
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        float s[BNW / 8][4];
        zero(s);
        gemm_nk<D, BNW / 8, ST, ST>(s, sQ, wr * 16, cK + wc * BNW * ST, lane);
        if (NB == 1) {
            __syncthreads();
            if (kt < kt1) load_tile<BN, D, ST, NT>(sK, gK + (i64)(n0 + BN) * D, D, S - n0 - BN);
            cp_commit();
        }

        const bool full = (n0 + BN - 1 <= q0) && (n0 >= lo_max);
        float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
        for (int j = 0; j < BNW / 8; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = s[j][e] * sl2;
                if (!full) {
                    const int col = n0 + wc * BNW + j * 8 + 2 * tig + (e & 1);
                    const int row = e < 2 ? r0 : r1, lo = e < 2 ? lo0 : lo1;
                    if (col > row || col < lo) v = NEG_INF;
                }
                s[j][e] = v;
            }
            mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
            mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
        }
        mx0 = quad_max(mx0);
        mx1 = quad_max(mx1);
        if constexpr (WC > 1) {
            if (tig == 0) {
                sM[wc * BM + lr0] = mx0;
                sM[wc * BM + lr1] = mx1;
            }
            __syncthreads();
#pragma unroll
            for (int c = 0; c < WC; ++c) {
                mx0 = fmaxf(mx0, sM[c * BM + lr0]);
                mx1 = fmaxf(mx1, sM[c * BM + lr1]);
            }
        }
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float base0 = mn0 == NEG_INF ? 0.0f : mn0, base1 = mn1 == NEG_INF ? 0.0f : mn1;
        const float al0 = exp2f(m0 - base0), al1 = exp2f(m1 - base1);
        float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
        for (int j = 0; j < BNW / 8; ++j) {
            s[j][0] = exp2f(s[j][0] - base0);
            s[j][1] = exp2f(s[j][1] - base0);
            s[j][2] = exp2f(s[j][2] - base1);
            s[j][3] = exp2f(s[j][3] - base1);
            ps0 += s[j][0] + s[j][1];
            ps1 += s[j][2] + s[j][3];
        }
        l0 = l0 * al0 + ps0;
        l1 = l1 * al1 + ps1;
        m0 = mn0;
        m1 = mn1;
#pragma unroll
        for (int d = 0; d < WCOL / 8; ++d) {
            acc[d][0] *= al0;
            acc[d][1] *= al0;
            acc[d][2] *= al1;
            acc[d][3] *= al1;
        }
        if constexpr (WC > 1) store_frag<BNW / 8, SP>(sP, wr * 16, wc * BNW, s, lane);
        if (NB == 1) cp_wait<1>();
        if (NB == 1 || WC > 1) __syncthreads();
        if constexpr (WC == 1) {
            gemm_pk<BN / 8, WCOL / 8, ST>(acc, s, cV, 0, lane);
        } else {
            gemm_kn<BN, WCOL / 8, SP, ST>(acc, sP, wr * 16, cV, wc * WCOL, lane);
        }
        __syncthreads();
    }
    l0 = quad_sum(l0);
    l1 = quad_sum(l1);
    if constexpr (WC > 1) {
        if (tig == 0) {
            sM[wc * BM + lr0] = l0;
            sM[wc * BM + lr1] = l1;
        }
        __syncthreads();
        l0 = l1 = 0.0f;
#pragma unroll
        for (int c = 0; c < WC; ++c) {
            l0 += sM[c * BM + lr0];
            l1 += sM[c * BM + lr1];
        }
    }
    const float inv0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, inv1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    const i64 ostride = (i64)Hq * D;
    bf16_t* o0 = O + ((i64)b * S + r0) * ostride + h * D + wc * WCOL;
    bf16_t* o1 = o0 + 8 * ostride;
#pragma unroll
    for (int d = 0; d < WCOL / 8; ++d) {
        const int c = d * 8 + 2 * tig;
        if (r0 < S) *(unsigned*)(o0 + c) = pack_bf16(acc[d][0] * inv0, acc[d][1] * inv0);
        if (r1 < S) *(unsigned*)(o1 + c) = pack_bf16(acc[d][2] * inv1, acc[d][3] * inv1);
    }
    if (wc == 0 && tig == 0) {
        float* lse = LSE + ((i64)b * Hq + h) * S;
        if (r0 < S) lse[r0] = (m0 + __log2f(l0)) * LN2;
        if (r1 < S) lse[r1] = (m1 + __log2f(l1)) * LN2;
    }
}

// ---------------------------------------------------------------------------------------
// Backward preprocessing: Di[b,h,q] = sum_d dO * O (F32). One warp per (token, head).
template <int D>
__device__ __forceinline__ void dot_impl(const bf16_t* __restrict__ O, const bf16_t* __restrict__ dO,
                                         float* __restrict__ Di, i64 rows, int S, int Hq) {
    const i64 row = (i64)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const i64 t = row / Hq;
    const int h = (int)(row - t * Hq);
    const bf16_t* o = O + t * Hq * D + h * D;
    const bf16_t* d = dO + t * Hq * D + h * D;
    float acc = 0.0f;
    for (int c = lane * 8; c < D; c += 256) {
        const uint4 a = *(const uint4*)(o + c);
        const uint4 bb = *(const uint4*)(d + c);
        const unsigned av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {bb.x, bb.y, bb.z, bb.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc = fmaf(__uint_as_float(av[i] << 16), __uint_as_float(bv[i] << 16), acc);
            acc = fmaf(__uint_as_float(av[i] & 0xffff0000u), __uint_as_float(bv[i] & 0xffff0000u), acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        const i64 b = t / S;
        const int q = (int)(t - b * S);
        Di[(b * Hq + h) * S + q] = acc;
    }
}

// ---------------------------------------------------------------------------------------
// dQ. Grid (ceil(S/64), Hq, B); 128*WC threads. Warp w owns query rows 16*(w%4).. and dQ
// columns [(w/4)*D/WC, +D/WC); it recomputes P from the saved LSE and dS = P (dO V^T - Di)
// for BN/WC key columns (WC > 1: dS is exchanged through shared memory as BF16, the same
// rounding the register path applies), then dQ += scale * dS K.
template <int D, int WC, int BN, int NB>
__device__ __forceinline__ void dq_impl(const bf16_t* __restrict__ Q, const bf16_t* __restrict__ K,
                                        const bf16_t* __restrict__ V, const bf16_t* __restrict__ dO,
                                        const float* __restrict__ LSE, const float* __restrict__ Di,
                                        const int* __restrict__ doc_start, bf16_t* __restrict__ dQ, int S, int Hq,
                                        int Hkv, int window, float scale) {
    constexpr int BM = 64, ST = D + 8, NT = 128 * WC, WCOL = D / WC, BNW = BN / WC, SP = BN + 8;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    bf16_t* sQ = (bf16_t*)smem_raw;
    bf16_t* sdO = sQ + BM * ST;
    bf16_t* sK = sdO + BM * ST;      // [NB][BN][ST]
    bf16_t* sV = sK + NB * BN * ST;  // [NB][BN][ST]
    bf16_t* sdS = sV + NB * BN * ST; // [BM][SP] (WC > 1)

    const int qt = gridDim.x - 1 - blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int hk = h / (Hq / Hkv);
    const int q0 = qt * BM;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int wr = warp & 3, wc = warp >> 2;
    const int* ds = doc_start + (i64)b * S;
    const int qlast = min(q0 + BM, S) - 1;
    const int lo_min = lower_bound(ds, q0, window);
    const int lo_max = lower_bound(ds, qlast, window);
    const i64 ostride = (i64)Hq * D;

    const bf16_t* gK = K + ((i64)b * Hkv + hk) * S * D;
    const bf16_t* gV = V + ((i64)b * Hkv + hk) * S * D;
    load_tile<BM, D, ST, NT>(sQ, Q + (((i64)b * Hq + h) * S + q0) * D, D, S - q0);
    load_tile<BM, D, ST, NT>(sdO, dO + ((i64)b * S + q0) * ostride + h * D, ostride, S - q0);
    const int kt0 = lo_min / BN, kt1 = qlast / BN;
    load_tile<BN, D, ST, NT>(sK, gK + (i64)kt0 * BN * D, D, S - kt0 * BN);
    if (NB == 2) load_tile<BN, D, ST, NT>(sV, gV + (i64)kt0 * BN * D, D, S - kt0 * BN);
    cp_commit();

    const int r0 = q0 + wr * 16 + g, r1 = r0 + 8;
    const int lo0 = r0 < S ? lower_bound(ds, r0, window) : BIG;
    const int lo1 = r1 < S ? lower_bound(ds, r1, window) : BIG;
    const float* lse = LSE + ((i64)b * Hq + h) * S;
    const float* di = Di + ((i64)b * Hq + h) * S;
    const float lse0 = r0 < S ? lse[r0] * LOG2E : 0.0f, lse1 = r1 < S ? lse[r1] * LOG2E : 0.0f;
    const float di0 = r0 < S ? di[r0] : 0.0f, di1 = r1 < S ? di[r1] : 0.0f;
    const float sl2 = scale * LOG2E;
    float acc[WCOL / 8][4];
    zero(acc);

    for (int kt = kt0; kt <= kt1; ++kt) {
        const int n0 = kt * BN;
        const int buf = NB == 2 ? ((kt - kt0) & 1) : 0;
        const bf16_t* cK = sK + buf * BN * ST;
        const bf16_t* cV = sV + buf * BN * ST;
        if (NB == 2) {
            if (kt < kt1) {
                load_tile<BN, D, ST, NT>(sK + (buf ^ 1) * BN * ST, gK + (i64)(n0 + BN) * D, D, S - n0 - BN);
                load_tile<BN, D, ST, NT>(sV + (buf ^ 1) * BN * ST, gV + (i64)(n0 + BN) * D, D, S - n0 - BN);
            }
        } else {
            load_tile<BN, D, ST, NT>(sV, gV + (i64)n0 * D, D, S - n0);
        }
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        float s[BNW / 8][4];
        zero(s);
        gemm_nk<D, BNW / 8, ST, ST>(s, sQ, wr * 16, cK + wc * BNW * ST, lane);
        const bool full = (n0 + BN - 1 <= q0) && (n0 >= lo_max);
#pragma unroll
        for (int j = 0; j < BNW / 8; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = exp2f(s[j][e] * sl2 - (e < 2 ? lse0 : lse1));
                if (!full) {
                    const int col = n0 + wc * BNW + j * 8 + 2 * tig + (e & 1);
                    const int row = e < 2 ? r0 : r1, lo = e < 2 ? lo0 : lo1;
                    if (col > row || col < lo) v = 0.0f;
                }
                s[j][e] = v;
            }
        }
        if (NB == 1) {
            cp_wait<0>();
            __syncthreads();
        }
        float dp[BNW / 8][4];
        zero(dp);
        gemm_nk<D, BNW / 8, ST, ST>(dp, sdO, wr * 16, cV + wc * BNW * ST, lane);
#pragma unroll
        for (int j = 0; j < BNW / 8; ++j) {
            s[j][0] *= dp[j][0] - di0;
            s[j][1] *= dp[j][1] - di0;
            s[j][2] *= dp[j][2] - di1;
            s[j][3] *= dp[j][3] - di1;
        }
        if constexpr (WC == 1) {
            gemm_pk<BN / 8, WCOL / 8, ST>(acc, s, cK, 0, lane);
        } else {
            store_frag<BNW / 8, SP>(sdS, wr * 16, wc * BNW, s, lane);
            __syncthreads();
            gemm_kn<BN, WCOL / 8, SP, ST>(acc, sdS, wr * 16, cK, wc * WCOL, lane);
        }
        __syncthreads();
        if (NB == 1) {
            if (kt < kt1) load_tile<BN, D, ST, NT>(sK, gK + (i64)(n0 + BN) * D, D, S - n0 - BN);
            cp_commit();
        }
    }
    bf16_t* d0 = dQ + (((i64)b * Hq + h) * S + r0) * D + wc * WCOL;
    bf16_t* d1 = d0 + 8 * D;
#pragma unroll
    for (int d = 0; d < WCOL / 8; ++d) {
        const int c = d * 8 + 2 * tig;
        if (r0 < S) *(unsigned*)(d0 + c) = pack_bf16(acc[d][0] * scale, acc[d][1] * scale);
        if (r1 < S) *(unsigned*)(d1 + c) = pack_bf16(acc[d][2] * scale, acc[d][3] * scale);
    }
}

// Explicitly rounded arithmetic in the gradient epilogues, so "dK + dV" and "accumulate"
// are exactly the sums a caller would compute from separate F32 results (no FMA contraction).
template <typename TG>
__device__ __forceinline__ void store2(TG* p, float a, float b, bool accumulate);
template <>
__device__ __forceinline__ void store2<float>(float* p, float a, float b, bool accumulate) {
    float2 v = make_float2(a, b);
    if (accumulate) {
        const float2 o = *(const float2*)p;
        v.x = __fadd_rn(o.x, a);
        v.y = __fadd_rn(o.y, b);
    }
    *(float2*)p = v;
}
template <>
__device__ __forceinline__ void store2<bf16_t>(bf16_t* p, float a, float b, bool accumulate) {
    if (accumulate) {
        const unsigned o = *(const unsigned*)p;
        a = __fadd_rn(__uint_as_float(o << 16), a);
        b = __fadd_rn(__uint_as_float(o & 0xffff0000u), b);
    }
    *(unsigned*)p = pack_bf16(a, b);
}

// ---------------------------------------------------------------------------------------
// dK, dV. Grid (ceil(S/64), Hkv, B * D/DC); 128*WC threads. Warp w owns key rows
// 16*(w%4).. of the 64-row key tile and output columns [(w/4)*DC/WC, +DC/WC) of the CTA's
// DC-column chunk. The CTA loops over every query head of its KV head's group and every
// query tile that sees the key tile, so the GQA reduction happens in registers (no atomics,
// deterministic). With WC = 1 the warp keeps P^T and dS^T in registers; with WC > 1 the WC
// warps of a row group each compute BQ/WC query columns of S^T and dP^T and exchange P^T and
// dS^T (BF16, the same rounding as the register path) through shared memory, so D = 256
// needs no recomputation. NB = 2 double-buffers the Q/dO tiles.
// flags: 1 = accumulate into dK/dV (shared-KV consumers), 2 = dK and dV are one tensor
// (K == V, written once as dK + dV). With hsplit > 1 the query heads of a group are split
// over hsplit CTAs (grid z = B * D/DC * hsplit) that write partial sums to dK/dV + split *
// split_stride (an F32 workspace summed by dkv_reduce in a fixed order: still deterministic).
template <int D, int DC, int WC, int BQ, int NB, typename TG>
__device__ __forceinline__ void dkv_impl(const bf16_t* __restrict__ Q, const bf16_t* __restrict__ K,
                                         const bf16_t* __restrict__ V, const bf16_t* __restrict__ dO,
                                         const float* __restrict__ LSE, const float* __restrict__ Di,
                                         const int* __restrict__ doc_start, TG* dK, TG* dV, int S, int Hq, int Hkv,
                                         int window, float scale, int flags, int hsplit, i64 split_stride) {
    constexpr int BN = 64, ST = D + 8, NZ = D / DC, NT = 128 * WC, WCOL = DC / WC, BQW = BQ / WC, SP = BQ + 8;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    bf16_t* sK = (bf16_t*)smem_raw;
    bf16_t* sV = sK + BN * ST;
    bf16_t* sQ0 = sV + BN * ST;          // [NB][BQ][ST]
    bf16_t* sdO0 = sQ0 + NB * BQ * ST;   // [NB][BQ][ST]
    bf16_t* sP = sdO0 + NB * BQ * ST;    // [BN][SP] (WC > 1)
    bf16_t* sdS = sP + (WC > 1 ? BN * SP : 0);
    float* sL0 = (float*)(sdS + (WC > 1 ? BN * SP : 0));  // [NB][BQ] LSE * log2(e)
    float* sD0 = sL0 + NB * BQ;                            // [NB][BQ] Di
    int* sLo0 = (int*)(sD0 + NB * BQ);                     // [NB][BQ] lower bound of visible keys

    const int kt = blockIdx.x;  // early key tiles see the most queries: schedule them first
    const int hk = blockIdx.y;
    const int hs = blockIdx.z % hsplit, bz = blockIdx.z / hsplit;
    const int b = bz / NZ, z = bz - (bz / NZ) * NZ;
    const int G = Hq / Hkv, Gs = G / hsplit, h0 = hk * G + hs * Gs;
    dK += hs * split_stride;
    dV += hs * split_stride;
    const int n0 = kt * BN;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int wr = warp & 3, wc = warp >> 2;
    const int* ds = doc_start + (i64)b * S;
    const int klast = min(n0 + BN, S) - 1;
    const int qend = last_query(ds, klast, S, window);
    const int qt0 = n0 / BQ, nq = qend / BQ - qt0 + 1;
    const int total = Gs * nq;
    const i64 ostride = (i64)Hq * D;

    load_tile<BN, D, ST, NT>(sK, K + (((i64)b * Hkv + hk) * S + n0) * D, D, S - n0);
    load_tile<BN, D, ST, NT>(sV, V + (((i64)b * Hkv + hk) * S + n0) * D, D, S - n0);
    cp_commit();

    // Issues the loads of iteration `it` (query head, query tile) into buffer `buf`.
    auto issue = [&](int it, int buf) {
        const int h = h0 + it / nq;
        const int p0 = (qt0 + it % nq) * BQ;
        load_tile<BQ, D, ST, NT>(sQ0 + buf * BQ * ST, Q + (((i64)b * Hq + h) * S + p0) * D, D, S - p0);
        load_tile<BQ, D, ST, NT>(sdO0 + buf * BQ * ST, dO + ((i64)b * S + p0) * ostride + h * D, ostride, S - p0);
        const float* lse = LSE + ((i64)b * Hq + h) * S;
        const float* di = Di + ((i64)b * Hq + h) * S;
        for (int i = threadIdx.x; i < BQ; i += NT) {
            const int q = p0 + i;
            sL0[buf * BQ + i] = q < S ? lse[q] * LOG2E : 0.0f;
            sD0[buf * BQ + i] = q < S ? di[q] : 0.0f;
            sLo0[buf * BQ + i] = q < S ? lower_bound(ds, q, window) : BIG;
        }
    };

    const int k0 = n0 + wr * 16 + g, k1 = k0 + 8;
    const float sl2 = scale * LOG2E;
    float dk[WCOL / 8][4], dv[WCOL / 8][4];
    zero(dk);
    zero(dv);

    if (NB == 2) {
        issue(0, 0);
        cp_commit();
    }
    for (int it = 0; it < total; ++it) {
        const int buf = NB == 2 ? (it & 1) : 0;
        if (NB == 2) {
            if (it + 1 < total) issue(it + 1, buf ^ 1);
            cp_commit();
            cp_wait<1>();
        } else {
            issue(it, 0);
            cp_commit();
            cp_wait<0>();
        }
        __syncthreads();
        const bf16_t* sQ = sQ0 + buf * BQ * ST;
        const bf16_t* sdO = sdO0 + buf * BQ * ST;
        const float* sL = sL0 + buf * BQ;
        const float* sD = sD0 + buf * BQ;
        const int* sLo = sLo0 + buf * BQ;
        const int p0 = (qt0 + it % nq) * BQ;
        const bool full = (p0 >= n0 + BN - 1) && (sLo[BQ - 1] <= n0);
        // P^T (16 key rows x BQW query columns of this warp).
        float s[BQW / 8][4];
        zero(s);
        gemm_nk<D, BQW / 8, ST, ST>(s, sK, wr * 16, sQ + wc * BQW * ST, lane);
#pragma unroll
        for (int j = 0; j < BQW / 8; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int qi = wc * BQW + j * 8 + 2 * tig + (e & 1);
                float v = exp2f(s[j][e] * sl2 - sL[qi]);
                if (!full) {
                    const int q = p0 + qi, key = e < 2 ? k0 : k1;
                    if (key > q || key < sLo[qi]) v = 0.0f;
                }
                s[j][e] = v;
            }
        }
        float dp[BQW / 8][4];
        zero(dp);
        gemm_nk<D, BQW / 8, ST, ST>(dp, sV, wr * 16, sdO + wc * BQW * ST, lane);
        if constexpr (WC == 1) {
            gemm_pk<BQ / 8, WCOL / 8, ST>(dv, s, sdO, z * DC, lane);
#pragma unroll
            for (int j = 0; j < BQ / 8; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e) s[j][e] *= dp[j][e] - sD[j * 8 + 2 * tig + (e & 1)];
            }
            gemm_pk<BQ / 8, WCOL / 8, ST>(dk, s, sQ, z * DC, lane);
        } else {
            store_frag<BQW / 8, SP>(sP, wr * 16, wc * BQW, s, lane);
#pragma unroll
            for (int j = 0; j < BQW / 8; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e) s[j][e] *= dp[j][e] - sD[wc * BQW + j * 8 + 2 * tig + (e & 1)];
            }
            store_frag<BQW / 8, SP>(sdS, wr * 16, wc * BQW, s, lane);
            __syncthreads();
            gemm_kn<BQ, WCOL / 8, SP, ST>(dv, sP, wr * 16, sdO, z * DC + wc * WCOL, lane);
            gemm_kn<BQ, WCOL / 8, SP, ST>(dk, sdS, wr * 16, sQ, z * DC + wc * WCOL, lane);
        }
        __syncthreads();
    }
    const bool accumulate = flags & 1, same = flags & 2;
    TG* dk0 = dK + (((i64)b * Hkv + hk) * S + k0) * D + z * DC + wc * WCOL;
    TG* dv0 = dV + (((i64)b * Hkv + hk) * S + k0) * D + z * DC + wc * WCOL;
#pragma unroll
    for (int d = 0; d < WCOL / 8; ++d) {
        const int c = d * 8 + 2 * tig;
        const float a0 = __fmul_rn(dk[d][0], scale), a1 = __fmul_rn(dk[d][1], scale);
        const float a2 = __fmul_rn(dk[d][2], scale), a3 = __fmul_rn(dk[d][3], scale);
        if (same) {
            if (k0 < S) store2<TG>(dk0 + c, __fadd_rn(a0, dv[d][0]), __fadd_rn(a1, dv[d][1]), accumulate);
            if (k1 < S) store2<TG>(dk0 + 8 * D + c, __fadd_rn(a2, dv[d][2]), __fadd_rn(a3, dv[d][3]), accumulate);
        } else {
            if (k0 < S) {
                store2<TG>(dk0 + c, a0, a1, accumulate);
                store2<TG>(dv0 + c, dv[d][0], dv[d][1], accumulate);
            }
            if (k1 < S) {
                store2<TG>(dk0 + 8 * D + c, a2, a3, accumulate);
                store2<TG>(dv0 + 8 * D + c, dv[d][2], dv[d][3], accumulate);
            }
        }
    }
}

// Sums the hsplit F32 partials of dK and dV in split order and stores them like the dK/dV
// epilogue (flags as there). One thread per pair of elements.
template <typename TG>
__device__ __forceinline__ void dkv_reduce_impl(const float* __restrict__ wk, const float* __restrict__ wv, TG* dK,
                                                TG* dV, i64 n, int hsplit, int flags) {
    const i64 i = 2 * ((i64)blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    float2 a = *(const float2*)(wk + i), v = *(const float2*)(wv + i);
    for (int s = 1; s < hsplit; ++s) {
        const float2 x = *(const float2*)(wk + s * n + i), y = *(const float2*)(wv + s * n + i);
        a.x = __fadd_rn(a.x, x.x);
        a.y = __fadd_rn(a.y, x.y);
        v.x = __fadd_rn(v.x, y.x);
        v.y = __fadd_rn(v.y, y.y);
    }
    const bool accumulate = flags & 1;
    if (flags & 2) {
        store2<TG>(dK + i, __fadd_rn(a.x, v.x), __fadd_rn(a.y, v.y), accumulate);
    } else {
        store2<TG>(dK + i, a.x, a.y, accumulate);
        store2<TG>(dV + i, v.x, v.y, accumulate);
    }
}

// dsink[h] (+)= -sum_{b,q} exp(sink[h] - LSE[b,h,q]) * Di[b,h,q]. One block per head.
__device__ __forceinline__ void dsink_impl(const float* __restrict__ sinks, const float* __restrict__ LSE,
                                           const float* __restrict__ Di, float* __restrict__ dsink, int B, int S,
                                           int Hq, int accumulate) {
    __shared__ float scratch[32];
    const int h = blockIdx.x;
    const float z = sinks[h];
    float acc = 0.0f;
    for (int b = 0; b < B; ++b) {
        const float* lse = LSE + ((i64)b * Hq + h) * S;
        const float* di = Di + ((i64)b * Hq + h) * S;
        for (int q = threadIdx.x; q < S; q += blockDim.x) acc -= __expf(z - lse[q]) * di[q];
    }
    acc = block_sum(acc, scratch);
    if (threadIdx.x == 0) dsink[h] = accumulate ? dsink[h] + acc : acc;
}

}  // namespace fa
