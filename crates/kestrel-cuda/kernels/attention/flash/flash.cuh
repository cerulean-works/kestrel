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
#pragma unroll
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

// ---------------------------------------------------------------------------------------
// Forward. Grid (ceil(S/64), Hq, B * D/DO); 128 threads; each warp owns 16 query rows.
// The output columns are split into D/DO chunks (DO = D except D = 512, where S = QK^T is
// recomputed per 256-column half of O to keep the accumulator in registers).
template <int D, int DO>
__device__ __forceinline__ void fwd_impl(const bf16_t* __restrict__ Q, const bf16_t* __restrict__ K,
                                         const bf16_t* __restrict__ V, bf16_t* __restrict__ O,
                                         float* __restrict__ LSE, const int* __restrict__ doc_start,
                                         const float* __restrict__ sinks, int S, int Hq, int Hkv, int window,
                                         float scale) {
    constexpr int BM = 64, BN = 64, ST = D + 8, SV = DO + 8, NZ = D / DO;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    bf16_t* sQ = (bf16_t*)smem_raw;
    bf16_t* sK = sQ + BM * ST;
    bf16_t* sV = sK + BN * ST;

    const int qt = gridDim.x - 1 - blockIdx.x;  // heavy (late) query tiles first
    const int h = blockIdx.y;
    const int b = blockIdx.z / NZ, z = blockIdx.z - (blockIdx.z / NZ) * NZ;
    const int hk = h / (Hq / Hkv);
    const int q0 = qt * BM;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int* ds = doc_start + (i64)b * S;
    const int qlast = min(q0 + BM, S) - 1;
    const int lo_min = lower_bound(ds, q0, window);
    const int lo_max = lower_bound(ds, qlast, window);

    const bf16_t* gQ = Q + (((i64)b * Hq + h) * S + q0) * D;
    const bf16_t* gK = K + ((i64)b * Hkv + hk) * S * D;
    const bf16_t* gV = V + ((i64)b * Hkv + hk) * S * D + z * DO;
    const int kt0 = lo_min / BN, kt1 = qlast / BN;

    load_tile<BM, D, ST, 128>(sQ, gQ, D, S - q0);
    load_tile<BN, D, ST, 128>(sK, gK + (i64)kt0 * BN * D, D, S - kt0 * BN);
    cp_commit();

    const int r0 = q0 + warp * 16 + g, r1 = r0 + 8;
    const int lo0 = r0 < S ? lower_bound(ds, r0, window) : BIG;
    const int lo1 = r1 < S ? lower_bound(ds, r1, window) : BIG;
    const float sl2 = scale * LOG2E;
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.0f, l1 = 0.0f;
    if (sinks != nullptr) {
        m0 = m1 = sinks[h] * LOG2E;
        l0 = l1 = (tig == 0) ? 1.0f : 0.0f;
    }
    float acc[DO / 8][4];
    zero(acc);

    for (int kt = kt0; kt <= kt1; ++kt) {
        const int n0 = kt * BN;
        load_tile<BN, DO, SV, 128>(sV, gV + (i64)n0 * D, D, S - n0);
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        float s[BN / 8][4];
        zero(s);
        gemm_nk<D, BN / 8, ST, ST>(s, sQ, warp * 16, sK, lane);
        __syncthreads();
        if (kt < kt1) load_tile<BN, D, ST, 128>(sK, gK + (i64)(n0 + BN) * D, D, S - n0 - BN);
        cp_commit();

        const bool full = (n0 + BN - 1 <= q0) && (n0 >= lo_max);
        float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
        for (int j = 0; j < BN / 8; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = s[j][e] * sl2;
                if (!full) {
                    const int col = n0 + j * 8 + 2 * tig + (e & 1);
                    const int row = e < 2 ? r0 : r1, lo = e < 2 ? lo0 : lo1;
                    if (col > row || col < lo) v = NEG_INF;
                }
                s[j][e] = v;
            }
            mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
            mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float base0 = mn0 == NEG_INF ? 0.0f : mn0, base1 = mn1 == NEG_INF ? 0.0f : mn1;
        const float al0 = exp2f(m0 - base0), al1 = exp2f(m1 - base1);
        float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
        for (int j = 0; j < BN / 8; ++j) {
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
        for (int d = 0; d < DO / 8; ++d) {
            acc[d][0] *= al0;
            acc[d][1] *= al0;
            acc[d][2] *= al1;
            acc[d][3] *= al1;
        }
        cp_wait<1>();
        __syncthreads();
        gemm_pk<BN / 8, DO / 8, SV>(acc, s, sV, 0, lane);
        __syncthreads();
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, inv1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    const i64 ostride = (i64)Hq * D;
    bf16_t* o0 = O + ((i64)b * S + r0) * ostride + h * D + z * DO;
    bf16_t* o1 = o0 + 8 * ostride;
#pragma unroll
    for (int d = 0; d < DO / 8; ++d) {
        const int c = d * 8 + 2 * tig;
        if (r0 < S) *(unsigned*)(o0 + c) = pack_bf16(acc[d][0] * inv0, acc[d][1] * inv0);
        if (r1 < S) *(unsigned*)(o1 + c) = pack_bf16(acc[d][2] * inv1, acc[d][3] * inv1);
    }
    if (z == 0 && tig == 0) {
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
// dQ. Grid (ceil(S/64), Hq, B * D/DC); 128 threads; each warp owns 16 query rows and
// recomputes P from the saved LSE: dS = P (dO V^T - Di), dQ = scale * dS K.
template <int D, int DC, int BN>
__device__ __forceinline__ void dq_impl(const bf16_t* __restrict__ Q, const bf16_t* __restrict__ K,
                                        const bf16_t* __restrict__ V, const bf16_t* __restrict__ dO,
                                        const float* __restrict__ LSE, const float* __restrict__ Di,
                                        const int* __restrict__ doc_start, bf16_t* __restrict__ dQ, int S, int Hq,
                                        int Hkv, int window, float scale) {
    constexpr int BM = 64, ST = D + 8, NZ = D / DC;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    bf16_t* sQ = (bf16_t*)smem_raw;
    bf16_t* sdO = sQ + BM * ST;
    bf16_t* sK = sdO + BM * ST;
    bf16_t* sV = sK + BN * ST;

    const int qt = gridDim.x - 1 - blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z / NZ, z = blockIdx.z - (blockIdx.z / NZ) * NZ;
    const int hk = h / (Hq / Hkv);
    const int q0 = qt * BM;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int* ds = doc_start + (i64)b * S;
    const int qlast = min(q0 + BM, S) - 1;
    const int lo_min = lower_bound(ds, q0, window);
    const int lo_max = lower_bound(ds, qlast, window);
    const i64 ostride = (i64)Hq * D;

    const bf16_t* gK = K + ((i64)b * Hkv + hk) * S * D;
    const bf16_t* gV = V + ((i64)b * Hkv + hk) * S * D;
    load_tile<BM, D, ST, 128>(sQ, Q + (((i64)b * Hq + h) * S + q0) * D, D, S - q0);
    load_tile<BM, D, ST, 128>(sdO, dO + ((i64)b * S + q0) * ostride + h * D, ostride, S - q0);
    const int kt0 = lo_min / BN, kt1 = qlast / BN;
    load_tile<BN, D, ST, 128>(sK, gK + (i64)kt0 * BN * D, D, S - kt0 * BN);
    cp_commit();

    const int r0 = q0 + warp * 16 + g, r1 = r0 + 8;
    const int lo0 = r0 < S ? lower_bound(ds, r0, window) : BIG;
    const int lo1 = r1 < S ? lower_bound(ds, r1, window) : BIG;
    const float* lse = LSE + ((i64)b * Hq + h) * S;
    const float* di = Di + ((i64)b * Hq + h) * S;
    const float lse0 = r0 < S ? lse[r0] * LOG2E : 0.0f, lse1 = r1 < S ? lse[r1] * LOG2E : 0.0f;
    const float di0 = r0 < S ? di[r0] : 0.0f, di1 = r1 < S ? di[r1] : 0.0f;
    const float sl2 = scale * LOG2E;
    float acc[DC / 8][4];
    zero(acc);

    for (int kt = kt0; kt <= kt1; ++kt) {
        const int n0 = kt * BN;
        load_tile<BN, D, ST, 128>(sV, gV + (i64)n0 * D, D, S - n0);
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        float s[BN / 8][4];
        zero(s);
        gemm_nk<D, BN / 8, ST, ST>(s, sQ, warp * 16, sK, lane);
        const bool full = (n0 + BN - 1 <= q0) && (n0 >= lo_max);
#pragma unroll
        for (int j = 0; j < BN / 8; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = exp2f(s[j][e] * sl2 - (e < 2 ? lse0 : lse1));
                if (!full) {
                    const int col = n0 + j * 8 + 2 * tig + (e & 1);
                    const int row = e < 2 ? r0 : r1, lo = e < 2 ? lo0 : lo1;
                    if (col > row || col < lo) v = 0.0f;
                }
                s[j][e] = v;
            }
        }
        cp_wait<0>();
        __syncthreads();
        float dp[BN / 8][4];
        zero(dp);
        gemm_nk<D, BN / 8, ST, ST>(dp, sdO, warp * 16, sV, lane);
#pragma unroll
        for (int j = 0; j < BN / 8; ++j) {
            s[j][0] *= dp[j][0] - di0;
            s[j][1] *= dp[j][1] - di0;
            s[j][2] *= dp[j][2] - di1;
            s[j][3] *= dp[j][3] - di1;
        }
        gemm_pk<BN / 8, DC / 8, ST>(acc, s, sK, z * DC, lane);
        __syncthreads();
        if (kt < kt1) load_tile<BN, D, ST, 128>(sK, gK + (i64)(n0 + BN) * D, D, S - n0 - BN);
        cp_commit();
    }
    bf16_t* d0 = dQ + (((i64)b * Hq + h) * S + r0) * D + z * DC;
    bf16_t* d1 = d0 + 8 * D;
#pragma unroll
    for (int d = 0; d < DC / 8; ++d) {
        const int c = d * 8 + 2 * tig;
        if (r0 < S) *(unsigned*)(d0 + c) = pack_bf16(acc[d][0] * scale, acc[d][1] * scale);
        if (r1 < S) *(unsigned*)(d1 + c) = pack_bf16(acc[d][2] * scale, acc[d][3] * scale);
    }
}

template <typename TG>
__device__ __forceinline__ void store2(TG* p, float a, float b, bool accumulate);
template <>
__device__ __forceinline__ void store2<float>(float* p, float a, float b, bool accumulate) {
    float2 v = make_float2(a, b);
    if (accumulate) {
        const float2 o = *(const float2*)p;
        v.x = o.x + a;
        v.y = o.y + b;
    }
    *(float2*)p = v;
}
template <>
__device__ __forceinline__ void store2<bf16_t>(bf16_t* p, float a, float b, bool accumulate) {
    if (accumulate) {
        const unsigned o = *(const unsigned*)p;
        a = __uint_as_float(o << 16) + a;
        b = __uint_as_float(o & 0xffff0000u) + b;
    }
    *(unsigned*)p = pack_bf16(a, b);
}

// ---------------------------------------------------------------------------------------
// dK, dV. Grid (ceil(S/64), Hkv, B * D/DC); 128 threads; each warp owns 16 key rows and
// loops over every query head of its group and every query tile that sees the key tile,
// so the GQA reduction over the group happens in registers (no atomics, deterministic).
// flags: 1 = accumulate into dK/dV (shared-KV consumers), 2 = dK and dV are one tensor
// (K == V, written once as dK + dV).
template <int D, int DC, int BQ, typename TG>
__device__ __forceinline__ void dkv_impl(const bf16_t* __restrict__ Q, const bf16_t* __restrict__ K,
                                         const bf16_t* __restrict__ V, const bf16_t* __restrict__ dO,
                                         const float* __restrict__ LSE, const float* __restrict__ Di,
                                         const int* __restrict__ doc_start, TG* dK, TG* dV, int S, int Hq, int Hkv,
                                         int window, float scale, int flags) {
    constexpr int BN = 64, ST = D + 8, NZ = D / DC;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    bf16_t* sK = (bf16_t*)smem_raw;
    bf16_t* sV = sK + BN * ST;
    bf16_t* sQ = sV + BN * ST;
    bf16_t* sdO = sQ + BQ * ST;
    float* sL = (float*)(sdO + BQ * ST);  // LSE * log2(e)
    float* sD = sL + BQ;                  // Di
    int* sLo = (int*)(sD + BQ);           // lower bound of visible keys per query

    const int kt = gridDim.x - 1 - blockIdx.x;
    const int hk = blockIdx.y;
    const int b = blockIdx.z / NZ, z = blockIdx.z - (blockIdx.z / NZ) * NZ;
    const int G = Hq / Hkv;
    const int n0 = kt * BN;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int* ds = doc_start + (i64)b * S;
    const int klast = min(n0 + BN, S) - 1;
    const int qend = last_query(ds, klast, S, window);
    const int qt0 = n0 / BQ, qt1 = qend / BQ;
    const i64 ostride = (i64)Hq * D;

    load_tile<BN, D, ST, 128>(sK, K + (((i64)b * Hkv + hk) * S + n0) * D, D, S - n0);
    load_tile<BN, D, ST, 128>(sV, V + (((i64)b * Hkv + hk) * S + n0) * D, D, S - n0);
    cp_commit();

    const int k0 = n0 + warp * 16 + g, k1 = k0 + 8;
    const float sl2 = scale * LOG2E;
    float dk[DC / 8][4], dv[DC / 8][4];
    zero(dk);
    zero(dv);

    for (int hi = 0; hi < G; ++hi) {
        const int h = hk * G + hi;
        const bf16_t* gQ = Q + ((i64)b * Hq + h) * S * D;
        const bf16_t* gdO = dO + (i64)b * S * ostride + h * D;
        const float* lse = LSE + ((i64)b * Hq + h) * S;
        const float* di = Di + ((i64)b * Hq + h) * S;
        for (int qt = qt0; qt <= qt1; ++qt) {
            const int p0 = qt * BQ;
            load_tile<BQ, D, ST, 128>(sQ, gQ + (i64)p0 * D, D, S - p0);
            load_tile<BQ, D, ST, 128>(sdO, gdO + (i64)p0 * ostride, ostride, S - p0);
            cp_commit();
            for (int i = threadIdx.x; i < BQ; i += 128) {
                const int q = p0 + i;
                sL[i] = q < S ? lse[q] * LOG2E : 0.0f;
                sD[i] = q < S ? di[q] : 0.0f;
                sLo[i] = q < S ? lower_bound(ds, q, window) : BIG;
            }
            cp_wait<0>();
            __syncthreads();
            const bool full = (p0 >= n0 + BN - 1) && (sLo[BQ - 1] <= n0);
            float s[BQ / 8][4];
            zero(s);
            gemm_nk<D, BQ / 8, ST, ST>(s, sK, warp * 16, sQ, lane);
#pragma unroll
            for (int j = 0; j < BQ / 8; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int qi = j * 8 + 2 * tig + (e & 1);
                    float v = exp2f(s[j][e] * sl2 - sL[qi]);
                    if (!full) {
                        const int q = p0 + qi, key = e < 2 ? k0 : k1;
                        if (key > q || key < sLo[qi]) v = 0.0f;
                    }
                    s[j][e] = v;
                }
            }
            gemm_pk<BQ / 8, DC / 8, ST>(dv, s, sdO, z * DC, lane);
            float dp[BQ / 8][4];
            zero(dp);
            gemm_nk<D, BQ / 8, ST, ST>(dp, sV, warp * 16, sdO, lane);
#pragma unroll
            for (int j = 0; j < BQ / 8; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int qi = j * 8 + 2 * tig + (e & 1);
                    s[j][e] *= dp[j][e] - sD[qi];
                }
            }
            gemm_pk<BQ / 8, DC / 8, ST>(dk, s, sQ, z * DC, lane);
            __syncthreads();
        }
    }
    const bool accumulate = flags & 1, same = flags & 2;
    TG* dk0 = dK + (((i64)b * Hkv + hk) * S + k0) * D + z * DC;
    TG* dv0 = dV + (((i64)b * Hkv + hk) * S + k0) * D + z * DC;
#pragma unroll
    for (int d = 0; d < DC / 8; ++d) {
        const int c = d * 8 + 2 * tig;
        if (same) {
            if (k0 < S) store2<TG>(dk0 + c, dk[d][0] * scale + dv[d][0], dk[d][1] * scale + dv[d][1], accumulate);
            if (k1 < S)
                store2<TG>(dk0 + 8 * D + c, dk[d][2] * scale + dv[d][2], dk[d][3] * scale + dv[d][3], accumulate);
        } else {
            if (k0 < S) {
                store2<TG>(dk0 + c, dk[d][0] * scale, dk[d][1] * scale, accumulate);
                store2<TG>(dv0 + c, dv[d][0], dv[d][1], accumulate);
            }
            if (k1 < S) {
                store2<TG>(dk0 + 8 * D + c, dk[d][2] * scale, dk[d][3] * scale, accumulate);
                store2<TG>(dv0 + 8 * D + c, dv[d][2], dv[d][3], accumulate);
            }
        }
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
