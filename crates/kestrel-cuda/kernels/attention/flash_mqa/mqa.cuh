// Flash attention specialized for Gemma 4 MQA (one K/V head, Hq = 8, head dim 256 or 512),
// Hopper only (wgmma, sm_90a). Same mask, softmax and layouts as attention/flash:
//
//     query q of a batch row sees key k iff lo(q) <= k <= q,
//     lo(q) = max(doc_start[q], window > 0 ? q - window + 1 : 0)
//
// Q [B,8,S,D], K/V [B,1,S,D], O and dO [B*S, 8*D] BF16, LSE and Di [B,8,S] F32.
//
// MQA packing: the 8 query heads of one position share the key range and the mask, so a
// 64-row tile is 8 heads x 8 positions, row r = 8*head + pos (head-major). A thread of a
// wgmma accumulator holds rows 16w+g and 16w+g+8 (warp w, lane group g), i.e. heads 2w and
// 2w+1 of the same position g: one mask per thread row pair.
//
// Shared-memory tiles use the 128-byte swizzle of wgmma: a tile of R rows x 256 BF16 columns
// is 4 column blocks of R rows x 128 bytes; 16-byte chunk j of row r sits at chunk j ^ (r & 7).
// K-major operands (rows = M or N, columns = K) and MN-major operands (rows = K, columns =
// N) use the same image; only the descriptor differs.
//
// Head dim 512 runs as a 2-CTA cluster: CTA rank c owns columns [256c, 256c + 256) of Q, K, V,
// dO and of every output, computes partial scores over its half, and the two CTAs exchange the
// partials through distributed shared memory. Each SM then holds exactly the D = 256 working
// set, and no score is computed twice (a + b == b + a, so both CTAs get identical sums).
#pragma once
#include "common/kestrel.cuh"
#include "attention/flash_mqa/wgmma.cuh"

namespace mqa {
using namespace kst;
typedef unsigned long long u64;

constexpr int HQ = 8;     // query heads (one K/V head)
constexpr int DH = 256;   // columns per CTA
constexpr int BN = 64;    // keys per tile
constexpr int BR = 64;    // rows per warpgroup tile (8 heads x 8 positions)
constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2 = 0.6931471805599453f;
constexpr int BIG = 0x3fffffff;
#define MQA_NEG_INF (__int_as_float(0xff800000))

// ----- PTX helpers -----------------------------------------------------------------------

__device__ __forceinline__ unsigned smem_addr(const void* p) {
    unsigned r;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ void cp_async16(unsigned dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
// 4-byte async copy (scalars: LSE, Di, doc_start) so no thread stalls on a global load.
__device__ __forceinline__ void cp_async4(unsigned dst, const void* src, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 4 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
// Makes this thread's completed shared-memory writes (cp.async, st.shared) visible to the
// async proxy that wgmma reads through.
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ unsigned pack_bf16(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
// Named barrier over `n` threads (ids 1.. ; 0 is __syncthreads).
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) {
    asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}

__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
// Keeps the compiler from moving accumulator accesses across wgmma issue/wait.
template <int N>
__device__ __forceinline__ void fence_regs(float (&d)[N]) {
#pragma unroll
    for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
template <int N>
__device__ __forceinline__ void zero(float (&d)[N]) {
#pragma unroll
    for (int i = 0; i < N; ++i) d[i] = 0.0f;
}

// wgmma shared-memory descriptor, 128-byte swizzle. K-major: SBO = 1024 (next 8 rows), LBO
// unused. MN-major: LBO = distance between 64-element MN chunks (= column-block size),
// SBO = 1024 (next 8 K rows).
__device__ __forceinline__ u64 desc(unsigned saddr, unsigned lbo, unsigned sbo) {
    return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)(lbo >> 4) << 16) | ((u64)(sbo >> 4) << 32) | (1ull << 62);
}

// ----- cluster (head dim 512) ------------------------------------------------------------

__device__ __forceinline__ unsigned cluster_rank() {
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}
// Address of the same shared-memory location in CTA `rank` of the cluster.
__device__ __forceinline__ unsigned peer_addr(unsigned addr, unsigned rank) {
    unsigned r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
    return r;
}
__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void st_cluster_v4(unsigned addr, float a, float b, float c, float d) {
    asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "f"(a), "f"(b), "f"(c), "f"(d)
                 : "memory");
}

// mbarrier helpers (exchange signalling between the two CTAs of a cluster).
__device__ __forceinline__ void mbar_init(unsigned addr, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(addr), "r"(count) : "memory");
}
// Arrives on the barrier at cluster address `addr` (local or peer) with release semantics at
// cluster scope, ordering this thread's earlier st.shared::cluster before it.
__device__ __forceinline__ void mbar_arrive_cluster(unsigned addr) {
    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\n" ::"r"(addr) : "memory");
}
// Waits trap after ~2^32 cycles (> 1 s) instead of hanging: a synchronization bug becomes a
// launch error, not a Run that sits until its time limit.
__device__ __noinline__ void mbar_timeout() { __trap(); }
__device__ __forceinline__ bool mbar_try_cluster(unsigned addr, unsigned parity) {
    unsigned ok;
    asm volatile(
        "{\n.reg .pred p;\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
        "selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(ok)
        : "r"(addr), "r"(parity)
        : "memory");
    return ok != 0;
}
__device__ __forceinline__ void mbar_wait_cluster(unsigned addr, unsigned parity) {
    if (mbar_try_cluster(addr, parity)) return;
    const long long t0 = clock64();
    while (!mbar_try_cluster(addr, parity)) {
        if (clock64() - t0 > (1ll << 32)) mbar_timeout();
    }
}

// CTA-scope mbarrier wait / arrive, cp.async completion arrive, register reallocation.
__device__ __forceinline__ bool mbar_try(unsigned addr, unsigned parity) {
    unsigned ok;
    asm volatile(
        "{\n.reg .pred p;\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
        "selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(ok)
        : "r"(addr), "r"(parity)
        : "memory");
    return ok != 0;
}
__device__ __forceinline__ void mbar_wait(unsigned addr, unsigned parity) {
    if (mbar_try(addr, parity)) return;
    const long long t0 = clock64();
    while (!mbar_try(addr, parity)) {
        if (clock64() - t0 > (1ll << 32)) mbar_timeout();
    }
}
__device__ __forceinline__ void mbar_arrive(unsigned addr) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(addr) : "memory");
}
// Arrives on `addr` once all of this thread's earlier cp.async copies have landed (the
// barrier's count includes this arrival: .noinc).
__device__ __forceinline__ void cp_async_arrive(unsigned addr) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(addr) : "memory");
}
template <int N>
__device__ __forceinline__ void reg_alloc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(N));
}
template <int N>
__device__ __forceinline__ void reg_dealloc() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(N));
}

// Explicitly rounded gradient stores (as attention/flash): with `accumulate` the result is
// old + new, exactly the sum a caller would form from separate F32 results.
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

// Fragment-order exchange buffers: values 4j..4j+3 of thread t at byte 2048 j + 16 t of a
// 16 KiB region (conflict-free float4 accesses; the reader is the thread with the same
// fragment position).
__device__ __forceinline__ unsigned xoff(int j, int t) { return j * 2048 + t * 16; }

// Sends this warpgroup's 64 x 64 partial (32 values per thread) to the same region of the peer
// CTA and signals the peer's `full` barrier.
__device__ __forceinline__ void send_partial(const float (&s)[32], unsigned region, unsigned full, unsigned peer,
                                             int t) {
    const unsigned r = peer_addr(region, peer);
#pragma unroll
    for (int j = 0; j < 8; ++j) st_cluster_v4(r + xoff(j, t), s[4 * j], s[4 * j + 1], s[4 * j + 2], s[4 * j + 3]);
    mbar_arrive_cluster(peer_addr(full, peer));
}
__device__ __forceinline__ void add_partial(float (&s)[32], const unsigned char* region, int t) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float4 v = *(const float4*)(region + xoff(j, t));
        s[4 * j] += v.x;
        s[4 * j + 1] += v.y;
        s[4 * j + 2] += v.z;
        s[4 * j + 3] += v.w;
    }
}

// ----- masks -------------------------------------------------------------------------------

__device__ __forceinline__ int lower_bound(const int* ds, int q, int window) {
    const int d = ds[q];
    return window > 0 ? max(d, q - window + 1) : d;
}
// Last query of the row that sees key k (doc_start non-decreasing; window; < S).
__device__ __forceinline__ int last_query(const int* ds, int k, int S, int window) {
    int lo = k, hi = S;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (ds[mid] > k) hi = mid; else lo = mid;
    }
    return window > 0 ? min(lo, k + window - 1) : lo;
}

// ----- loads -------------------------------------------------------------------------------

// Loads R rows x 256 BF16 columns into the swizzled image at `sbase` with NT threads (thread
// index `tid`). `row(r)` returns the global address of the row's first column, or nullptr to
// zero-fill it.
template <int R, int NT, typename F>
__device__ __forceinline__ void load_tile(unsigned sbase, int tid, const bf16_t* any, F row) {
#pragma unroll 4
    for (int i = tid; i < R * 32; i += NT) {
        const int r = i >> 5, c = i & 31;
        const bf16_t* g = row(r);
        const unsigned dst = sbase + (c >> 3) * (R * 128) + r * 128 + (((c & 7) ^ (r & 7)) << 4);
        cp_async16(dst, g != nullptr ? g + c * 8 : any, g != nullptr);
    }
}

// Converts a 64 x 64 F32 accumulator (m64n64 C fragments, 32 per thread) into the four
// k16 A fragments of the following RS wgmma, rounding to BF16.
__device__ __forceinline__ void to_afrag(const float (&s)[32], unsigned (&a)[4][4]) {
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        a[kk][0] = pack_bf16(s[8 * kk + 0], s[8 * kk + 1]);
        a[kk][1] = pack_bf16(s[8 * kk + 2], s[8 * kk + 3]);
        a[kk][2] = pack_bf16(s[8 * kk + 4], s[8 * kk + 5]);
        a[kk][3] = pack_bf16(s[8 * kk + 6], s[8 * kk + 7]);
    }
}

// acc[64 x 64] = A[64 x 256] * B[64 x 256]^T, both K-major swizzled images with RA / RB rows
// per column block (A rows start at aoff bytes inside each block).
template <int RA, int RB>
__device__ __forceinline__ void gemm_qk(float (&acc)[32], unsigned sa, unsigned sb) {
    wg_fence();
#pragma unroll
    for (int cb = 0; cb < 4; ++cb) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wg::SS<64, 0, 0>::run(acc, desc(sa + cb * RA * 128 + kk * 32, 16, 1024),
                                  desc(sb + cb * RB * 128 + kk * 32, 16, 1024), (cb | kk) != 0);
        }
    }
    wg_commit();
}

// acc[64 x 256] += P[64 x 64] (A fragments) * B[64 x 256], B an MN-major image of 64 rows.
__device__ __forceinline__ void gemm_pv(float (&acc)[128], const unsigned (&a)[4][4], unsigned sb) {
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wg::RS<256, 1>::run(acc, a[kk], desc(sb + kk * 2048, 64 * 128, 1024), 1);
    wg_commit();
}

// ----- forward -------------------------------------------------------------------------------
// Grid (CL * ceil(S/16), B); 256 threads = 2 warpgroups x 64 rows (8 heads x 8 positions);
// the CTA covers positions [16 t, 16 t + 16). K/V tiles of 64 keys start at the first key the
// CTA's first position sees and are double-buffered (cp.async). CL = 2: cluster rank c owns
// columns [256c, 256c + 256) and swaps partial scores with its peer.
template <int CL, int dbg>
__device__ __forceinline__ void fwd_impl(const bf16_t* __restrict__ Q, const bf16_t* __restrict__ K,
                                         const bf16_t* __restrict__ V, bf16_t* __restrict__ O,
                                         float* __restrict__ LSE, const int* __restrict__ doc_start, int S,
                                         int window, float scale) {
    constexpr int D = DH * CL, NT = 256;
    constexpr unsigned QB = 128 * 256 * 2, KB = BN * 256 * 2;  // bytes of the Q and K (V) images
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    const unsigned sbase = (smem_addr(smem_raw) + 1023) & ~1023u;
    const unsigned sQ = sbase, sK = sQ + QB, sV = sK + 2 * KB;
    // CL = 2: peer partial scores [2 wg][64 rows][64 keys] F32 (fragment order) + 2 mbarriers per wg.
    const unsigned sX = sV + 2 * KB;
    const unsigned sBar = sX + (CL > 1 ? 2 * 64 * 64 * 4 : 0);

    const int tid = threadIdx.x, wgi = tid >> 7, t = tid & 127, warp = t >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const unsigned rank = CL > 1 ? cluster_rank() : 0;
    const int pt = gridDim.x / CL - 1 - blockIdx.x / CL;  // heavy (late) tiles first
    const int b = blockIdx.y;
    const int q0 = pt * 16;
    const int* ds = doc_start + (i64)b * S;
    const int qlast = min(q0 + 15, S - 1);
    const int kstart = lower_bound(ds, q0, window);
    const int ntile = (qlast - kstart) / BN + 1;
    const int lo_last = lower_bound(ds, qlast, window);
    const int col0 = rank * DH;

    const bf16_t* gK = K + (i64)b * S * D + col0;
    const bf16_t* gV = V + (i64)b * S * D + col0;
    auto load_k = [&](int it) {
        const int n0 = kstart + it * BN;
        load_tile<BN, NT>(sK + (it & 1) * KB, tid, gK,
                          [&](int r) { return n0 + r < S ? gK + (i64)(n0 + r) * D : nullptr; });
    };
    auto load_v = [&](int it) {
        const int n0 = kstart + it * BN;
        load_tile<BN, NT>(sV + (it & 1) * KB, tid, gV,
                          [&](int r) { return n0 + r < S ? gV + (i64)(n0 + r) * D : nullptr; });
    };
    load_tile<128, NT>(sQ, tid, Q, [&](int r) {
        const int pos = q0 + 8 * (r >> 6) + (r & 7), h = (r >> 3) & 7;
        return pos < S ? Q + (((i64)b * HQ + h) * S + pos) * D + col0 : nullptr;
    });
    load_k(0);
    cp_commit();

    if constexpr (CL > 1) {
        if (tid == 0) {
            mbar_init(sBar + 0, 128);   // wg 0: peer partial arrived
            mbar_init(sBar + 8, 128);   // wg 1
            mbar_init(sBar + 16, 128);  // wg 0: peer consumed my partial (buffer free)
            mbar_init(sBar + 24, 128);  // wg 1
            asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        }
        cluster_sync();
    }

    const int pos = q0 + 8 * wgi + g;
    const int lo = pos < S ? lower_bound(ds, pos, window) : BIG;
    const float sl2 = scale * LOG2E;
    float m0 = MQA_NEG_INF, m1 = MQA_NEG_INF, l0 = 0.0f, l1 = 0.0f;
    float o[128];
    zero(o);
    float s[32];
    unsigned a[4][4];  // P of the previous tile (A fragments), consumed by the in-flight P V

    // Software pipeline: iteration it computes S = Q K_it while P_{it-1} V_{it-1} runs, then the
    // softmax of S overlaps the tail of that GEMM. Stage it & 1 of K holds K_it; V_it lands in
    // stage it & 1 of V during iteration it (its previous tenant V_{it-2} finished in it - 1).
    for (int it = 0; it < ntile; ++it) {
        const int n0 = kstart + it * BN;
        cp_wait<0>();  // K_it and V_{it-1}
        fence_async();
        __syncthreads();
        if constexpr (!(dbg & 2)) {
            if (it + 1 < ntile) load_k(it + 1);
            load_v(it);
        } else {
            if (it == 0) load_v(0);
        }
        cp_commit();

        fence_regs(s);
        fence_regs(o);
        if constexpr (!(dbg & 1)) {
            gemm_qk<128, BN>(s, sQ + wgi * 64 * 128, sK + (it & 1) * KB);
            if (it > 0) {
                gemm_pv(o, a, sV + ((it - 1) & 1) * KB);
                wg_wait<1>();
            } else {
                wg_wait<0>();
            }
        } else {
            zero(s);
        }
        fence_regs(s);
        if constexpr (CL > 1 && !(dbg & 8)) {
            const unsigned region = sX + wgi * 16384;
            const unsigned full = sBar + wgi * 8, empty = sBar + 16 + wgi * 8;
            mbar_wait_cluster(empty, (it & 1) ^ 1);  // the peer consumed my previous partial
            send_partial(s, region, full, rank ^ 1, t);
            mbar_wait_cluster(full, it & 1);
            add_partial(s, smem_raw + (region - smem_addr(smem_raw)), t);
            mbar_arrive_cluster(peer_addr(empty, rank ^ 1));
        }
        float al0 = 1.0f, al1 = 1.0f;
        if constexpr (!(dbg & 4)) {
        const bool full_tile = (n0 + BN - 1 <= q0) && (n0 >= lo_last);
        float mx0 = MQA_NEG_INF, mx1 = MQA_NEG_INF;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = s[4 * j + e] * sl2;
                if (!full_tile) {
                    const int key = n0 + 8 * j + 2 * tig + (e & 1);
                    if (key > pos || key < lo) v = MQA_NEG_INF;
                }
                s[4 * j + e] = v;
            }
            mx0 = fmaxf(mx0, fmaxf(s[4 * j], s[4 * j + 1]));
            mx1 = fmaxf(mx1, fmaxf(s[4 * j + 2], s[4 * j + 3]));
        }
        mx0 = quad_max(mx0);
        mx1 = quad_max(mx1);
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float base0 = mn0 == MQA_NEG_INF ? 0.0f : mn0, base1 = mn1 == MQA_NEG_INF ? 0.0f : mn1;
        al0 = exp2f(m0 - base0);
        al1 = exp2f(m1 - base1);
        float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s[4 * j] = exp2f(s[4 * j] - base0);
            s[4 * j + 1] = exp2f(s[4 * j + 1] - base0);
            s[4 * j + 2] = exp2f(s[4 * j + 2] - base1);
            s[4 * j + 3] = exp2f(s[4 * j + 3] - base1);
            ps0 += s[4 * j] + s[4 * j + 1];
            ps1 += s[4 * j + 2] + s[4 * j + 3];
        }
        l0 = l0 * al0 + ps0;
        l1 = l1 * al1 + ps1;
        m0 = mn0;
        m1 = mn1;
        }
        if constexpr (!(dbg & 1)) wg_wait<0>();  // P_{it-1} V_{it-1} done: O and a are free
        fence_regs(o);
        to_afrag(s, a);
        // O is rescaled only when some row's running max moved (warp-uniform branch).
        if (__any_sync(0xffffffffu, al0 != 1.0f || al1 != 1.0f)) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                o[4 * j] *= al0;
                o[4 * j + 1] *= al0;
                o[4 * j + 2] *= al1;
                o[4 * j + 3] *= al1;
            }
        }
    }
    // Epilogue: the last tile's P V.
    cp_wait<0>();
    fence_async();
    __syncthreads();
    fence_regs(o);
    if constexpr (!(dbg & 1)) {
        wg_fence();
        gemm_pv(o, a, sV + ((ntile - 1) & 1) * KB);
        wg_wait<0>();
    }
    fence_regs(o);
    l0 = quad_sum(l0);
    l1 = quad_sum(l1);
    const float inv0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, inv1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    const int h0 = 2 * warp, h1 = h0 + 1;
    if (pos < S) {
        bf16_t* o0 = O + (((i64)b * S + pos) * HQ + h0) * D + col0;
        bf16_t* o1 = o0 + D;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int c = 8 * j + 2 * tig;
            *(unsigned*)(o0 + c) = pack_bf16(o[4 * j] * inv0, o[4 * j + 1] * inv0);
            *(unsigned*)(o1 + c) = pack_bf16(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);
        }
        if (tig == 0 && rank == 0) {
            LSE[((i64)b * HQ + h0) * S + pos] = (m0 + __log2f(l0)) * LN2;
            LSE[((i64)b * HQ + h1) * S + pos] = (m1 + __log2f(l1)) * LN2;
        }
    }
    if constexpr (CL > 1) cluster_sync();  // the peer may still write into this CTA's buffers
}

// ----- forward, warp-specialized ------------------------------------------------------------
// 384 threads: warpgroup 0 is the producer (cp.async into a K ring of NK and a V ring of NV slots,
// completion signalled through mbarriers), warpgroups 1 and 2 consume 64 rows each with the
// same software pipeline as fwd_impl (S = Q K_it overlaps P_{it-1} V_{it-1}) but without any
// CTA-wide barrier, so the two consumers drift apart and the producer runs ahead by up to
// a few tiles (order K0, then K_{i+1}, V_i). Same grid, tiles, masks and arithmetic as fwd_impl (results are bitwise equal).
constexpr int WS_THREADS = 384, WS_PRODUCER_REGS = 40, WS_CONSUMER_REGS = 232;
// K / V ring slots (shared memory: 1024 + 64K Q + (NK + NV) x 32K + CL 2: 32K exchange + 256
// <= 227 KiB): D = 256: 3 K + 2 V slots; D = 512: 2 + 2.
template <int CL>
__device__ constexpr int ws_kslots() { return CL > 1 ? 2 : 3; }

template <int CL, int dbg>
__device__ __forceinline__ void fwd_ws_impl(const bf16_t* __restrict__ Q, const bf16_t* __restrict__ K,
                                            const bf16_t* __restrict__ V, bf16_t* __restrict__ O,
                                            float* __restrict__ LSE, const int* __restrict__ doc_start, int S,
                                            int window, float scale) {
    constexpr int D = DH * CL, NK = ws_kslots<CL>(), NV = 2;
    constexpr unsigned QB = 128 * 256 * 2, KB = BN * 256 * 2;
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    const unsigned sbase = (smem_addr(smem_raw) + 1023) & ~1023u;
    const unsigned sQ = sbase, sK = sQ + QB, sV = sK + NK * KB;
    const unsigned sX = sV + NV * KB;
    // Barriers: Q full, K full[NK], K empty[NK], V full[NV], V empty[NV]; CL = 2: exchange
    // full[2] and empty[2] (per consumer warpgroup).
    const unsigned sBar = sX + (CL > 1 ? 2 * 64 * 64 * 4 : 0);
    const unsigned bQ = sBar, bKF = bQ + 8, bKE = bKF + 8 * NK, bVF = bKE + 8 * NK, bVE = bVF + 8 * NV;
    const unsigned bX = bVE + 8 * NV;

    const int tid = threadIdx.x, wg = tid >> 7, t = tid & 127;
    const unsigned rank = CL > 1 ? cluster_rank() : 0;
    const int pt = gridDim.x / CL - 1 - blockIdx.x / CL;  // heavy (late) tiles first
    const int b = blockIdx.y;
    const int q0 = pt * 16;
    const int* ds = doc_start + (i64)b * S;
    const int qlast = min(q0 + 15, S - 1);
    const int kstart = lower_bound(ds, q0, window);
    const int ntile = (qlast - kstart) / BN + 1;
    const int lo_last = lower_bound(ds, qlast, window);
    const int col0 = rank * DH;

    if (tid == 0) {
        mbar_init(bQ, 128);
        for (int i = 0; i < NK; ++i) {
            mbar_init(bKF + 8 * i, 128);  // producer threads (cp.async arrivals)
            mbar_init(bKE + 8 * i, 8);    // consumer warps
        }
        for (int i = 0; i < NV; ++i) {
            mbar_init(bVF + 8 * i, 128);
            mbar_init(bVE + 8 * i, 8);
        }
        if constexpr (CL > 1) {
            mbar_init(bX + 0, 128);   // consumer 0: peer partial arrived
            mbar_init(bX + 8, 128);   // consumer 1
            mbar_init(bX + 16, 128);  // consumer 0: peer consumed my partial
            mbar_init(bX + 24, 128);  // consumer 1
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if constexpr (CL > 1) {
        cluster_sync();
    } else {
        __syncthreads();
    }

    if (wg == 0) {
        // ---- producer ----
        reg_dealloc<WS_PRODUCER_REGS>();
        const bf16_t* gK = K + (i64)b * S * D + col0;
        const bf16_t* gV = V + (i64)b * S * D + col0;
        load_tile<128, 128>(sQ, t, Q, [&](int r) {
            const int pos = q0 + 8 * (r >> 6) + (r & 7), h = (r >> 3) & 7;
            return pos < S ? Q + (((i64)b * HQ + h) * S + pos) * D + col0 : nullptr;
        });
        cp_async_arrive(bQ);
        // dbg & 2: only the first tiles are loaded; later ones just turn the barriers over.
        const int nload = (dbg & 2) ? min(ntile, 2) : ntile;
        auto put_k = [&](int it) {
            const int slot = it % NK, n = it / NK, n0 = kstart + it * BN;
            mbar_wait(bKE + 8 * slot, (n & 1) ^ 1);
            if (it < nload) {
                load_tile<BN, 128>(sK + slot * KB, t, gK,
                                   [&](int r) { return n0 + r < S ? gK + (i64)(n0 + r) * D : nullptr; });
                cp_async_arrive(bKF + 8 * slot);
            } else {
                mbar_arrive(bKF + 8 * slot);
            }
        };
        auto put_v = [&](int it) {
            const int slot = it % NV, n = it / NV, n0 = kstart + it * BN;
            mbar_wait(bVE + 8 * slot, (n & 1) ^ 1);
            if (it < nload) {
                load_tile<BN, 128>(sV + slot * KB, t, gV,
                                   [&](int r) { return n0 + r < S ? gV + (i64)(n0 + r) * D : nullptr; });
                cp_async_arrive(bVF + 8 * slot);
            } else {
                mbar_arrive(bVF + 8 * slot);
            }
        };
        put_k(0);
        for (int it = 0; it < ntile; ++it) {
            if (it + 1 < ntile) put_k(it + 1);
            put_v(it);
        }
        cp_wait<0>();
    } else {
        // ---- consumers ----
        reg_alloc<WS_CONSUMER_REGS>();
        const int c = wg - 1, warp = t >> 5, lane = tid & 31;
        const int g = lane >> 2, tig = lane & 3;
        const int pos = q0 + 8 * c + g;
        const int lo = pos < S ? lower_bound(ds, pos, window) : BIG;
        const float sl2 = scale * LOG2E;
        float m0 = MQA_NEG_INF, m1 = MQA_NEG_INF, l0 = 0.0f, l1 = 0.0f;
        float o[128];
        zero(o);
        float s[32];
        unsigned a[4][4];

        mbar_wait(bQ, 0);
        for (int it = 0; it < ntile; ++it) {
            const int slot = it % NK, n = it / NK, n0 = kstart + it * BN;
            const int pslot = (it + NV - 1) % NV, pn = (it - 1) / NV;
            mbar_wait(bKF + 8 * slot, n & 1);
            if (it > 0) mbar_wait(bVF + 8 * pslot, pn & 1);
            fence_async();
            fence_regs(s);
            fence_regs(o);
            if constexpr (!(dbg & 1)) {
                gemm_qk<128, BN>(s, sQ + c * 64 * 128, sK + slot * KB);
                if (it > 0) {
                    gemm_pv(o, a, sV + pslot * KB);
                    wg_wait<1>();
                } else {
                    wg_wait<0>();
                }
            } else {
                zero(s);
            }
            fence_regs(s);
            __syncwarp();
            if (lane == 0) mbar_arrive(bKE + 8 * slot);  // K slot free
            if constexpr (CL > 1 && !(dbg & 8)) {
                const unsigned region = sX + c * 16384;
                const unsigned full = bX + c * 8, empty = bX + 16 + c * 8;
                mbar_wait_cluster(empty, (it & 1) ^ 1);  // the peer consumed my previous partial
                send_partial(s, region, full, rank ^ 1, t);
                mbar_wait_cluster(full, it & 1);
                add_partial(s, smem_raw + (region - smem_addr(smem_raw)), t);
                mbar_arrive_cluster(peer_addr(empty, rank ^ 1));
            }
            float al0 = 1.0f, al1 = 1.0f;
            if constexpr (!(dbg & 4)) {
                const bool full_tile = (n0 + BN - 1 <= q0) && (n0 >= lo_last);
                float mx0 = MQA_NEG_INF, mx1 = MQA_NEG_INF;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        float v = s[4 * j + e] * sl2;
                        if (!full_tile) {
                            const int key = n0 + 8 * j + 2 * tig + (e & 1);
                            if (key > pos || key < lo) v = MQA_NEG_INF;
                        }
                        s[4 * j + e] = v;
                    }
                    mx0 = fmaxf(mx0, fmaxf(s[4 * j], s[4 * j + 1]));
                    mx1 = fmaxf(mx1, fmaxf(s[4 * j + 2], s[4 * j + 3]));
                }
                mx0 = quad_max(mx0);
                mx1 = quad_max(mx1);
                const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
                const float base0 = mn0 == MQA_NEG_INF ? 0.0f : mn0, base1 = mn1 == MQA_NEG_INF ? 0.0f : mn1;
                al0 = exp2f(m0 - base0);
                al1 = exp2f(m1 - base1);
                float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s[4 * j] = exp2f(s[4 * j] - base0);
                    s[4 * j + 1] = exp2f(s[4 * j + 1] - base0);
                    s[4 * j + 2] = exp2f(s[4 * j + 2] - base1);
                    s[4 * j + 3] = exp2f(s[4 * j + 3] - base1);
                    ps0 += s[4 * j] + s[4 * j + 1];
                    ps1 += s[4 * j + 2] + s[4 * j + 3];
                }
                l0 = l0 * al0 + ps0;
                l1 = l1 * al1 + ps1;
                m0 = mn0;
                m1 = mn1;
            }
            if constexpr (!(dbg & 1)) wg_wait<0>();  // P_{it-1} V_{it-1} done: O, a and the V slot are free
            fence_regs(o);
            __syncwarp();
            if (it > 0 && lane == 0) mbar_arrive(bVE + 8 * pslot);
            to_afrag(s, a);
            if (__any_sync(0xffffffffu, al0 != 1.0f || al1 != 1.0f)) {
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    o[4 * j] *= al0;
                    o[4 * j + 1] *= al0;
                    o[4 * j + 2] *= al1;
                    o[4 * j + 3] *= al1;
                }
            }
        }
        // Epilogue: the last tile's P V.
        {
            const int pslot = (ntile - 1) % NV, pn = (ntile - 1) / NV;
            mbar_wait(bVF + 8 * pslot, pn & 1);
            fence_async();
            fence_regs(o);
            if constexpr (!(dbg & 1)) {
                wg_fence();
                gemm_pv(o, a, sV + pslot * KB);
                wg_wait<0>();
            }
            fence_regs(o);
        }
        l0 = quad_sum(l0);
        l1 = quad_sum(l1);
        const float inv0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, inv1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
        const int h0 = 2 * warp, h1 = h0 + 1;
        if (pos < S) {
            bf16_t* o0 = O + (((i64)b * S + pos) * HQ + h0) * D + col0;
            bf16_t* o1 = o0 + D;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int cc = 8 * j + 2 * tig;
                *(unsigned*)(o0 + cc) = pack_bf16(o[4 * j] * inv0, o[4 * j + 1] * inv0);
                *(unsigned*)(o1 + cc) = pack_bf16(o[4 * j + 2] * inv1, o[4 * j + 3] * inv1);
            }
            if (tig == 0 && rank == 0) {
                LSE[((i64)b * HQ + h0) * S + pos] = (m0 + __log2f(l0)) * LN2;
                LSE[((i64)b * HQ + h1) * S + pos] = (m1 + __log2f(l1)) * LN2;
            }
        }
    }
    if constexpr (CL > 1) cluster_sync();  // the peer may still write into this CTA's buffers
}

// ----- backward: Di = rowsum(dO * O) -------------------------------------------------------
// One warp per (token, head) row.
template <int D>
__device__ __forceinline__ void dot_impl(const bf16_t* __restrict__ O, const bf16_t* __restrict__ dO,
                                         float* __restrict__ Di, i64 rows, int S) {
    const i64 row = (i64)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const bf16_t* o = O + row * D;
    const bf16_t* d = dO + row * D;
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
        const i64 tok = row / HQ;
        const int h = (int)(row - tok * HQ);
        const i64 b = tok / S;
        const int q = (int)(tok - b * S);
        Di[(b * HQ + h) * S + q] = acc;
    }
}

// ----- dS scratch ----------------------------------------------------------------------------
// dS^T of every visited (64-key tile kt, 64-row tile rt) pair is kept as an 8 KiB BF16 block
// in the swizzled image the dQ kernel's wgmma reads (64 key rows x 64 row columns). Row tile rt
// (positions [8 rt, 8 rt + 8)) visits key tiles kt = rt/8 - j, j in [0, NW): block
// b * per_batch + offset(rt) + j, offset(rt) = sum over r < rt of min(r/8, NW - 1) + 1.
__device__ __forceinline__ i64 band_offset(int rt, int nw) {
    const int r0 = 8 * (nw - 1);
    if (rt <= r0) {
        const i64 a = rt >> 3, c = rt & 7;
        return 4 * a * (a + 1) + c * (a + 1);
    }
    return (i64)4 * (nw - 1) * nw + (i64)(rt - r0) * nw;
}

// ----- backward: dK, dV (key-major) ---------------------------------------------------------
// Grid (CL * ceil(S/64), B); 256 threads. The CTA owns 64 keys (K, V resident) and loops over
// every 64-row tile (8 heads x 8 positions) that sees one of them, double-buffering Q and dO.
// Warpgroup 0: S^T = K Q^T -> P^T (F32 to shared memory), dV += P^T dO. Warpgroup 1: dP^T =
// V dO^T, dS^T = P^T (dP^T - Di) -> dK += dS^T Q, and dS^T (BF16) to the scratch for dQ.
// flags: 1 = accumulate into dK/dV. CL = 2: rank c owns columns [256c, +256); the S^T and
// dP^T partials are exchanged with the peer; rank 0 writes the dS scratch.
template <int CL, typename TG, int dbg>
__device__ __forceinline__ void dkv_impl(const bf16_t* __restrict__ Q, const bf16_t* __restrict__ K,
                                         const bf16_t* __restrict__ V, const bf16_t* __restrict__ dO,
                                         const float* __restrict__ LSE, const float* __restrict__ Di,
                                         const int* __restrict__ doc_start, TG* __restrict__ dK, TG* __restrict__ dV,
                                         bf16_t* __restrict__ dS, int* __restrict__ kqend, int S, int window,
                                         float scale, int flags, int nw, i64 per_batch) {
    constexpr int D = DH * CL, NT = 256;
    constexpr unsigned TB = 64 * 256 * 2;  // bytes of a 64-row image
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    const unsigned sraw = smem_addr(smem_raw);
    const unsigned sbase = (sraw + 1023) & ~1023u;
    const unsigned sK = sbase, sV = sK + TB, sQ = sV + TB, sdO = sQ + 2 * TB;  // sQ, sdO: [2] stages
    // X0: P^T (wg 0 -> wg 1, fragment order); with CL = 2 it first receives the peer's S^T
    // partial. X1 (CL = 2): the peer's dP^T partial.
    const unsigned sX = sdO + 2 * TB;
    const unsigned sLD = sX + (CL > 1 ? 2 : 1) * 16384;  // [2][64] lse*log2e, [2][64] Di, [2][8] lo
    const unsigned sBar = sLD + 2 * 64 * 4 * 2 + 2 * 8 * 4;
    auto ptr = [&](unsigned a) { return smem_raw + (a - sraw); };
    float* sL = (float*)ptr(sLD);
    float* sDi = sL + 2 * 64;
    int* sLo = (int*)(sDi + 2 * 64);
    const unsigned char* x0 = ptr(sX);

    const int tid = threadIdx.x, wgi = tid >> 7, t = tid & 127, warp = t >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const unsigned rank = CL > 1 ? cluster_rank() : 0;
    const int kt = blockIdx.x / CL;  // early key tiles see the most rows: scheduled first
    const int b = blockIdx.y;
    const int n0 = kt * BN;
    const int* ds = doc_start + (i64)b * S;
    const int klast = min(n0 + BN - 1, S - 1);
    const int qend = last_query(ds, klast, S, window);
    const int rt0 = n0 / 8, nrt = qend / 8 - rt0 + 1;
    if (tid == 0 && rank == 0) kqend[(i64)b * gridDim.x / CL + kt] = qend;  // visit rule for dQ
    const int col0 = rank * DH;

    load_tile<64, NT>(sK, tid, K, [&](int r) { return n0 + r < S ? K + ((i64)b * S + n0 + r) * D + col0 : nullptr; });
    load_tile<64, NT>(sV, tid, V, [&](int r) { return n0 + r < S ? V + ((i64)b * S + n0 + r) * D + col0 : nullptr; });
    auto issue = [&](int it, int st) {
        const int p0 = (rt0 + it) * 8;
        load_tile<64, NT>(sQ + st * TB, tid, Q, [&](int r) {
            const int pos = p0 + (r & 7), h = r >> 3;
            return pos < S ? Q + (((i64)b * HQ + h) * S + pos) * D + col0 : nullptr;
        });
        load_tile<64, NT>(sdO + st * TB, tid, dO, [&](int r) {
            const int pos = p0 + (r & 7), h = r >> 3;
            return pos < S ? dO + (((i64)b * S + pos) * HQ + h) * D + col0 : nullptr;
        });
        if (tid < 64) {
            // Raw LSE, Di and doc_start (zero-filled past S; masked at use).
            const int pos = p0 + (tid & 7), h = tid >> 3;
            const bool ok = pos < S;
            const i64 o = ((i64)b * HQ + h) * S + (ok ? pos : 0);
            cp_async4(smem_addr(sL + st * 64 + tid), LSE + o, ok);
            cp_async4(smem_addr(sDi + st * 64 + tid), Di + o, ok);
            if (tid < 8) cp_async4(smem_addr(sLo + st * 8 + tid), ds + (ok ? pos : 0), ok);
        }
    };
    issue(0, 0);
    cp_commit();
    if constexpr (CL > 1) {
        if (tid == 0) {
            mbar_init(sBar + 0, 128);
            mbar_init(sBar + 8, 128);
            mbar_init(sBar + 16, 128);
            mbar_init(sBar + 24, 128);
            asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        }
        cluster_sync();
    }

    const float sl2 = scale * LOG2E;
    const int kr0 = 16 * warp + g;  // this thread's key rows kr0, kr0 + 8 (tile-local)
    const int key0 = n0 + kr0, key1 = key0 + 8;
    float acc[128];  // wg 0: dV, wg 1: dK (unscaled)
    zero(acc);
    float s[32];

    for (int it = 0; it < nrt; ++it) {
        const int st = it & 1, rt = rt0 + it, p0 = rt * 8;
        cp_wait<0>();
        fence_async();
        __syncthreads();
        if (it + 1 < nrt && !(dbg & 2)) issue(it + 1, st ^ 1);
        cp_commit();

        fence_regs(s);
        if constexpr ((dbg & 1) != 0) {
            zero(s);
        } else {
            if (wgi == 0) {
                gemm_qk<64, 64>(s, sK, sQ + st * TB);  // S^T [keys x rows]
            } else {
                gemm_qk<64, 64>(s, sV, sdO + st * TB);  // dP^T
            }
            wg_wait<0>();
        }
        fence_regs(s);
        if constexpr (CL > 1 && !(dbg & 8)) {
            // wg 0 receives into X0, which also carries P^T to wg 1 until the next iteration's
            // first barrier: wg 0 releases it to the peer only then.
            const unsigned region = sX + wgi * 16384;
            const unsigned full = sBar + wgi * 8, empty = sBar + 16 + wgi * 8;
            if (wgi == 0 && it > 0) mbar_arrive_cluster(peer_addr(empty, rank ^ 1));
            mbar_wait_cluster(empty, (it & 1) ^ 1);
            send_partial(s, region, full, rank ^ 1, t);
            mbar_wait_cluster(full, it & 1);
            add_partial(s, ptr(region), t);
            if (wgi == 1) mbar_arrive_cluster(peer_addr(empty, rank ^ 1));
            if (wgi == 0) bar_sync(1, 128);  // all of wg 0 has read X0 before P^T overwrites it
        }
        const float* cL = sL + st * 64;
        const float* cD = sDi + st * 64;
        const int* cLo = sLo + st * 8;
        if (wgi == 0) {
            // Lower bound of visible keys of this thread's two positions (BIG past S).
            int lo2[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int pl = 2 * tig + e, q = p0 + pl;
                lo2[e] = q < S ? (window > 0 ? max(cLo[pl], q - window + 1) : cLo[pl]) : BIG;
            }
            // P^T: column n = 8 j + 2 tig + (e & 1) is head j, position p0 + 2 tig + (e & 1).
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int pl = 2 * tig + (e & 1), n = 8 * j + pl, q = p0 + pl;
                    const int key = e < 2 ? key0 : key1;
                    if constexpr (!(dbg & 4)) {
                        const float v = exp2f(s[4 * j + e] * sl2 - cL[n] * LOG2E);
                        s[4 * j + e] = (key <= q && key >= lo2[e & 1]) ? v : 0.0f;
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
                *(float4*)(ptr(sX) + xoff(j, t)) = make_float4(s[4 * j], s[4 * j + 1], s[4 * j + 2], s[4 * j + 3]);
        }
        __syncthreads();
        unsigned a[4][4];
        if (wgi == 1) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float4 p4 = *(const float4*)(x0 + xoff(j, t));
                const float2 pa = make_float2(p4.x, p4.y), pb = make_float2(p4.z, p4.w);
                if constexpr (!(dbg & 4)) {
                    const float d0 = cD[8 * j + 2 * tig], d1 = cD[8 * j + 2 * tig + 1];
                    s[4 * j] = pa.x * (s[4 * j] - d0);
                    s[4 * j + 1] = pa.y * (s[4 * j + 1] - d1);
                    s[4 * j + 2] = pb.x * (s[4 * j + 2] - d0);
                    s[4 * j + 3] = pb.y * (s[4 * j + 3] - d1);
                } else {
                    s[4 * j] += pa.x;
                    s[4 * j + 1] += pa.y;
                    s[4 * j + 2] += pb.x;
                    s[4 * j + 3] += pb.y;
                }
            }
        }
        to_afrag(s, a);
        if (wgi == 1 && rank == 0 && !(dbg & 16)) {
            // dS^T block (BF16, swizzled image: key row k, 16-byte chunk j holds rows 8j..8j+7).
            const int j0 = rt / 8 - kt;
            if (j0 < nw) {
                unsigned char* blk = (unsigned char*)(dS + ((i64)b * per_batch + band_offset(rt, nw) + j0) * 4096);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    *(unsigned*)(blk + kr0 * 128 + ((j ^ (kr0 & 7)) << 4) + tig * 4) = a[j >> 1][(j & 1) * 2];
                    *(unsigned*)(blk + (kr0 + 8) * 128 + ((j ^ (kr0 & 7)) << 4) + tig * 4) = a[j >> 1][(j & 1) * 2 + 1];
                }
            }
        }
        // (after the dS stores: a wgmma in flight owns its A registers)
        fence_regs(acc);
        if constexpr (!(dbg & 1)) gemm_pv(acc, a, (wgi == 0 ? sdO : sQ) + st * TB);
        wg_wait<0>();
        fence_regs(acc);
    }
    cp_wait<0>();
    // Epilogue: wg 0 stores dV, wg 1 stores scale * dK (explicit rounding, as attention/flash).
    const bool accumulate = flags & 1;
    TG* out = wgi == 0 ? dV : dK;
    const float mul = wgi == 0 ? 1.0f : scale;
    TG* r0 = out + ((i64)b * S + key0) * D + col0;
    TG* r1 = r0 + 8 * D;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int c = 8 * j + 2 * tig;
        if (key0 < S) store2<TG>(r0 + c, __fmul_rn(acc[4 * j], mul), __fmul_rn(acc[4 * j + 1], mul), accumulate);
        if (key1 < S) store2<TG>(r1 + c, __fmul_rn(acc[4 * j + 2], mul), __fmul_rn(acc[4 * j + 3], mul), accumulate);
    }
    if constexpr (CL > 1) cluster_sync();
}

// ----- backward: dK, dV, warp-specialized -----------------------------------------------------
// 384 threads: warpgroup 0 loads (K, V once; Q, dO, LSE, Di, doc_start per row tile into a
// 2-slot ring with mbarriers), warpgroup 1 = dkv_impl's wg 0 (S^T, P^T, dV), warpgroup 2 =
// dkv_impl's wg 1 (dP^T, dS^T, dK, dS stores). The consumers meet only through named barriers
// for the P^T hand-off. Same arithmetic and order as dkv_impl (results are bitwise equal).
constexpr int DKV_PRODUCER_REGS = 24, DKV_CONSUMER_REGS = 240;
template <int CL, typename TG, int dbg>
__device__ __forceinline__ void dkv_ws_impl(const bf16_t* __restrict__ Q, const bf16_t* __restrict__ K,
                                            const bf16_t* __restrict__ V, const bf16_t* __restrict__ dO,
                                            const float* __restrict__ LSE, const float* __restrict__ Di,
                                            const int* __restrict__ doc_start, TG* __restrict__ dK,
                                            TG* __restrict__ dV, bf16_t* __restrict__ dS, int* __restrict__ kqend, int S,
                                            int window, float scale, int flags, int nw, i64 per_batch) {
    constexpr int D = DH * CL;
    constexpr unsigned TB = 64 * 256 * 2;
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    const unsigned sraw = smem_addr(smem_raw);
    const unsigned sbase = (sraw + 1023) & ~1023u;
    const unsigned sK = sbase, sV = sK + TB, sQ = sV + TB, sdO = sQ + 2 * TB;
    const unsigned sX = sdO + 2 * TB;
    const unsigned sLD = sX + (CL > 1 ? 2 : 1) * 16384;  // [2][64] lse, [2][64] Di, [2][8] doc_start
    const unsigned sBar = sLD + 2 * 64 * 4 * 2 + 2 * 8 * 4;
    // Barriers: [0] K/V full, [1..2] slot full, [3..4] slot empty, CL = 2: exchange [5..8].
    const unsigned bKV = sBar, bF = bKV + 8, bE = bF + 16, bX = bE + 16;
    auto ptr = [&](unsigned a) { return smem_raw + (a - sraw); };
    float* sL = (float*)ptr(sLD);
    float* sDi = sL + 2 * 64;
    int* sLo = (int*)(sDi + 2 * 64);
    const unsigned char* x0 = ptr(sX);

    const int tid = threadIdx.x, wg = tid >> 7, t = tid & 127;
    const unsigned rank = CL > 1 ? cluster_rank() : 0;
    const int kt = blockIdx.x / CL;
    const int b = blockIdx.y;
    const int n0 = kt * BN;
    const int* ds = doc_start + (i64)b * S;
    const int klast = min(n0 + BN - 1, S - 1);
    const int qend = last_query(ds, klast, S, window);
    const int rt0 = n0 / 8, nrt = qend / 8 - rt0 + 1;
    const int col0 = rank * DH;

    if (tid == 0) {
        mbar_init(bKV, 128);
        mbar_init(bF, 128);
        mbar_init(bF + 8, 128);
        mbar_init(bE, 8);
        mbar_init(bE + 8, 8);
        if constexpr (CL > 1) {
            mbar_init(bX + 0, 128);
            mbar_init(bX + 8, 128);
            mbar_init(bX + 16, 128);
            mbar_init(bX + 24, 128);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if constexpr (CL > 1) {
        cluster_sync();
    } else {
        __syncthreads();
    }

    if (wg == 0) {
        // ---- producer ----
        reg_dealloc<DKV_PRODUCER_REGS>();
        if (t == 0 && rank == 0) kqend[(i64)b * gridDim.x / CL + kt] = qend;  // visit rule for dQ
        load_tile<64, 128>(sK, t, K, [&](int r) { return n0 + r < S ? K + ((i64)b * S + n0 + r) * D + col0 : nullptr; });
        load_tile<64, 128>(sV, t, V, [&](int r) { return n0 + r < S ? V + ((i64)b * S + n0 + r) * D + col0 : nullptr; });
        cp_async_arrive(bKV);
        const int nload = (dbg & 2) ? min(nrt, 2) : nrt;
        for (int it = 0; it < nrt; ++it) {
            const int st = it & 1, n = it >> 1, p0 = (rt0 + it) * 8;
            mbar_wait(bE + 8 * st, (n & 1) ^ 1);
            if (it < nload) {
                load_tile<64, 128>(sQ + st * TB, t, Q, [&](int r) {
                    const int pos = p0 + (r & 7), h = r >> 3;
                    return pos < S ? Q + (((i64)b * HQ + h) * S + pos) * D + col0 : nullptr;
                });
                load_tile<64, 128>(sdO + st * TB, t, dO, [&](int r) {
                    const int pos = p0 + (r & 7), h = r >> 3;
                    return pos < S ? dO + (((i64)b * S + pos) * HQ + h) * D + col0 : nullptr;
                });
                if (t < 64) {
                    const int pos = p0 + (t & 7), h = t >> 3;
                    const bool ok = pos < S;
                    const i64 o = ((i64)b * HQ + h) * S + (ok ? pos : 0);
                    cp_async4(smem_addr(sL + st * 64 + t), LSE + o, ok);
                    cp_async4(smem_addr(sDi + st * 64 + t), Di + o, ok);
                    if (t < 8) cp_async4(smem_addr(sLo + st * 8 + t), ds + (ok ? pos : 0), ok);
                }
                cp_async_arrive(bF + 8 * st);
            } else {
                mbar_arrive(bF + 8 * st);
            }
        }
        cp_wait<0>();
    } else {
        // ---- consumers: c = 0 (S^T, P^T, dV), c = 1 (dP^T, dS^T, dK) ----
        reg_alloc<DKV_CONSUMER_REGS>();
        const int c = wg - 1, warp = t >> 5, lane = tid & 31;
        const int g = lane >> 2, tig = lane & 3;
        const float sl2 = scale * LOG2E;
        const int kr0 = 16 * warp + g;
        const int key0 = n0 + kr0, key1 = key0 + 8;
        float acc[128];
        zero(acc);
        float s[32];

        mbar_wait(bKV, 0);
        for (int it = 0; it < nrt; ++it) {
            const int st = it & 1, n = it >> 1, rt = rt0 + it, p0 = rt * 8;
            mbar_wait(bF + 8 * st, n & 1);
            fence_async();
            fence_regs(s);
            if constexpr ((dbg & 1) != 0) {
                zero(s);
            } else {
                if (c == 0) {
                    gemm_qk<64, 64>(s, sK, sQ + st * TB);  // S^T [keys x rows]
                } else {
                    gemm_qk<64, 64>(s, sV, sdO + st * TB);  // dP^T
                }
                wg_wait<0>();
            }
            fence_regs(s);
            // X0 is free once consumer 1 has read the previous P^T (named barrier 2).
            if (c == 0 && it > 0) bar_sync(2, 256);
            if constexpr (CL > 1 && !(dbg & 8)) {
                const unsigned region = sX + c * 16384;
                const unsigned full = bX + c * 8, empty = bX + 16 + c * 8;
                if (c == 0 && it > 0) mbar_arrive_cluster(peer_addr(empty, rank ^ 1));
                mbar_wait_cluster(empty, (it & 1) ^ 1);
                send_partial(s, region, full, rank ^ 1, t);
                mbar_wait_cluster(full, it & 1);
                add_partial(s, ptr(region), t);
                if (c == 1) mbar_arrive_cluster(peer_addr(empty, rank ^ 1));
                if (c == 0) bar_sync(3, 128);  // all of consumer 0 has read X0 before P^T overwrites it
            }
            const float* cL = sL + st * 64;
            const float* cD = sDi + st * 64;
            const int* cLo = sLo + st * 8;
            if (c == 0) {
                int lo2[2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int pl = 2 * tig + e, q = p0 + pl;
                    lo2[e] = q < S ? (window > 0 ? max(cLo[pl], q - window + 1) : cLo[pl]) : BIG;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int pl = 2 * tig + (e & 1), nn = 8 * j + pl, q = p0 + pl;
                        const int key = e < 2 ? key0 : key1;
                        if constexpr (!(dbg & 4)) {
                            const float v = exp2f(s[4 * j + e] * sl2 - cL[nn] * LOG2E);
                            s[4 * j + e] = (key <= q && key >= lo2[e & 1]) ? v : 0.0f;
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    *(float4*)(ptr(sX) + xoff(j, t)) = make_float4(s[4 * j], s[4 * j + 1], s[4 * j + 2], s[4 * j + 3]);
                bar_arrive(1, 256);  // P^T ready
            } else {
                bar_sync(1, 256);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 p4 = *(const float4*)(x0 + xoff(j, t));
                    if constexpr (!(dbg & 4)) {
                        const float d0 = cD[8 * j + 2 * tig], d1 = cD[8 * j + 2 * tig + 1];
                        s[4 * j] = p4.x * (s[4 * j] - d0);
                        s[4 * j + 1] = p4.y * (s[4 * j + 1] - d1);
                        s[4 * j + 2] = p4.z * (s[4 * j + 2] - d0);
                        s[4 * j + 3] = p4.w * (s[4 * j + 3] - d1);
                    } else {
                        s[4 * j] += p4.x;
                        s[4 * j + 1] += p4.y;
                        s[4 * j + 2] += p4.z;
                        s[4 * j + 3] += p4.w;
                    }
                }
                if (it + 1 < nrt) bar_arrive(2, 256);  // X0 read
            }
            unsigned a[4][4];
            to_afrag(s, a);
            if (c == 1 && rank == 0 && !(dbg & 16)) {
                const int j0 = rt / 8 - kt;
                if (j0 < nw) {
                    unsigned char* blk = (unsigned char*)(dS + ((i64)b * per_batch + band_offset(rt, nw) + j0) * 4096);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        *(unsigned*)(blk + kr0 * 128 + ((j ^ (kr0 & 7)) << 4) + tig * 4) = a[j >> 1][(j & 1) * 2];
                        *(unsigned*)(blk + (kr0 + 8) * 128 + ((j ^ (kr0 & 7)) << 4) + tig * 4) = a[j >> 1][(j & 1) * 2 + 1];
                    }
                }
            }
            fence_regs(acc);
            if constexpr (!(dbg & 1)) gemm_pv(acc, a, (c == 0 ? sdO : sQ) + st * TB);
            wg_wait<0>();
            fence_regs(acc);
            __syncwarp();
            if (lane == 0) mbar_arrive(bE + 8 * st);  // this warp is done with the slot
        }
        const bool accumulate = flags & 1;
        TG* out = c == 0 ? dV : dK;
        const float mul = c == 0 ? 1.0f : scale;
        TG* r0 = out + ((i64)b * S + key0) * D + col0;
        TG* r1 = r0 + 8 * D;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int cc = 8 * j + 2 * tig;
            if (key0 < S) store2<TG>(r0 + cc, __fmul_rn(acc[4 * j], mul), __fmul_rn(acc[4 * j + 1], mul), accumulate);
            if (key1 < S) store2<TG>(r1 + cc, __fmul_rn(acc[4 * j + 2], mul), __fmul_rn(acc[4 * j + 3], mul), accumulate);
        }
    }
    if constexpr (CL > 1) cluster_sync();
}

// ----- backward: dQ = scale * dS K -------------------------------------------------------------
// Grid (ceil(S/16), B, CL): warpgroup w owns row tile rt = 2 t + w (8 heads x 8 positions) and
// 256 columns (column half blockIdx.z). Loops over the key tiles whose dS block the dK/dV kernel
// wrote (same visit rule), three stages of K tile + both dS blocks.
template <int CL, int dbg>
__device__ __forceinline__ void dq_impl(const bf16_t* __restrict__ K, const bf16_t* __restrict__ dS,
                                        const int* __restrict__ kqend, const int* __restrict__ doc_start, bf16_t* __restrict__ dQ, int S, int window,
                                        float scale, int nw, i64 per_batch) {
    constexpr int D = DH * CL, NT = 256, NS = 3;
    constexpr unsigned KB = 64 * 256 * 2, SB = 8192, STG = KB + 2 * SB;
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    const unsigned sraw = smem_addr(smem_raw);
    const unsigned sbase = (sraw + 1023) & ~1023u;
    const unsigned sVis = sbase + NS * STG;  // [NS] last query of the stage's key tile
    int* vis = (int*)(smem_raw + (sVis - sraw));

    const int tid = threadIdx.x, wgi = tid >> 7, t = tid & 127, warp = t >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int pt = gridDim.x - 1 - blockIdx.x;
    const int b = blockIdx.y, z = blockIdx.z;
    const int col0 = z * DH;
    const int* ds = doc_start + (i64)b * S;
    const int q0 = pt * 16, qlast = min(q0 + 15, S - 1);
    const int kt0 = lower_bound(ds, q0, window) / BN, nk = qlast / BN - kt0 + 1;
    const int rt = 2 * pt + wgi, nkt = (S + BN - 1) / BN;
    const bf16_t* gK = K + (i64)b * S * D + col0;

    auto issue = [&](int it, int st) {
        const int kt = kt0 + it, n0 = kt * BN;
        const unsigned base = sbase + st * STG;
        load_tile<64, NT>(base, tid, gK, [&](int r) { return n0 + r < S ? gK + (i64)(n0 + r) * D : nullptr; });
        // Last query of key tile kt (written by the dK/dV kernel): the visit rule.
        if (tid == 0) cp_async4(smem_addr(vis + st), kqend + (i64)b * nkt + kt, true);
        // dS blocks are contiguous 8 KiB images: plain 16-byte copies.
        for (int i = tid; i < 2 * 512; i += NT) {
            const int w = i >> 9, c = i & 511;
            const int r = 2 * pt + w;
            const int j0 = r / 8 - kt;
            const bool ok = (r * 8 < S) && (r >= kt * 8) && j0 >= 0 && j0 < nw;
            const bf16_t* src = ok ? dS + ((i64)b * per_batch + band_offset(r, nw) + j0) * 4096 + c * 8 : dS;
            cp_async16(base + KB + w * SB + c * 16, src, ok);
        }
    };
    float acc[128];
    zero(acc);
#pragma unroll
    for (int i = 0; i < NS - 1; ++i) {
        if (i < nk) issue(i, i);
        cp_commit();
    }
    for (int it = 0; it < nk; ++it) {
        const int st = it % NS;
        cp_wait<NS - 2>();
        fence_async();
        __syncthreads();
        if (it + NS - 1 < nk && !(dbg & 2)) issue(it + NS - 1, (it + NS - 1) % NS);
        cp_commit();
        const int kt = kt0 + it, j0 = rt / 8 - kt;
        // Visited iff the dK/dV kernel of key tile kt looped over row tile rt.
        const bool visited = (rt * 8 < S) && (rt >= kt * 8) && (rt <= vis[st] / 8) && (j0 < nw);
        if (visited && !(dbg & 1)) {
            const unsigned base = sbase + st * STG;
            fence_regs(acc);
            wg_fence();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wg::SS<256, 1, 1>::run(acc, desc(base + KB + wgi * SB + kk * 2048, 8192, 1024),
                                       desc(base + kk * 2048, 64 * 128, 1024), 1);
            }
            wg_commit();
            wg_wait<0>();
            fence_regs(acc);
        }
    }
    cp_wait<0>();
    const int pos = rt * 8 + g;
    if (pos < S) {
        const int h0 = 2 * warp;
        bf16_t* d0 = dQ + (((i64)b * HQ + h0) * S + pos) * D + col0;
        bf16_t* d1 = d0 + (i64)S * D;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int c = 8 * j + 2 * tig;
            *(unsigned*)(d0 + c) = pack_bf16(acc[4 * j] * scale, acc[4 * j + 1] * scale);
            *(unsigned*)(d1 + c) = pack_bf16(acc[4 * j + 2] * scale, acc[4 * j + 3] * scale);
        }
    }
}

// ----- backward: dQ, warp-specialized -----------------------------------------------------------
// As dq_impl, with 384 threads: warpgroup 0 streams K tiles, both dS blocks and the visit bound
// into a 4-slot ring (mbarriers); the consumers keep one wgmma group in flight and release a
// slot once the group that read it has completed. Same products in the same order as dq_impl.
constexpr int DQ_STAGES = 4;
template <int CL, int dbg>
__device__ __forceinline__ void dq_ws_impl(const bf16_t* __restrict__ K, const bf16_t* __restrict__ dS,
                                           const int* __restrict__ kqend, const int* __restrict__ doc_start,
                                           bf16_t* __restrict__ dQ, int S, int window, float scale, int nw,
                                           i64 per_batch) {
    constexpr int D = DH * CL, NS = DQ_STAGES;
    constexpr unsigned KB = 64 * 256 * 2, SB = 8192, STG = KB + 2 * SB;
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    const unsigned sraw = smem_addr(smem_raw);
    const unsigned sbase = (sraw + 1023) & ~1023u;
    const unsigned sVis = sbase + NS * STG;  // [NS] last query of the slot's key tile
    const unsigned bF = sVis + 64, bE = bF + 8 * NS;
    int* vis = (int*)(smem_raw + (sVis - sraw));

    const int tid = threadIdx.x, wg = tid >> 7, t = tid & 127;
    const int pt = gridDim.x - 1 - blockIdx.x;
    const int b = blockIdx.y, z = blockIdx.z;
    const int col0 = z * DH;
    const int* ds = doc_start + (i64)b * S;
    const int q0 = pt * 16, qlast = min(q0 + 15, S - 1);
    const int kt0 = lower_bound(ds, q0, window) / BN, nk = qlast / BN - kt0 + 1;
    const int nkt = (S + BN - 1) / BN;

    if (tid == 0) {
        for (int i = 0; i < NS; ++i) {
            mbar_init(bF + 8 * i, 128);
            mbar_init(bE + 8 * i, 8);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    if (wg == 0) {
        reg_dealloc<WS_PRODUCER_REGS>();
        const bf16_t* gK = K + (i64)b * S * D + col0;
        for (int it = 0; it < nk; ++it) {
            const int st = it % NS, n = it / NS, kt = kt0 + it, n0 = kt * BN;
            const unsigned base = sbase + st * STG;
            mbar_wait(bE + 8 * st, (n & 1) ^ 1);
            if (!(dbg & 2) || it < NS) {
                load_tile<64, 128>(base, t, gK, [&](int r) { return n0 + r < S ? gK + (i64)(n0 + r) * D : nullptr; });
                if (t == 0) cp_async4(smem_addr(vis + st), kqend + (i64)b * nkt + kt, true);
                for (int i = t; i < 2 * 512; i += 128) {
                    const int w = i >> 9, c = i & 511;
                    const int r = 2 * pt + w;
                    const int j0 = r / 8 - kt;
                    const bool ok = (r * 8 < S) && (r >= kt * 8) && j0 >= 0 && j0 < nw;
                    const bf16_t* src = ok ? dS + ((i64)b * per_batch + band_offset(r, nw) + j0) * 4096 + c * 8 : dS;
                    cp_async16(base + KB + w * SB + c * 16, src, ok);
                }
                cp_async_arrive(bF + 8 * st);
            } else {
                mbar_arrive(bF + 8 * st);
            }
        }
        cp_wait<0>();
    } else {
        reg_alloc<WS_CONSUMER_REGS>();
        const int c = wg - 1, warp = t >> 5, lane = tid & 31;
        const int g = lane >> 2, tig = lane & 3;
        const int rt = 2 * pt + c;
        float acc[128];
        zero(acc);
        for (int it = 0; it < nk; ++it) {
            const int st = it % NS, n = it / NS, kt = kt0 + it, j0 = rt / 8 - kt;
            mbar_wait(bF + 8 * st, n & 1);
            fence_async();
            const bool visited = (rt * 8 < S) && (rt >= kt * 8) && (rt <= vis[st] / 8) && (j0 < nw);
            if (visited && !(dbg & 1)) {
                const unsigned base = sbase + st * STG;
                fence_regs(acc);
                wg_fence();
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    wg::SS<256, 1, 1>::run(acc, desc(base + KB + c * SB + kk * 2048, 8192, 1024),
                                           desc(base + kk * 2048, 64 * 128, 1024), 1);
                }
                wg_commit();
                // Waiting here costs only the issue gap: the other consumer and the producer's
                // prefetch keep the tensor cores and the ring busy.
                wg_wait<0>();
                fence_regs(acc);
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(bE + 8 * st);
        }
        wg_wait<0>();
        fence_regs(acc);
        const int pos = rt * 8 + g;
        if (pos < S) {
            const int h0 = 2 * warp;
            bf16_t* d0 = dQ + (((i64)b * HQ + h0) * S + pos) * D + col0;
            bf16_t* d1 = d0 + (i64)S * D;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int cc = 8 * j + 2 * tig;
                *(unsigned*)(d0 + cc) = pack_bf16(acc[4 * j] * scale, acc[4 * j + 1] * scale);
                *(unsigned*)(d1 + cc) = pack_bf16(acc[4 * j + 2] * scale, acc[4 * j + 3] * scale);
            }
        }
    }
}

// ----- wgmma throughput microbenchmark (bench only) -------------------------------------------
// 256 threads, `iters` groups per warpgroup of: mode 0: 16 x SS m64n64k16 (the score GEMM);
// mode 1: 4 x RS m64n256k16 (P V); mode 2: 4 x SS m64n256k16, MN-major A and B (dS K);
// mode 3: 16 x SS m64n128k16. Each group is committed and waited, as in the kernels.
__device__ __forceinline__ void wgbench_impl(float* out, int mode, int iters) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    const unsigned sbase = (smem_addr(smem_raw) + 1023) & ~1023u;
    const int wgi = threadIdx.x >> 7;
    const unsigned sA = sbase + wgi * 65536, sB = sA + 32768;
    float acc[128];
    zero(acc);
    unsigned a[4][4] = {};
    for (int i = 0; i < iters; ++i) {
        fence_regs(acc);
        wg_fence();
        if (mode == 0) {
            float(&s)[32] = *reinterpret_cast<float(*)[32]>(&acc[0]);
#pragma unroll
            for (int k = 0; k < 16; ++k) wg::SS<64, 0, 0>::run(s, desc(sA + k * 32, 16, 1024), desc(sB + k * 32, 16, 1024), 1);
        } else if (mode == 1) {
#pragma unroll
            for (int k = 0; k < 4; ++k) wg::RS<256, 1>::run(acc, a[k], desc(sB + k * 2048, 8192, 1024), 1);
        } else if (mode == 2) {
#pragma unroll
            for (int k = 0; k < 4; ++k) wg::SS<256, 1, 1>::run(acc, desc(sA + k * 2048, 8192, 1024), desc(sB + k * 2048, 8192, 1024), 1);
        } else {
            float(&s)[64] = *reinterpret_cast<float(*)[64]>(&acc[0]);
#pragma unroll
            for (int k = 0; k < 16; ++k) wg::SS<128, 0, 0>::run(s, desc(sA + k * 32, 16, 1024), desc(sB + k * 32, 16, 1024), 1);
        }
        wg_commit();
        wg_wait<0>();
        fence_regs(acc);
    }
    float x = 0.0f;
#pragma unroll
    for (int i = 0; i < 128; ++i) x += acc[i];
    if (x == 12345.0f) out[threadIdx.x] = x;  // keep the work
}

// ----- layout probe (check only) -------------------------------------------------------------
// One warpgroup: C1 [64 x 64] = A [64 x 256] B [64 x 256]^T (SS, K-major), C2 [64 x 256] =
// P [64 x 64] (registers) V [64 x 256] (RS, MN-major B), C3 [64 x 256] = T^T [64 x 64] V
// (SS, MN-major A and B, T stored [k][m]). Inputs BF16 row-major; outputs F32 row-major.
__device__ __forceinline__ void probe_impl(const bf16_t* A, const bf16_t* B, const bf16_t* P, const bf16_t* Vm,
                                           const bf16_t* T, float* C1, float* C2, float* C3) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    const unsigned sbase = (smem_addr(smem_raw) + 1023) & ~1023u;
    constexpr unsigned TB = 64 * 256 * 2;
    const unsigned sA = sbase, sB = sA + TB, sV = sB + TB, sT = sV + TB;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    load_tile<64, 128>(sA, tid, A, [&](int r) { return A + r * 256; });
    load_tile<64, 128>(sB, tid, B, [&](int r) { return B + r * 256; });
    load_tile<64, 128>(sV, tid, Vm, [&](int r) { return Vm + r * 256; });
    // T is [64 k][64 m]: one column block of 64 rows (the dS^T scratch image).
    for (int i = tid; i < 64 * 8; i += 128) {
        const int r = i >> 3, c = i & 7;
        cp_async16(sT + r * 128 + ((c ^ (r & 7)) << 4), T + r * 64 + c * 8, true);
    }
    cp_commit();
    cp_wait<0>();
    fence_async();
    __syncthreads();
    float s[32];
    zero(s);
    fence_regs(s);
    gemm_qk<64, 64>(s, sA, sB);
    wg_wait<0>();
    fence_regs(s);
    const int r0 = 16 * warp + g;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c = 8 * j + 2 * tig;
        C1[r0 * 64 + c] = s[4 * j];
        C1[r0 * 64 + c + 1] = s[4 * j + 1];
        C1[(r0 + 8) * 64 + c] = s[4 * j + 2];
        C1[(r0 + 8) * 64 + c + 1] = s[4 * j + 3];
    }
    // P fragments straight from global (row-major [64][64]).
    float pf[32];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c = 8 * j + 2 * tig;
        pf[4 * j] = to_f32(P[r0 * 64 + c]);
        pf[4 * j + 1] = to_f32(P[r0 * 64 + c + 1]);
        pf[4 * j + 2] = to_f32(P[(r0 + 8) * 64 + c]);
        pf[4 * j + 3] = to_f32(P[(r0 + 8) * 64 + c + 1]);
    }
    unsigned a[4][4];
    to_afrag(pf, a);
    float o[128];
    zero(o);
    fence_regs(o);
    gemm_pv(o, a, sV);
    wg_wait<0>();
    fence_regs(o);
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int c = 8 * j + 2 * tig;
        C2[r0 * 256 + c] = o[4 * j];
        C2[r0 * 256 + c + 1] = o[4 * j + 1];
        C2[(r0 + 8) * 256 + c] = o[4 * j + 2];
        C2[(r0 + 8) * 256 + c + 1] = o[4 * j + 3];
    }
    zero(o);
    fence_regs(o);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        wg::SS<256, 1, 1>::run(o, desc(sT + kk * 2048, 8192, 1024), desc(sV + kk * 2048, 64 * 128, 1024), 1);
    }
    wg_commit();
    wg_wait<0>();
    fence_regs(o);
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int c = 8 * j + 2 * tig;
        C3[r0 * 256 + c] = o[4 * j];
        C3[r0 * 256 + c + 1] = o[4 * j + 1];
        C3[(r0 + 8) * 256 + c] = o[4 * j + 2];
        C3[(r0 + 8) * 256 + c + 1] = o[4 * j + 3];
    }
}

}  // namespace mqa
