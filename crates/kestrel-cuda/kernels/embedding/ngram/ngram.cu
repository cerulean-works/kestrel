// Hashed n-gram embedding lookups (C018), shared by Qwen4's PLE n-gram embedding and
// DeepSeek's Engram. Both hash the current token and the previous n-1 tokens *of the same
// document* (earlier slots are padded with a pad id) by multiply-XOR, take the running
// value modulo one prime per (n-gram order, head) and add per-head offsets:
//
//   ctx[t,k]   = positions[t] >= k ? map(tokens[t-k]) : pad          k = 0..N-1
//   mixed_n    = XOR_{k<n} ctx[t,k] * mult[k]                        n = 2..N (u64, wraps)
//   ids[t,(n-2)*H+h] = mixed_n % mod[(n-2)*H+h] + off[(n-2)*H+h]     (L = (N-1)*H lookups)
//
// gather:  out[t, l*W:(l+1)*W] = scale * table[ids[t,l]]   (concat, [T, L*W])
//          out[t, :]           = scale * sum_l table[ids[t,l]]   (sum, [T, W])
// backward: deterministic scatter-add of dout rows into dense dtable [V, W] F32 or into
//          compact rows [U, W] F32 (one per distinct id). Positions p = t*L + l are grouped
//          by id on the host (sorted by (id, p)); a warp sums one group in position order.
//          Groups longer than `chunk` (hot rows) are split: one warp per chunk writes a
//          partial, then one warp per hot id adds its partials in chunk order.
// Out-of-range ids give zero rows and are skipped in backward. W % 4 == 0, W <= 512.
#include "common/kestrel.cuh"
using namespace kst;
typedef unsigned long long u64;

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

__device__ __forceinline__ int ctx_token(const int* __restrict__ tokens, const int* __restrict__ positions,
                                         const int* __restrict__ map, i64 t, int k, int pad) {
    if (positions[t] < k) return pad;
    const int v = tokens[t - k];
    return map ? map[v] : v;
}

extern "C" __global__ void ngram_contexts(const int* __restrict__ tokens, const int* __restrict__ positions,
                                          const int* __restrict__ map, int* __restrict__ ctx, i64 T, int N,
                                          int pad) {
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < T * N; i += (i64)gridDim.x * blockDim.x) {
        const i64 t = i / N;
        ctx[i] = ctx_token(tokens, positions, map, t, (int)(i - t * N), pad);
    }
}

extern "C" __global__ void ngram_hash(const int* __restrict__ tokens, const int* __restrict__ positions,
                                      const int* __restrict__ map, const u64* __restrict__ mult,
                                      const u64* __restrict__ mod, const u64* __restrict__ off, int* __restrict__ ids,
                                      i64 T, int N, int H, int pad) {
    const int L = (N - 1) * H;
    for (i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x; t < T; t += (i64)gridDim.x * blockDim.x) {
        u64 m = (u64)(long long)ctx_token(tokens, positions, map, t, 0, pad) * mult[0];
        for (int n = 2; n <= N; ++n) {
            m ^= (u64)(long long)ctx_token(tokens, positions, map, t, n - 1, pad) * mult[n - 1];
            for (int h = 0; h < H; ++h) {
                const int j = (n - 2) * H + h;
                ids[t * L + j] = (int)(m % mod[j] + off[j]);
            }
        }
    }
}

// ---------------------------------------------------------------- gather
template <typename TT, typename OT>
__device__ __forceinline__ void gather_impl(const int* __restrict__ ids, const TT* __restrict__ table,
                                            OT* __restrict__ out, i64 T, int L, int W, i64 V, int sum, float scale) {
    const int W4 = W >> 2;
    const i64 rows = sum ? T : T * L;
    for (i64 q = (i64)blockIdx.x * blockDim.x + threadIdx.x; q < rows * W4; q += (i64)gridDim.x * blockDim.x) {
        const i64 row = q / W4;
        const int c = (int)(q - row * W4) * 4;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int n = sum ? L : 1;
        const i64 first = sum ? row * L : row;
        for (int l = 0; l < n; ++l) {
            const int id = ids[first + l];
            if (id >= 0 && id < V) {
                float v[4];
                ld4(table + (i64)id * W + c, v);
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[k] += v[k];
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[k] *= scale;
        st4(out + row * W + c, acc);
    }
}

// ---------------------------------------------------------------- backward
#define NG_MAXJ 4  // W <= 128 * NG_MAXJ

// One warp sums the dout rows of positions order[lo..hi) in order. Lane covers columns
// lane*4 + 128*j.
template <typename GT>
__device__ __forceinline__ void warp_rows(const GT* __restrict__ dout, const int* __restrict__ order, int lo, int hi,
                                          int W, int L, int sum, float acc[NG_MAXJ][4]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int j = 0; j < NG_MAXJ; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[j][k] = 0.0f;
#pragma unroll 4
    for (int i = lo; i < hi; ++i) {
        const int p = order[i];
        const GT* row = dout + (i64)(sum ? p / L : p) * W;
#pragma unroll
        for (int j = 0; j < NG_MAXJ; ++j) {
            const int c = lane * 4 + 128 * j;
            if (c < W) {
                float v[4];
                ld4(row + c, v);
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[j][k] += v[k];
            }
        }
    }
}

__device__ __forceinline__ void warp_store(float* __restrict__ dst, int W, int accumulate, float scale,
                                           const float acc[NG_MAXJ][4]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int j = 0; j < NG_MAXJ; ++j) {
        const int c = lane * 4 + 128 * j;
        if (c < W) {
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (accumulate) ld4(dst + c, v);
#pragma unroll
            for (int k = 0; k < 4; ++k) v[k] += scale * acc[j][k];
            st4(dst + c, v);
        }
    }
}

// Warp per distinct id whose group has <= chunk positions (all when chunk == 0).
// sparse: rows[u] = scale*sum; dense: dtable[uniq[u]] += scale*sum.
template <typename GT>
__device__ __forceinline__ void bwd_direct_impl(const int* __restrict__ uniq, const int* __restrict__ offsets,
                                                const int* __restrict__ order, const GT* __restrict__ dout,
                                                float* __restrict__ dst, int sparse, int n_uniq, int W, int L,
                                                int sum, int chunk, float scale) {
    const int u = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (u >= n_uniq) return;
    const int lo = offsets[u], hi = offsets[u + 1];
    if (chunk > 0 && hi - lo > chunk) return;
    float acc[NG_MAXJ][4];
    warp_rows(dout, order, lo, hi, W, L, sum, acc);
    float* row = dst + (i64)(sparse ? u : uniq[u]) * W;
    warp_store(row, W, !sparse, scale, acc);
}

// Warp per chunk of a hot group: partial[c] = sum of its rows (unscaled).
template <typename GT>
__device__ __forceinline__ void bwd_chunks_impl(const int* __restrict__ clo, const int* __restrict__ chi,
                                                const int* __restrict__ order, const GT* __restrict__ dout,
                                                float* __restrict__ partial, int n_chunks, int W, int L, int sum) {
    const int c = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (c >= n_chunks) return;
    float acc[NG_MAXJ][4];
    warp_rows(dout, order, clo[c], chi[c], W, L, sum, acc);
    warp_store(partial + (i64)c * W, W, 0, 1.0f, acc);
}

// Block per hot id: warp w adds its contiguous share of the id's chunk partials
// hot_c[h]..hot_c[h+1] in order, then warp 0 adds the warps' sums in warp order.
#define NG_HOT_WARPS 16
extern "C" __global__ void ngram_bwd_hot(const int* __restrict__ hot_u, const int* __restrict__ hot_c,
                                         const int* __restrict__ uniq, const float* __restrict__ partial,
                                         float* __restrict__ dst, int sparse, int n_hot, int W, float scale) {
    __shared__ float red[NG_HOT_WARPS * 128 * NG_MAXJ];
    const int h = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    const int c0 = hot_c[h], c1 = hot_c[h + 1];
    const int per = (c1 - c0 + warps - 1) / warps;
    const int lo = min(c1, c0 + warp * per), hi = min(c1, lo + per);
    float acc[NG_MAXJ][4];
#pragma unroll
    for (int j = 0; j < NG_MAXJ; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[j][k] = 0.0f;
#pragma unroll 4
    for (int c = lo; c < hi; ++c) {
#pragma unroll
        for (int j = 0; j < NG_MAXJ; ++j) {
            const int col = lane * 4 + 128 * j;
            if (col < W) {
                float v[4];
                ld4(partial + (i64)c * W + col, v);
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[j][k] += v[k];
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NG_MAXJ; ++j) {
        const int col = lane * 4 + 128 * j;
        if (col < W) st4(red + warp * W + col, acc[j]);
    }
    __syncthreads();
    if (warp != 0) return;
    for (int w = 1; w < warps; ++w) {
#pragma unroll
        for (int j = 0; j < NG_MAXJ; ++j) {
            const int col = lane * 4 + 128 * j;
            if (col < W) {
                float v[4];
                ld4(red + w * W + col, v);
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[j][k] += v[k];
            }
        }
    }
    if (h >= n_hot) return;
    float* row = dst + (i64)(sparse ? hot_u[h] : uniq[hot_u[h]]) * W;
    warp_store(row, W, !sparse, scale, acc);
}

// ---------------------------------------------------------------- instantiations
#define NG_GATHER(TN, TT, ON, OT)                                                                             \
    extern "C" __global__ void ngram_gather_##TN##_##ON(const int* ids, const TT* table, OT* out, i64 T, int L, \
                                                         int W, i64 V, int sum, float scale) {                  \
        gather_impl<TT, OT>(ids, table, out, T, L, W, V, sum, scale);                                           \
    }
NG_GATHER(f32, float, f32, float)
NG_GATHER(f32, float, bf16, bf16_t)
NG_GATHER(bf16, bf16_t, f32, float)
NG_GATHER(bf16, bf16_t, bf16, bf16_t)

#define NG_BWD(GN, GT)                                                                                          \
    extern "C" __global__ void ngram_bwd_direct_##GN(const int* uniq, const int* offsets, const int* order,      \
                                                      const GT* dout, float* dst, int sparse, int n_uniq, int W,  \
                                                      int L, int sum, int chunk, float scale) {                   \
        bwd_direct_impl<GT>(uniq, offsets, order, dout, dst, sparse, n_uniq, W, L, sum, chunk, scale);           \
    }                                                                                                             \
    extern "C" __global__ void ngram_bwd_chunks_##GN(const int* clo, const int* chi, const int* order,           \
                                                      const GT* dout, float* partial, int n_chunks, int W, int L, \
                                                      int sum) {                                                  \
        bwd_chunks_impl<GT>(clo, chi, order, dout, partial, n_chunks, W, L, sum);                                \
    }
NG_BWD(f32, float)
NG_BWD(bf16, bf16_t)
