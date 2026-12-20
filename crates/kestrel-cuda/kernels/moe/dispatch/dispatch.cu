// MoE dispatch (token -> expert-contiguous rows) and combine (rows -> tokens).
//
// A slot s = t*K + j is token t's j-th selected expert idx[s]. Dispatch is a stable
// counting sort of slots by expert: rows of expert e are offsets[e]..offsets[e+1], in
// increasing slot order (token order, then selection order), so the layout is fully
// deterministic. Three launches:
//   moe_hist  : per chunk of CHUNK slots, per-expert counts -> base[c*E + e]
//   moe_scan  : per expert, prefix over chunks (base becomes the chunk's start within the
//               expert), counts[e], and the exclusive prefix offsets[0..E]
//   moe_place : one warp per chunk walks its slots in order; __match_any_sync ranks equal
//               experts within each 32-slot step -> row_of_slot[s], slot_of_row[r]
// Gather / combine and their backward passes are row- or token-parallel with no atomics:
//   gather     : xp[r] = x[t(r)] (* w[s(r)] when weighting the input, Llama 4)
//   gather_bwd : dx[t] (+)= sum_j c_j dxp[row_of_slot[t*K+j]], c_j = w (input weighting) or 1;
//                input weighting also gives dw[t,j] = <dxp[r], x[t]>
//   combine    : y[t] = sum_j c_j yp[row_of_slot[t*K+j]] (+ g_t * s[t]),
//                c_j = w (output weighting) or 1; g_t = sigmoid(gate[t]) or 1 when s given
//   combine_bwd: dyp[r] = c dy[t]; output weighting: dw[t,j] = <dy[t], yp[r]>
//   shared_bwd : ds[t] = g_t dy[t], dgate[t] = g_t (1 - g_t) <dy[t], s[t]> (both dtype T)
// Sums over j run in slot order in FP32.
#include "common/kestrel.cuh"
using namespace kst;

#define CHUNK 512

extern "C" __global__ void moe_hist(const int* __restrict__ idx, int* __restrict__ base, int n_slots, int E) {
    extern __shared__ int h[];
    for (int e = threadIdx.x; e < E; e += blockDim.x) h[e] = 0;
    __syncthreads();
    const int c = blockIdx.x;
    const int lo = c * CHUNK, hi = min(lo + CHUNK, n_slots);
    for (int s = lo + threadIdx.x; s < hi; s += blockDim.x) atomicAdd(&h[idx[s]], 1);
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x) base[(i64)c * E + e] = h[e];
}

// One block of 1024 threads.
extern "C" __global__ void moe_scan(int* __restrict__ base, int* __restrict__ counts, int* __restrict__ offsets,
                                    int n_chunks, int E) {
    __shared__ int part[1024];
    __shared__ int carry;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        int run = 0;
        for (int c = 0; c < n_chunks; ++c) {
            const int v = base[(i64)c * E + e];
            base[(i64)c * E + e] = run;
            run += v;
        }
        counts[e] = run;
    }
    __syncthreads();
    if (threadIdx.x == 0) carry = 0;
    __syncthreads();
    for (int e0 = 0; e0 < E; e0 += blockDim.x) {
        const int e = e0 + threadIdx.x;
        const int v = e < E ? counts[e] : 0;
        part[threadIdx.x] = v;
        __syncthreads();
        for (int o = 1; o < blockDim.x; o <<= 1) {  // Hillis-Steele inclusive scan
            const int add = threadIdx.x >= o ? part[threadIdx.x - o] : 0;
            __syncthreads();
            part[threadIdx.x] += add;
            __syncthreads();
        }
        if (e < E) offsets[e] = carry + part[threadIdx.x] - v;
        __syncthreads();
        if (threadIdx.x == blockDim.x - 1) carry += part[threadIdx.x];
        __syncthreads();
    }
    if (threadIdx.x == 0) offsets[E] = carry;
}

// One warp (32 threads) per chunk.
extern "C" __global__ void moe_place(const int* __restrict__ idx, const int* __restrict__ base,
                                     const int* __restrict__ offsets, int* __restrict__ row_of_slot,
                                     int* __restrict__ slot_of_row, int n_slots, int E) {
    extern __shared__ int run[];
    const int lane = threadIdx.x;
    for (int e = lane; e < E; e += 32) run[e] = 0;
    __syncwarp();
    const int c = blockIdx.x;
    const int lo = c * CHUNK, hi = min(lo + CHUNK, n_slots);
    const unsigned lt = (1u << lane) - 1u;
    for (int s0 = lo; s0 < hi; s0 += 32) {
        const int s = s0 + lane;
        const bool on = s < hi;
        const unsigned active = __ballot_sync(0xffffffffu, on);
        const int e = on ? idx[s] : -1 - lane;  // inactive lanes never match anyone
        const unsigned peers = __match_any_sync(0xffffffffu, e);
        if (on) {
            const int rank = __popc(peers & lt);
            const int r = offsets[e] + base[(i64)c * E + e] + run[e] + rank;
            row_of_slot[s] = r;
            slot_of_row[r] = s;
        }
        __syncwarp();
        if (on && (peers & lt) == 0) run[e] += __popc(peers & active);
        __syncwarp();
    }
}

template <typename T>
__device__ __forceinline__ void gather_impl(const T* __restrict__ x, const int* __restrict__ slot_of_row,
                                            const float* __restrict__ w, T* __restrict__ xp, int R, int K, int D) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const int s = slot_of_row[r];
    const T* src = x + (i64)(s / K) * D;
    T* dst = xp + (i64)r * D;
    if (w) {
        const float c = w[s];
        for (int i = threadIdx.x; i < D; i += blockDim.x) dst[i] = from_f32<T>(to_f32(src[i]) * c);
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) dst[i] = src[i];
    }
}

extern "C" __global__ void moe_gather_f32(const float* x, const int* sor, const float* w, float* xp, int R, int K, int D) {
    gather_impl<float>(x, sor, w, xp, R, K, D);
}
extern "C" __global__ void moe_gather_bf16(const bf16_t* x, const int* sor, const float* w, bf16_t* xp, int R, int K, int D) {
    gather_impl<bf16_t>(x, sor, w, xp, R, K, D);
}

// One block per token. dx is F32 (accumulated when `acc`). `x` only read when dw != null.
template <typename T>
__device__ __forceinline__ void gather_bwd_impl(const T* __restrict__ dxp, const int* __restrict__ row_of_slot,
                                                const float* __restrict__ w, const T* __restrict__ x,
                                                float* __restrict__ dw, float* __restrict__ dx, int Tn, int K, int D,
                                                int acc) {
    __shared__ float scratch[32];
    const int t = blockIdx.x;
    if (t >= Tn) return;
    float* out = dx + (i64)t * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float a = acc ? out[i] : 0.0f;
        for (int j = 0; j < K; ++j) {
            const int r = row_of_slot[(i64)t * K + j];
            const float v = to_f32(dxp[(i64)r * D + i]);
            a += w ? w[(i64)t * K + j] * v : v;
        }
        out[i] = a;
    }
    if (dw) {
        for (int j = 0; j < K; ++j) {
            const int r = row_of_slot[(i64)t * K + j];
            float p = 0.0f;
            for (int i = threadIdx.x; i < D; i += blockDim.x) p += to_f32(dxp[(i64)r * D + i]) * to_f32(x[(i64)t * D + i]);
            p = block_sum(p, scratch);
            if (threadIdx.x == 0) dw[(i64)t * K + j] = p;
        }
    }
}

extern "C" __global__ void moe_gather_bwd_f32(const float* dxp, const int* ros, const float* w, const float* x, float* dw,
                                              float* dx, int Tn, int K, int D, int acc) {
    gather_bwd_impl<float>(dxp, ros, w, x, dw, dx, Tn, K, D, acc);
}
extern "C" __global__ void moe_gather_bwd_bf16(const bf16_t* dxp, const int* ros, const float* w, const bf16_t* x,
                                               float* dw, float* dx, int Tn, int K, int D, int acc) {
    gather_bwd_impl<bf16_t>(dxp, ros, w, x, dw, dx, Tn, K, D, acc);
}

// One block per token. y has the dtype of yp; s (shared output) optional, gate optional (F32 logits).
template <typename T>
__device__ __forceinline__ void combine_impl(const T* __restrict__ yp, const int* __restrict__ row_of_slot,
                                             const float* __restrict__ w, const T* __restrict__ s,
                                             const float* __restrict__ gate, T* __restrict__ y, int Tn, int K, int D) {
    const int t = blockIdx.x;
    if (t >= Tn) return;
    const float g = gate ? 1.0f / (1.0f + __expf(-gate[t])) : 1.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float a = 0.0f;
        for (int j = 0; j < K; ++j) {
            const int r = row_of_slot[(i64)t * K + j];
            const float v = to_f32(yp[(i64)r * D + i]);
            a += w ? w[(i64)t * K + j] * v : v;
        }
        if (s) a += g * to_f32(s[(i64)t * D + i]);
        y[(i64)t * D + i] = from_f32<T>(a);
    }
}

extern "C" __global__ void moe_combine_f32(const float* yp, const int* ros, const float* w, const float* s,
                                           const float* gate, float* y, int Tn, int K, int D) {
    combine_impl<float>(yp, ros, w, s, gate, y, Tn, K, D);
}
extern "C" __global__ void moe_combine_bf16(const bf16_t* yp, const int* ros, const float* w, const bf16_t* s,
                                            const float* gate, bf16_t* y, int Tn, int K, int D) {
    combine_impl<bf16_t>(yp, ros, w, s, gate, y, Tn, K, D);
}

// One block per row.
template <typename T>
__device__ __forceinline__ void combine_bwd_impl(const T* __restrict__ dy, const T* __restrict__ yp,
                                                 const int* __restrict__ slot_of_row, const float* __restrict__ w,
                                                 T* __restrict__ dyp, float* __restrict__ dw, int R, int K, int D) {
    __shared__ float scratch[32];
    const int r = blockIdx.x;
    if (r >= R) return;
    const int s = slot_of_row[r];
    const T* src = dy + (i64)(s / K) * D;
    T* dst = dyp + (i64)r * D;
    if (!w) {
        for (int i = threadIdx.x; i < D; i += blockDim.x) dst[i] = src[i];
        return;
    }
    const float c = w[s];
    float p = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float g = to_f32(src[i]);
        dst[i] = from_f32<T>(g * c);
        p += g * to_f32(yp[(i64)r * D + i]);
    }
    p = block_sum(p, scratch);
    if (threadIdx.x == 0) dw[s] = p;
}

extern "C" __global__ void moe_combine_bwd_f32(const float* dy, const float* yp, const int* sor, const float* w,
                                               float* dyp, float* dw, int R, int K, int D) {
    combine_bwd_impl<float>(dy, yp, sor, w, dyp, dw, R, K, D);
}
extern "C" __global__ void moe_combine_bwd_bf16(const bf16_t* dy, const bf16_t* yp, const int* sor, const float* w,
                                                bf16_t* dyp, float* dw, int R, int K, int D) {
    combine_bwd_impl<bf16_t>(dy, yp, sor, w, dyp, dw, R, K, D);
}

// One block per token: ds = g dy (dtype T), dgate (F32, gated only).
template <typename T>
__device__ __forceinline__ void shared_bwd_impl(const T* __restrict__ dy, const T* __restrict__ s,
                                                const float* __restrict__ gate, T* __restrict__ ds,
                                                T* __restrict__ dgate, int Tn, int D) {
    __shared__ float scratch[32];
    const int t = blockIdx.x;
    if (t >= Tn) return;
    const float g = 1.0f / (1.0f + __expf(-gate[t]));
    float p = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = to_f32(dy[(i64)t * D + i]);
        ds[(i64)t * D + i] = from_f32<T>(g * d);
        p += d * to_f32(s[(i64)t * D + i]);
    }
    p = block_sum(p, scratch);
    if (threadIdx.x == 0) dgate[t] = from_f32<T>(p * g * (1.0f - g));
}

extern "C" __global__ void moe_shared_bwd_f32(const float* dy, const float* s, const float* gate, float* ds,
                                              float* dgate, int Tn, int D) {
    shared_bwd_impl<float>(dy, s, gate, ds, dgate, Tn, D);
}
extern "C" __global__ void moe_shared_bwd_bf16(const bf16_t* dy, const bf16_t* s, const float* gate, bf16_t* ds,
                                               bf16_t* dgate, int Tn, int D) {
    shared_bwd_impl<bf16_t>(dy, s, gate, ds, dgate, Tn, D);
}

// ----- BF16 variants with 16-byte accesses (D % 8 == 0, 16-byte aligned rows) -----------
// Same math and per-element summation order as the scalar kernels (gather, combine, dyp and dx
// are bitwise equal); the dot products for dw are reduced in a different, still fixed, order.

__device__ __forceinline__ void unpack8(const uint4 v, float* f) {
    const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = __uint_as_float(w[i] << 16);
        f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

__device__ __forceinline__ uint4 pack8(const float* f) {
    unsigned w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = (unsigned)from_f32<bf16_t>(f[2 * i]) | ((unsigned)from_f32<bf16_t>(f[2 * i + 1]) << 16);
    return make_uint4(w[0], w[1], w[2], w[3]);
}

extern "C" __global__ void moe_gather_v8(const bf16_t* __restrict__ x, const int* __restrict__ slot_of_row,
                                         const float* __restrict__ w, bf16_t* __restrict__ xp, int R, int K, int D) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const int s = slot_of_row[r];
    const uint4* src = (const uint4*)(x + (i64)(s / K) * D);
    uint4* dst = (uint4*)(xp + (i64)r * D);
    const int n = D / 8;
    if (w) {
        const float c = w[s];
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            float f[8];
            unpack8(src[i], f);
#pragma unroll
            for (int q = 0; q < 8; ++q) f[q] *= c;
            dst[i] = pack8(f);
        }
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
    }
}

extern "C" __global__ void moe_combine_v8(const bf16_t* __restrict__ yp, const int* __restrict__ row_of_slot,
                                          const float* __restrict__ w, const bf16_t* __restrict__ s,
                                          const float* __restrict__ gate, bf16_t* __restrict__ y, int Tn, int K, int D) {
    const int t = blockIdx.x;
    if (t >= Tn) return;
    const float g = gate ? 1.0f / (1.0f + __expf(-gate[t])) : 1.0f;
    const int n = D / 8;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int j = 0; j < K; ++j) {
            const int r = row_of_slot[(i64)t * K + j];
            float v[8];
            unpack8(((const uint4*)(yp + (i64)r * D))[i], v);
            const float c = w ? w[(i64)t * K + j] : 1.0f;
#pragma unroll
            for (int q = 0; q < 8; ++q) a[q] += w ? c * v[q] : v[q];
        }
        if (s) {
            float v[8];
            unpack8(((const uint4*)(s + (i64)t * D))[i], v);
#pragma unroll
            for (int q = 0; q < 8; ++q) a[q] += g * v[q];
        }
        ((uint4*)(y + (i64)t * D))[i] = pack8(a);
    }
}

extern "C" __global__ void moe_combine_bwd_v8(const bf16_t* __restrict__ dy, const bf16_t* __restrict__ yp,
                                              const int* __restrict__ slot_of_row, const float* __restrict__ w,
                                              bf16_t* __restrict__ dyp, float* __restrict__ dw, int R, int K, int D) {
    __shared__ float scratch[32];
    const int r = blockIdx.x;
    if (r >= R) return;
    const int s = slot_of_row[r];
    const uint4* src = (const uint4*)(dy + (i64)(s / K) * D);
    uint4* dst = (uint4*)(dyp + (i64)r * D);
    const int n = D / 8;
    if (!w) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
        return;
    }
    const float c = w[s];
    float p = 0.0f;
    const uint4* yr = (const uint4*)(yp + (i64)r * D);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float g[8], v[8], o[8];
        unpack8(src[i], g);
        unpack8(yr[i], v);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            o[q] = g[q] * c;
            p += g[q] * v[q];
        }
        dst[i] = pack8(o);
    }
    p = block_sum(p, scratch);
    if (threadIdx.x == 0) dw[s] = p;
}

extern "C" __global__ void moe_gather_bwd_v8(const bf16_t* __restrict__ dxp, const int* __restrict__ row_of_slot,
                                             const float* __restrict__ w, const bf16_t* __restrict__ x,
                                             float* __restrict__ dw, float* __restrict__ dx, int Tn, int K, int D,
                                             int acc) {
    __shared__ float scratch[32];
    const int t = blockIdx.x;
    if (t >= Tn) return;
    float4* out = (float4*)(dx + (i64)t * D);
    const int n = D / 8;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float a[8];
        if (acc) {
            const float4 lo = out[2 * i], hi = out[2 * i + 1];
            a[0] = lo.x; a[1] = lo.y; a[2] = lo.z; a[3] = lo.w;
            a[4] = hi.x; a[5] = hi.y; a[6] = hi.z; a[7] = hi.w;
        } else {
#pragma unroll
            for (int q = 0; q < 8; ++q) a[q] = 0.0f;
        }
        for (int j = 0; j < K; ++j) {
            const int r = row_of_slot[(i64)t * K + j];
            float v[8];
            unpack8(((const uint4*)(dxp + (i64)r * D))[i], v);
            const float c = w ? w[(i64)t * K + j] : 1.0f;
#pragma unroll
            for (int q = 0; q < 8; ++q) a[q] += w ? c * v[q] : v[q];
        }
        out[2 * i] = make_float4(a[0], a[1], a[2], a[3]);
        out[2 * i + 1] = make_float4(a[4], a[5], a[6], a[7]);
    }
    if (dw) {
        for (int j = 0; j < K; ++j) {
            const int r = row_of_slot[(i64)t * K + j];
            float p = 0.0f;
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                float v[8], xv[8];
                unpack8(((const uint4*)(dxp + (i64)r * D))[i], v);
                unpack8(((const uint4*)(x + (i64)t * D))[i], xv);
#pragma unroll
                for (int q = 0; q < 8; ++q) p += v[q] * xv[q];
            }
            p = block_sum(p, scratch);
            if (threadIdx.x == 0) dw[(i64)t * K + j] = p;
        }
    }
}
