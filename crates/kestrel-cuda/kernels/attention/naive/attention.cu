// Pieces of the reference ("naive") attention: masked softmax over materialised scores
// and the head merge/split. The products QK^T, PV and their gradients run in cuBLAS.
//
// Mask: query q of batch row b sees keys k with doc_start[b, q] <= k <= q (causal, and
// never across a document boundary in a packed row).
#include "common/kestrel.cuh"
using namespace kst;

// scores F32 [B*H, S, S] (unscaled) -> P T [B*H, S, S], masked entries exactly 0.
template <typename T>
__device__ __forceinline__ void attn_softmax_fwd_impl(const float* __restrict__ scores, T* __restrict__ P,
                                                      const int* __restrict__ doc_start, int H, int S, float scale) {
    __shared__ float scratch[32];
    const i64 row = blockIdx.x;
    const i64 bh = row / S;
    const int q = (int)(row - bh * S);
    const i64 b = bh / H;
    const int lo = doc_start[b * S + q];
    const float* sr = scores + row * S;
    T* pr = P + row * S;
    float m = -__int_as_float(0x7f800000);
    for (int k = lo + threadIdx.x; k <= q; k += blockDim.x) m = fmaxf(m, sr[k] * scale);
    m = block_max(m, scratch);
    float sum = 0.0f;
    for (int k = lo + threadIdx.x; k <= q; k += blockDim.x) sum += __expf(sr[k] * scale - m);
    sum = block_sum(sum, scratch);
    const float inv = 1.0f / sum;
    for (int k = threadIdx.x; k < S; k += blockDim.x)
        pr[k] = from_f32<T>((k >= lo && k <= q) ? __expf(sr[k] * scale - m) * inv : 0.0f);
}

// In place: P (T) is replaced by dS = P * (dP - sum_k P dP) * scale, the gradient of the
// unscaled scores.
template <typename T>
__device__ __forceinline__ void attn_softmax_bwd_impl(T* __restrict__ P, const float* __restrict__ dP, int S,
                                                      float scale) {
    __shared__ float scratch[32];
    const i64 row = blockIdx.x;
    T* pr = P + row * S;
    const float* dr = dP + row * S;
    float dot = 0.0f;
    for (int k = threadIdx.x; k < S; k += blockDim.x) dot = fmaf(to_f32(pr[k]), dr[k], dot);
    dot = block_sum(dot, scratch);
    for (int k = threadIdx.x; k < S; k += blockDim.x) {
        const float p = to_f32(pr[k]);
        pr[k] = from_f32<T>(p * (dr[k] - dot) * scale);
    }
}

// [B, H, S, Dh] <-> [B*S, H*Dh]; one block per token.
template <typename T>
__device__ __forceinline__ void attn_merge_impl(const T* __restrict__ O, T* __restrict__ out, int H, int S, int Dh) {
    const i64 t = blockIdx.x, b = t / S, s = t - b * S;
    for (int idx = threadIdx.x; idx < H * Dh; idx += blockDim.x) {
        const int h = idx / Dh, i = idx - h * Dh;
        out[t * H * Dh + idx] = O[((b * H + h) * S + s) * Dh + i];
    }
}
template <typename T>
__device__ __forceinline__ void attn_split_impl(const T* __restrict__ in, T* __restrict__ O, int H, int S, int Dh) {
    const i64 t = blockIdx.x, b = t / S, s = t - b * S;
    for (int idx = threadIdx.x; idx < H * Dh; idx += blockDim.x) {
        const int h = idx / Dh, i = idx - h * Dh;
        O[((b * H + h) * S + s) * Dh + i] = in[t * H * Dh + idx];
    }
}

#define ATTN_ENTRY(SUF, T)                                                                                       \
    extern "C" __global__ void attn_softmax_fwd_##SUF(const float* sc, T* P, const int* ds, int H, int S,       \
                                                      float scale) {                                           \
        attn_softmax_fwd_impl<T>(sc, P, ds, H, S, scale);                                                       \
    }                                                                                                          \
    extern "C" __global__ void attn_softmax_bwd_##SUF(T* P, const float* dP, int S, float scale) {             \
        attn_softmax_bwd_impl<T>(P, dP, S, scale);                                                              \
    }                                                                                                          \
    extern "C" __global__ void attn_merge_##SUF(const T* O, T* out, int H, int S, int Dh) {                    \
        attn_merge_impl<T>(O, out, H, S, Dh);                                                                   \
    }                                                                                                          \
    extern "C" __global__ void attn_split_##SUF(const T* in, T* O, int H, int S, int Dh) {                     \
        attn_split_impl<T>(in, O, H, S, Dh);                                                                    \
    }
ATTN_ENTRY(f32, float)
ATTN_ENTRY(bf16, bf16_t)
