// MoE router: scoring, top-k selection with distinct experts, weight normalisation and
// routed scale (forward), and the gradient to the router logits (backward).
//
// One warp per token; the token's E scores live in shared memory.
//   score_fn: 0 softmax, 1 sigmoid, 2 sqrt(softplus), 3 identity (score = logit)
//   key_e   = bias ? score_e + bias_e : logit_e      (every score_fn is monotone in the
//             logit, so without a bias selecting on logits equals selecting on scores and
//             avoids ties created by FP32 saturation, e.g. sigmoid -> 1.0)
//   select  : k rounds of warp argmax over experts not yet taken; NaN keys count as
//             -inf; equal keys -> lower expert index first. Slots come out in selection
//             order (best first). Always k distinct experts in [0, E).
//   weights : w_j = score[idx_j]; if norm: w_j /= (sum_j w_j + eps); w_j *= scale
//   fixed   : when `fixed` (I32 [T,k]) is non-null, the selection is taken from it
//             (DeepSeek hash layers, checks with the selection held fixed).
// Backward, per token (g_j = dweights_j * scale):
//   norm: S = sum_j s_j + eps, ds_j = g_j / S - (sum_i g_i s_i) / S^2; else ds_j = g_j
//   dscore_e = extra_e (optional [T,E], e.g. an aux loss on the probabilities) + sum_j [idx_j == e] ds_j
//   softmax: dl_e = p_e (dscore_e - sum_i dscore_i p_i); sigmoid: dl_e = dscore_e s_e (1 - s_e)
//   sqrtsoftplus: ds/dl = sigmoid(l) / (2 s) = -expm1(-s^2) / (2 s)  (from s alone); identity: dl = dscore
#include "common/kestrel.cuh"
using namespace kst;

#define ROUTER_WARPS 4

__device__ __forceinline__ float score_of(int fn, float l, float mx, float inv_sum) {
    switch (fn) {
        case 0: return __expf(l - mx) * inv_sum;
        case 1: return 1.0f / (1.0f + __expf(-l));
        case 2: {
            const float sp = l > 20.0f ? l : log1pf(__expf(l));
            return sqrtf(sp);
        }
        default: return l;
    }
}

__device__ __forceinline__ bool better(float ka, int ia, float kb, int ib) {
    return ka > kb || (ka == kb && ia < ib);
}

template <typename T>
__device__ void topk_impl(const T* __restrict__ logits, const float* __restrict__ bias, const int* __restrict__ fixed,
                          int* __restrict__ idx_out, float* __restrict__ w_out, float* __restrict__ scores_out,
                          int Tn, int E, int K, int fn, int norm, float eps, float scale) {
    extern __shared__ float smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = blockIdx.x * ROUTER_WARPS + warp;
    if (t >= Tn) return;
    float* key = smem + warp * 2 * E;
    float* sc = key + E;
    const T* lrow = logits + (i64)t * E;
    float mx = -__int_as_float(0x7f800000);
    for (int e = lane; e < E; e += 32) {
        const float l = to_f32(lrow[e]);
        sc[e] = l;
        mx = fmaxf(mx, l);
    }
    mx = warp_max(mx);
    float inv = 1.0f;
    if (fn == 0) {
        float s = 0.0f;
        for (int e = lane; e < E; e += 32) s += __expf(sc[e] - mx);
        inv = 1.0f / warp_sum(s);
    }
    float* srow = scores_out + (i64)t * E;
    for (int e = lane; e < E; e += 32) {
        const float l = sc[e];
        const float s = score_of(fn, l, mx, inv);
        float k = bias ? s + bias[e] : l;
        if (k != k) k = -__int_as_float(0x7f800000);
        sc[e] = s;
        key[e] = k;
        srow[e] = s;
    }
    __syncwarp();
    // Selection: a taken expert's key becomes NaN, which never compares as a candidate.
    float wsum = 0.0f;
    for (int j = 0; j < K; ++j) {
        int best_i;
        if (fixed) {
            best_i = fixed[(i64)t * K + j];
        } else {
            float bk = 0.0f;
            int bi = -1;
            for (int e = lane; e < E; e += 32) {
                const float k = key[e];
                if (k == k && (bi < 0 || better(k, e, bk, bi))) {
                    bk = k;
                    bi = e;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ok = __shfl_xor_sync(0xffffffffu, bk, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (oi >= 0 && (bi < 0 || better(ok, oi, bk, bi))) {
                    bk = ok;
                    bi = oi;
                }
            }
            best_i = bi;
            __syncwarp();
            if (lane == 0) key[best_i] = __int_as_float(0x7fc00000);
            __syncwarp();
        }
        const float w = sc[best_i];
        wsum += w;
        if (lane == 0) {
            idx_out[(i64)t * K + j] = best_i;
            w_out[(i64)t * K + j] = w;
        }
    }
    __syncwarp();
    const float denom = norm ? (wsum + eps) : 1.0f;
    for (int j = lane; j < K; j += 32) w_out[(i64)t * K + j] = w_out[(i64)t * K + j] / denom * scale;
}

extern "C" __global__ void moe_topk_f32(const float* logits, const float* bias, const int* fixed, int* idx, float* w,
                                        float* scores, int Tn, int E, int K, int fn, int norm, float eps, float scale) {
    topk_impl<float>(logits, bias, fixed, idx, w, scores, Tn, E, K, fn, norm, eps, scale);
}
extern "C" __global__ void moe_topk_bf16(const bf16_t* logits, const float* bias, const int* fixed, int* idx, float* w,
                                         float* scores, int Tn, int E, int K, int fn, int norm, float eps, float scale) {
    topk_impl<bf16_t>(logits, bias, fixed, idx, w, scores, Tn, E, K, fn, norm, eps, scale);
}

template <typename T>
__device__ void topk_bwd_impl(const float* __restrict__ scores, const int* __restrict__ idx, const float* __restrict__ dw,
                              const float* __restrict__ extra, T* __restrict__ dlogits, int Tn, int E, int K, int fn,
                              int norm, float eps, float scale) {
    extern __shared__ float smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = blockIdx.x * ROUTER_WARPS + warp;
    if (t >= Tn) return;
    float* ds = smem + warp * E;
    const float* srow = scores + (i64)t * E;
    const int* irow = idx + (i64)t * K;
    const float* drow = dw + (i64)t * K;
    for (int e = lane; e < E; e += 32) ds[e] = extra ? extra[(i64)t * E + e] : 0.0f;
    float S = 0.0f, GS = 0.0f;
    for (int j = lane; j < K; j += 32) {
        const float s = srow[irow[j]];
        S += s;
        GS += drow[j] * scale * s;
    }
    S = warp_sum(S) + eps;
    GS = warp_sum(GS);
    __syncwarp();
    if (lane == 0) {
        for (int j = 0; j < K; ++j) {  // serial: experts are distinct, order fixed
            const float g = drow[j] * scale;
            ds[irow[j]] += norm ? (g / S - GS / (S * S)) : g;
        }
    }
    __syncwarp();
    float dot = 0.0f;
    if (fn == 0) {
        for (int e = lane; e < E; e += 32) dot += ds[e] * srow[e];
        dot = warp_sum(dot);
    }
    T* out = dlogits + (i64)t * E;
    for (int e = lane; e < E; e += 32) {
        const float s = srow[e], g = ds[e];
        float d;
        switch (fn) {
            case 0: d = s * (g - dot); break;
            case 1: d = g * s * (1.0f - s); break;
            case 2: d = s > 0.0f ? g * (-expm1f(-s * s)) / (2.0f * s) : 0.0f; break;
            default: d = g;
        }
        out[e] = from_f32<T>(d);
    }
}

extern "C" __global__ void moe_topk_bwd_f32(const float* scores, const int* idx, const float* dw, const float* extra,
                                            float* dlogits, int Tn, int E, int K, int fn, int norm, float eps, float scale) {
    topk_bwd_impl<float>(scores, idx, dw, extra, dlogits, Tn, E, K, fn, norm, eps, scale);
}
extern "C" __global__ void moe_topk_bwd_bf16(const float* scores, const int* idx, const float* dw, const float* extra,
                                             bf16_t* dlogits, int Tn, int E, int K, int fn, int norm, float eps, float scale) {
    topk_bwd_impl<bf16_t>(scores, idx, dw, extra, dlogits, Tn, E, K, fn, norm, eps, scale);
}
