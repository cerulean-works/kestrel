// Rotary position embedding on q and k, fused with the head split
// [T, H*Dh] -> [B, H, S, Dh] that attention wants (v is only re-laid out).
//
// For i < rot (the rotated dims; rot = Dh for full RoPE, less for partial RoPE),
// half = rot/2, j = i mod half, c = cos[pos, j], s = sin[pos, j]:
//   i <  half: out_i = x_i * c - x_{i+half} * s
//   i >= half: out_i = x_i * c + x_{i-half} * s       (rotate_half form, as in HF)
// dims i >= rot pass through. Products and the sum are each rounded in FP32 (no FMA),
// matching PyTorch's separate ops; the result is stored as T.
// Backward applies the transposed rotation and the inverse re-layout.
#include "common/kestrel.cuh"
using namespace kst;

template <typename T>
__device__ __forceinline__ void rope_fwd_part(const T* __restrict__ x, T* __restrict__ X, int heads, int Dh, int rot,
                                              const float* __restrict__ cs, const float* __restrict__ sn, i64 t, i64 b,
                                              i64 s, i64 S) {
    const int half = rot >> 1;
    const T* xt = x + t * heads * Dh;
    for (int idx = threadIdx.x; idx < heads * Dh; idx += blockDim.x) {
        const int h = idx / Dh, i = idx - h * Dh;
        const float xi = to_f32(xt[idx]);
        float out = xi;
        if (i < rot) {
            if (i < half) {
                const float xp = to_f32(xt[h * Dh + i + half]);
                out = __fsub_rn(__fmul_rn(xi, cs[i]), __fmul_rn(xp, sn[i]));
            } else {
                const float xp = to_f32(xt[h * Dh + i - half]);
                out = __fadd_rn(__fmul_rn(xi, cs[i - half]), __fmul_rn(xp, sn[i - half]));
            }
        }
        X[((b * heads + h) * S + s) * Dh + i] = from_f32<T>(out);
    }
}

template <typename T>
__device__ __forceinline__ void rope_bwd_part(const T* __restrict__ dX, T* __restrict__ dx, int heads, int Dh, int rot,
                                              const float* __restrict__ cs, const float* __restrict__ sn, i64 t, i64 b,
                                              i64 s, i64 S) {
    const int half = rot >> 1;
    T* dxt = dx + t * heads * Dh;
    for (int idx = threadIdx.x; idx < heads * Dh; idx += blockDim.x) {
        const int h = idx / Dh, i = idx - h * Dh;
        const T* row = dX + ((b * heads + h) * S + s) * Dh;
        const float gi = to_f32(row[i]);
        float out = gi;
        if (i < rot) {
            if (i < half) {
                const float gp = to_f32(row[i + half]);
                out = __fadd_rn(__fmul_rn(gi, cs[i]), __fmul_rn(gp, sn[i]));
            } else {
                const float gp = to_f32(row[i - half]);
                out = __fsub_rn(__fmul_rn(gi, cs[i - half]), __fmul_rn(gp, sn[i - half]));
            }
        }
        dxt[idx] = from_f32<T>(out);
    }
}

// One block per token t = b*S + s. cos/sin: [max_pos, rot/2] F32; pos: [T] I32.
template <typename T>
__device__ __forceinline__ void rope_qkv_fwd_impl(const T* q, const T* k, const T* v, const float* cos_t,
                                                  const float* sin_t, const int* pos, T* Q, T* K, T* V, int S, int Hq,
                                                  int Hkv, int Dh, int rot) {
    const i64 t = blockIdx.x, b = t / S, s = t - b * S;
    const i64 p = pos[t];
    const float* cs = cos_t + p * (rot >> 1);
    const float* sn = sin_t + p * (rot >> 1);
    rope_fwd_part<T>(q, Q, Hq, Dh, rot, cs, sn, t, b, s, S);
    rope_fwd_part<T>(k, K, Hkv, Dh, rot, cs, sn, t, b, s, S);
    rope_fwd_part<T>(v, V, Hkv, Dh, 0, cs, sn, t, b, s, S);
}

template <typename T>
__device__ __forceinline__ void rope_qkv_bwd_impl(const T* dQ, const T* dK, const T* dV, const float* cos_t,
                                                  const float* sin_t, const int* pos, T* dq, T* dk, T* dv, int S,
                                                  int Hq, int Hkv, int Dh, int rot) {
    const i64 t = blockIdx.x, b = t / S, s = t - b * S;
    const i64 p = pos[t];
    const float* cs = cos_t + p * (rot >> 1);
    const float* sn = sin_t + p * (rot >> 1);
    rope_bwd_part<T>(dQ, dq, Hq, Dh, rot, cs, sn, t, b, s, S);
    rope_bwd_part<T>(dK, dk, Hkv, Dh, rot, cs, sn, t, b, s, S);
    rope_bwd_part<T>(dV, dv, Hkv, Dh, 0, cs, sn, t, b, s, S);
}

#define ROPE_ENTRY(SUF, T)                                                                                         \
    extern "C" __global__ void rope_qkv_fwd_##SUF(const T* q, const T* k, const T* v, const float* c, const float* s, \
                                                  const int* pos, T* Q, T* K, T* V, int S, int Hq, int Hkv, int Dh,  \
                                                  int rot) {                                                         \
        rope_qkv_fwd_impl<T>(q, k, v, c, s, pos, Q, K, V, S, Hq, Hkv, Dh, rot);                                     \
    }                                                                                                                \
    extern "C" __global__ void rope_qkv_bwd_##SUF(const T* dQ, const T* dK, const T* dV, const float* c,            \
                                                  const float* s, const int* pos, T* dq, T* dk, T* dv, int S, int Hq, \
                                                  int Hkv, int Dh, int rot) {                                        \
        rope_qkv_bwd_impl<T>(dQ, dK, dV, c, s, pos, dq, dk, dv, S, Hq, Hkv, Dh, rot);                               \
    }
ROPE_ENTRY(f32, float)
ROPE_ENTRY(bf16, bf16_t)
