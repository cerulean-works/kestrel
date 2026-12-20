// Generalized rotary position embedding (C003 RoPE, C039 partial RoPE) for every host
// model: pairing layout, which dims rotate, and the tensor layout are parameters.
//
// Layout of the rotated dims inside a head of Dh elements (kind, off, h2, pairs):
//   kind 0, rotate_half: pair j < pairs is (off + j, off + h2 + j), h2 = span/2.
//       HF `rotate_half` on the first `rot` dims: off 0, h2 rot/2, pairs rot/2
//       (Qwen3.5/Qwen4 partial: rot 64 of 256). Gemma 4 proportional: off 0, h2 Dh/2,
//       pairs rope_angles (HF's zero frequencies beyond them are the identity).
//   kind 1, interleaved: pair j < pairs is (off + 2j, off + 2j + 1).
//       Llama 4 (complex multiply), Huginn (complex-like), DeepSeek V4 (trailing rot dims:
//       off Dh - rot).
// For pair (a, b) = (x[first], x[second]) and table row p = pos[t], c = cos[p, j],
// s = sg * sin[p, j] (sg = +1 forward, -1 inverse = transposed rotation = backward):
//   y_first = a*c - b*s,  y_second = b*c + a*s
// Each product and the sum are rounded in FP32 (no FMA), as PyTorch's separate ops; the
// result is stored as T. Dims outside the pairs pass through bit-exactly (copied raw when
// writing to another buffer, untouched in place).
//
// A work item is either one "rotation item" (V pairs for rotate_half: V elements at
// off + kV and their partners at +h2; V/2 pairs for interleaved: V elements) or one
// pass-through chunk of V elements. A thread reads and writes all elements of its item,
// so in-place use is safe (x and y are deliberately not __restrict__).
#include "common/kestrel.cuh"
using namespace kst;

template <typename T, int V>
struct alignas(sizeof(T) * V) Pack {
    T v[V];
};

template <typename T, int V>
__device__ __forceinline__ void ld(const T* p, float* f) {
    const Pack<T, V> a = *reinterpret_cast<const Pack<T, V>*>(p);
#pragma unroll
    for (int i = 0; i < V; i++) f[i] = to_f32(a.v[i]);
}

template <typename T, int V>
__device__ __forceinline__ void st(T* p, const float* f) {
    Pack<T, V> a;
#pragma unroll
    for (int i = 0; i < V; i++) a.v[i] = from_f32<T>(f[i]);
    *reinterpret_cast<Pack<T, V>*>(p) = a;
}

struct Strides {
    i64 b, s, h;  // elements between batches, sequence positions, heads
};

// One item of one head. x, y: element 0 of this (b, s, h) head vector.
template <typename T, int V>
__device__ __forceinline__ void rope_item(const T* x, T* y, int k, int R, int kind, int off,
                                          int h2, int pairs, const float* __restrict__ cs,
                                          const float* __restrict__ sn, float sg) {
    if (k < R) {
        if (kind == 0) {
            const int e = off + k * V, j0 = k * V;
            float a[V], b[V], ya[V], yb[V];
            ld<T, V>(x + e, a);
            ld<T, V>(x + e + h2, b);
#pragma unroll
            for (int i = 0; i < V; i++) {
                const float c = cs[j0 + i], s = sg * sn[j0 + i];
                ya[i] = __fsub_rn(__fmul_rn(a[i], c), __fmul_rn(b[i], s));
                yb[i] = __fadd_rn(__fmul_rn(b[i], c), __fmul_rn(a[i], s));
            }
            st<T, V>(y + e, ya);
            st<T, V>(y + e + h2, yb);
        } else {
            const int e = off + k * V, j0 = (k * V) >> 1;
            float a[V], o[V];
            ld<T, V>(x + e, a);
#pragma unroll
            for (int i = 0; i < V / 2; i++) {
                const float c = cs[j0 + i], s = sg * sn[j0 + i];
                o[2 * i] = __fsub_rn(__fmul_rn(a[2 * i], c), __fmul_rn(a[2 * i + 1], s));
                o[2 * i + 1] = __fadd_rn(__fmul_rn(a[2 * i + 1], c), __fmul_rn(a[2 * i], s));
            }
            st<T, V>(y + e, o);
        }
    } else {
        const int e = (k - R) * V, q = e - off;
        const bool rotated = kind == 0 ? ((q >= 0 && q < pairs) || (q >= h2 && q < h2 + pairs))
                                       : (q >= 0 && q < 2 * pairs);
        if (!rotated) *reinterpret_cast<Pack<T, V>*>(y + e) = *reinterpret_cast<const Pack<T, V>*>(x + e);
    }
}

// Items [0, n) of one tensor of `tokens` = B*S tokens, H heads: R rotation items then
// P pass-through chunks per head.
template <typename T, int V>
__device__ __forceinline__ void rope_seg(i64 idx, const T* x, T* y, Strides xs, Strides ys,
                                         const float* __restrict__ cos_t, const float* __restrict__ sin_t,
                                         const int* __restrict__ pos, int S, int H, int R, int P, int kind, int off,
                                         int h2, int pairs, float sg) {
    const int per_head = R + P;
    const i64 per_tok = (i64)H * per_head;
    const i64 t = idx / per_tok;
    const int r = (int)(idx - t * per_tok);
    const int h = r / per_head, k = r - h * per_head;
    const i64 b = t / S, s = t - b * S;
    const T* xp = x + b * xs.b + s * xs.s + h * xs.h;
    T* yp = y + b * ys.b + s * ys.s + h * ys.h;
    const float* cs = cos_t;
    const float* sn = sin_t;
    if (k < R) {
        const i64 p = pos[t];
        cs += p * pairs;
        sn += p * pairs;
    }
    rope_item<T, V>(xp, yp, k, R, kind, off, h2, pairs, cs, sn, sg);
}

__device__ __forceinline__ int rot_items(int kind, int pairs, int V) { return kind == 0 ? pairs / V : 2 * pairs / V; }

// One tensor with arbitrary (batch, position, head) strides; in place when x == y
// (then copy_pass must be 0).
template <typename T, int V>
__device__ __forceinline__ void rope_strided_impl(const T* x, T* y, const float* cos_t, const float* sin_t,
                                                  const int* pos, int B, int S, int H, int Dh, i64 xb, i64 xs, i64 xh,
                                                  i64 yb, i64 ys, i64 yh, int kind, int off, int h2, int pairs,
                                                  int copy_pass, float sg) {
    const int R = rot_items(kind, pairs, V), P = copy_pass ? Dh / V : 0;
    const i64 n = (i64)B * S * H * (R + P);
    for (i64 idx = (i64)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += (i64)gridDim.x * blockDim.x)
        rope_seg<T, V>(idx, x, y, Strides{xb, xs, xh}, Strides{yb, ys, yh}, cos_t, sin_t, pos, S, H, R, P, kind, off,
                       h2, pairs, sg);
}

// q, k rotated and v re-laid out in one launch. bwd == 0: [B*S, H*Dh] -> [B, H, S, Dh],
// rotation +sin; bwd == 1: [B, H, S, Dh] -> [B*S, H*Dh], rotation -sin (transposed).
template <typename T, int V>
__device__ __forceinline__ void rope_qkv_impl(const T* q, const T* k, const T* v, const float* cos_t,
                                              const float* sin_t, const int* pos, T* Q, T* K, T* Vo, int B, int S,
                                              int Hq, int Hkv, int Dh, int kind, int off, int h2, int pairs, int bwd) {
    const int R = rot_items(kind, pairs, V), P = Dh / V;
    const i64 T_ = (i64)B * S;
    const i64 nq = T_ * Hq * (R + P), nk = T_ * Hkv * (R + P), nv = T_ * Hkv * P;
    const Strides fq{(i64)S * Hq * Dh, (i64)Hq * Dh, Dh}, sq{(i64)Hq * S * Dh, Dh, (i64)S * Dh};
    const Strides fk{(i64)S * Hkv * Dh, (i64)Hkv * Dh, Dh}, sk{(i64)Hkv * S * Dh, Dh, (i64)S * Dh};
    const float sg = bwd ? -1.0f : 1.0f;
    for (i64 idx = (i64)blockIdx.x * blockDim.x + threadIdx.x; idx < nq + nk + nv;
         idx += (i64)gridDim.x * blockDim.x) {
        if (idx < nq) {
            rope_seg<T, V>(idx, q, Q, bwd ? sq : fq, bwd ? fq : sq, cos_t, sin_t, pos, S, Hq, R, P, kind, off, h2,
                           pairs, sg);
        } else if (idx < nq + nk) {
            rope_seg<T, V>(idx - nq, k, K, bwd ? sk : fk, bwd ? fk : sk, cos_t, sin_t, pos, S, Hkv, R, P, kind, off,
                           h2, pairs, sg);
        } else {
            rope_seg<T, V>(idx - nq - nk, v, Vo, bwd ? sk : fk, bwd ? fk : sk, cos_t, sin_t, pos, S, Hkv, 0, P, kind,
                           off, h2, 0, sg);
        }
    }
}

#define ROPE_GEN(SUF, T, V)                                                                                         \
    extern "C" __global__ void rope_strided_##SUF##_v##V(                                                          \
        const T* x, T* y, const float* c, const float* s, const int* pos, int B, int S, int H, int Dh, i64 xb,     \
        i64 xs, i64 xh, i64 yb, i64 ys, i64 yh, int kind, int off, int h2, int pairs, int copy_pass, float sg) {   \
        rope_strided_impl<T, V>(x, y, c, s, pos, B, S, H, Dh, xb, xs, xh, yb, ys, yh, kind, off, h2, pairs,        \
                                copy_pass, sg);                                                                    \
    }                                                                                                              \
    extern "C" __global__ void rope_qkv_gen_##SUF##_v##V(const T* q, const T* k, const T* v, const float* c,       \
                                                         const float* s, const int* pos, T* Q, T* K, T* Vo, int B, \
                                                         int S, int Hq, int Hkv, int Dh, int kind, int off, int h2, \
                                                         int pairs, int bwd) {                                     \
        rope_qkv_impl<T, V>(q, k, v, c, s, pos, Q, K, Vo, B, S, Hq, Hkv, Dh, kind, off, h2, pairs, bwd);          \
    }
ROPE_GEN(f32, float, 1)
ROPE_GEN(f32, float, 2)
ROPE_GEN(f32, float, 4)
ROPE_GEN(bf16, bf16_t, 1)
ROPE_GEN(bf16, bf16_t, 2)
ROPE_GEN(bf16, bf16_t, 4)
ROPE_GEN(bf16, bf16_t, 8)
