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

// N table entries (cos or sin) starting at j0; float4 loads when the row and j0 allow
// (every host configuration: pairs % 4 == 0).
template <int N>
__device__ __forceinline__ void ld_tab(const float* __restrict__ p, float* f) {
    if (N % 4 == 0 && (reinterpret_cast<unsigned long long>(p) & 15) == 0) {
#pragma unroll
        for (int i = 0; i < N; i += 4) {
            const float4 v = *reinterpret_cast<const float4*>(p + i);
            f[i] = v.x, f[i + 1] = v.y, f[i + 2] = v.z, f[i + 3] = v.w;
        }
    } else {
#pragma unroll
        for (int i = 0; i < N; i++) f[i] = p[i];
    }
}

struct Strides {
    i64 b, s, h;  // elements between batches, sequence positions, heads
};

// One tensor's share of a token: H heads of R rotation items then P pass-through chunks.
// Pass-through chunk c' maps to element chunk c by skipping the rotated chunk ranges
// [a0, a0 + nr) and, for rotate_half, [a1, a1 + nr) (a1 >= a0 + nr): c = c';
// c += nr if c >= a0; then c += nr if c >= a1.
struct Seg {
    Strides xs, ys;
    int H, R, P, a0, a1, nr;
};

template <typename T, int V>
__device__ __forceinline__ void rope_item(const T* x, T* y, int k, const Seg& g, int kind, int off, int h2,
                                          const float* __restrict__ cs, const float* __restrict__ sn, float sg) {
    if (k < g.R) {
        if (kind == 0) {
            const int e = off + k * V, j0 = k * V;
            float a[V], b[V], ya[V], yb[V], cv[V], sv[V];
            ld<T, V>(x + e, a);
            ld<T, V>(x + e + h2, b);
            ld_tab<V>(cs + j0, cv);
            ld_tab<V>(sn + j0, sv);
#pragma unroll
            for (int i = 0; i < V; i++) {
                const float c = cv[i], s = sg * sv[i];
                ya[i] = __fsub_rn(__fmul_rn(a[i], c), __fmul_rn(b[i], s));
                yb[i] = __fadd_rn(__fmul_rn(b[i], c), __fmul_rn(a[i], s));
            }
            st<T, V>(y + e, ya);
            st<T, V>(y + e + h2, yb);
        } else {
            const int e = off + k * V, j0 = (k * V) >> 1;
            float a[V], o[V], cv[V / 2 > 0 ? V / 2 : 1], sv[V / 2 > 0 ? V / 2 : 1];
            ld<T, V>(x + e, a);
            ld_tab<V / 2>(cs + j0, cv);
            ld_tab<V / 2>(sn + j0, sv);
#pragma unroll
            for (int i = 0; i < V / 2; i++) {
                const float c = cv[i], s = sg * sv[i];
                o[2 * i] = __fsub_rn(__fmul_rn(a[2 * i], c), __fmul_rn(a[2 * i + 1], s));
                o[2 * i + 1] = __fadd_rn(__fmul_rn(a[2 * i + 1], c), __fmul_rn(a[2 * i], s));
            }
            st<T, V>(y + e, o);
        }
    } else {
        int c = k - g.R;
        if (c >= g.a0) c += g.nr;
        if (c >= g.a1) c += g.nr;
        const int e = c * V;
        *reinterpret_cast<Pack<T, V>*>(y + e) = *reinterpret_cast<const Pack<T, V>*>(x + e);
    }
}

// Item i (< H * (R + P)) of token t = b*S + s of one tensor.
template <typename T, int V>
__device__ __forceinline__ void rope_tok(int i, i64 b, i64 s, const T* x, T* y, const Seg& g, int kind, int off,
                                         int h2, const float* cs, const float* sn, float sg) {
    const int per_head = g.R + g.P;
    const int h = i / per_head, k = i - h * per_head;
    rope_item<T, V>(x + b * g.xs.b + s * g.xs.s + h * g.xs.h, y + b * g.ys.b + s * g.ys.s + h * g.ys.h, k, g, kind,
                    off, h2, cs, sn, sg);
}

// Grid: blockDim (X, Y); thread (x, y) of block bx handles items x, x+X, ... of token
// t = bx*Y + y (and t + gridDim.x*Y, ...). Integer division only by the per-head item count.
template <typename T, int V>
__device__ __forceinline__ void rope_strided_impl(const T* x, T* y, const float* cos_t, const float* sin_t,
                                                  const int* pos, int B, int S, Seg g, int kind, int off, int h2,
                                                  int pairs, float sg) {
    const i64 T_ = (i64)B * S;
    const int n = g.H * (g.R + g.P);
    for (i64 t = (i64)blockIdx.x * blockDim.y + threadIdx.y; t < T_; t += (i64)gridDim.x * blockDim.y) {
        const i64 b = t / S, s = t - b * S;
        const i64 p = pairs ? pos[t] : 0;
        const float* cs = cos_t + p * pairs;
        const float* sn = sin_t + p * pairs;
        for (int i = threadIdx.x; i < n; i += blockDim.x) rope_tok<T, V>(i, b, s, x, y, g, kind, off, h2, cs, sn, sg);
    }
}

// q, k rotated and v re-laid out in one launch: per token, q items then k then v (v has no
// rotation items). bwd == 0: [B*S, H*Dh] -> [B, H, S, Dh], +sin; bwd == 1: the reverse
// layouts, -sin (transposed rotation).
template <typename T, int V>
__device__ __forceinline__ void rope_qkv_impl(const T* q, const T* k, const T* v, const float* cos_t,
                                              const float* sin_t, const int* pos, T* Q, T* K, T* Vo, int B, int S,
                                              int Hq, int Hkv, int Dh, int kind, int off, int h2, int pairs,
                                              int bwd) {
    const int R = kind == 0 ? pairs / V : 2 * pairs / V;
    const int nrot = kind == 0 ? 2 * R : R;  // rotated element chunks per head
    const int a0 = off / V, a1 = kind == 0 ? (off + h2) / V : 1 << 30;
    const Strides fq{(i64)S * Hq * Dh, (i64)Hq * Dh, Dh}, sq{(i64)Hq * S * Dh, Dh, (i64)S * Dh};
    const Strides fk{(i64)S * Hkv * Dh, (i64)Hkv * Dh, Dh}, sk{(i64)Hkv * S * Dh, Dh, (i64)S * Dh};
    const int P = Dh / V - nrot;
    const Seg gq{bwd ? sq : fq, bwd ? fq : sq, Hq, R, P, pairs ? a0 : 1 << 30, a1, R};
    const Seg gk{bwd ? sk : fk, bwd ? fk : sk, Hkv, R, P, pairs ? a0 : 1 << 30, a1, R};
    const Seg gv{bwd ? sk : fk, bwd ? fk : sk, Hkv, 0, Dh / V, 1 << 30, 1 << 30, 0};
    const float sg = bwd ? -1.0f : 1.0f;
    const int nq = Hq * (R + P), nk = Hkv * (R + P), nv = Hkv * (Dh / V);
    const i64 T_ = (i64)B * S;
    for (i64 t = (i64)blockIdx.x * blockDim.y + threadIdx.y; t < T_; t += (i64)gridDim.x * blockDim.y) {
        const i64 b = t / S, s = t - b * S;
        const i64 p = pairs ? pos[t] : 0;
        const float* cs = cos_t + p * pairs;
        const float* sn = sin_t + p * pairs;
        for (int i = threadIdx.x; i < nq + nk + nv; i += blockDim.x) {
            if (i < nq)
                rope_tok<T, V>(i, b, s, q, Q, gq, kind, off, h2, cs, sn, sg);
            else if (i < nq + nk)
                rope_tok<T, V>(i - nq, b, s, k, K, gk, kind, off, h2, cs, sn, sg);
            else
                rope_tok<T, V>(i - nq - nk, b, s, v, Vo, gv, kind, off, h2, cs, sn, sg);
        }
    }
}

#define ROPE_GEN(SUF, T, V)                                                                                          \
    extern "C" __global__ void rope_strided_##SUF##_v##V(const T* x, T* y, const float* c, const float* s,          \
                                                         const int* pos, int B, int S, int H, int Dh, i64 xb, i64 xs, \
                                                         i64 xh, i64 yb, i64 ys, i64 yh, int kind, int off, int h2,   \
                                                         int pairs, int copy_pass, float sg) {                        \
        const int R = kind == 0 ? pairs / V : 2 * pairs / V;                                                         \
        const int nrot = kind == 0 ? 2 * R : R;                                                                      \
        const int P = copy_pass ? Dh / V - nrot : 0;                                                                 \
        const int a0 = pairs ? off / V : 1 << 30, a1 = kind == 0 && pairs ? (off + h2) / V : 1 << 30;                \
        const Seg g{Strides{xb, xs, xh}, Strides{yb, ys, yh}, H, R, P, a0, a1, R};                                   \
        rope_strided_impl<T, V>(x, y, c, s, pos, B, S, g, kind, off, h2, pairs, sg);                                 \
    }                                                                                                                \
    extern "C" __global__ void rope_qkv_gen_##SUF##_v##V(const T* q, const T* k, const T* v, const float* c,        \
                                                         const float* s, const int* pos, T* Q, T* K, T* Vo, int B,  \
                                                         int S, int Hq, int Hkv, int Dh, int kind, int off, int h2,  \
                                                         int pairs, int bwd) {                                      \
        rope_qkv_impl<T, V>(q, k, v, c, s, pos, Q, K, Vo, B, S, Hq, Hkv, Dh, kind, off, h2, pairs, bwd);           \
    }
ROPE_GEN(f32, float, 1)
ROPE_GEN(f32, float, 2)
ROPE_GEN(f32, float, 4)
ROPE_GEN(bf16, bf16_t, 1)
ROPE_GEN(bf16, bf16_t, 2)
ROPE_GEN(bf16, bf16_t, 4)
ROPE_GEN(bf16, bf16_t, 8)
