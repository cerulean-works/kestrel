// Qwen3.5 gated attention output (C038): y = att * sigmoid(gate), the gate read from the
// second half of each head's 2*Dh slot of the q_proj output qg [T, Hq, 2*Dh].
//
// HF (autocast BF16): att and gate are BF16 tensors, so torch.sigmoid(gate) is rounded to BF16
// and so is the product. Backward (autograd on BF16 tensors, FP32 opmath):
//   datt  = bf16(dy * s)
//   dgate = bf16(bf16(dy * att) * (1 - s) * s)      (sigmoid_backward(grad, s) = grad*(1-s)*s)
// F32 instantiations do the same math without the roundings.
//
// One thread per 8 consecutive elements of a head (Dh % 8 == 0), 16-byte vector loads/stores.
// dqg: only the gate half of each head is written; the q half (qk_norm backward's) is untouched.
#include "common/kestrel.cuh"
using namespace kst;

__device__ __forceinline__ void ld8(const float* p, float* o) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
    o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
__device__ __forceinline__ void ld8(const bf16_t* p, float* o) {
    const uint4 q = *reinterpret_cast<const uint4*>(p);
    const unsigned w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        o[2 * k] = __uint_as_float(w[k] << 16);
        o[2 * k + 1] = __uint_as_float(w[k] & 0xffff0000u);
    }
}
__device__ __forceinline__ void st8(float* p, const float* v) {
    float4 a, b;
    a.x = v[0]; a.y = v[1]; a.z = v[2]; a.w = v[3];
    b.x = v[4]; b.y = v[5]; b.z = v[6]; b.w = v[7];
    *reinterpret_cast<float4*>(p) = a;
    *reinterpret_cast<float4*>(p + 4) = b;
}
__device__ __forceinline__ void st8(bf16_t* p, const float* v) {
    uint4 q;
    q.x = (unsigned)from_f32<bf16_t>(v[0]) | ((unsigned)from_f32<bf16_t>(v[1]) << 16);
    q.y = (unsigned)from_f32<bf16_t>(v[2]) | ((unsigned)from_f32<bf16_t>(v[3]) << 16);
    q.z = (unsigned)from_f32<bf16_t>(v[4]) | ((unsigned)from_f32<bf16_t>(v[5]) << 16);
    q.w = (unsigned)from_f32<bf16_t>(v[6]) | ((unsigned)from_f32<bf16_t>(v[7]) << 16);
    *reinterpret_cast<uint4*>(p) = q;
}

// Value as stored in a T tensor (BF16: round; F32: identity).
template <typename T> __device__ __forceinline__ float rnd(float v) { return to_f32(from_f32<T>(v)); }

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// Element (t, h, j) of the head-major index v*8: t = v / (Hq*Dh/8), within-row offset o = (v % ..)*8,
// head h = o / Dh, j = o % Dh. att/y/datt offset: t*Hq*Dh + o; gate offset: t*2*Hq*Dh + h*2*Dh + Dh + j.
template <typename T>
__device__ __forceinline__ void sg_fwd(const T* __restrict__ att, const T* __restrict__ qg, T* __restrict__ y, i64 T_,
                                       int hq, int dh) {
    const int row = hq * dh, nv = row >> 3;
    const i64 total = T_ * nv;
    for (i64 v = (i64)blockIdx.x * blockDim.x + threadIdx.x; v < total; v += (i64)gridDim.x * blockDim.x) {
        const i64 t = v / nv;
        const int o = (int)(v - t * nv) << 3;
        const int h = o / dh, j = o - h * dh;
        float a[8], g[8], r[8];
        ld8(att + t * row + o, a);
        ld8(qg + t * 2 * row + (i64)h * 2 * dh + dh + j, g);
#pragma unroll
        for (int k = 0; k < 8; ++k) r[k] = a[k] * rnd<T>(sigmoid(g[k]));
        st8(y + t * row + o, r);
    }
}

template <typename T>
__device__ __forceinline__ void sg_bwd(const T* __restrict__ dy, const T* __restrict__ att, const T* __restrict__ qg,
                                       T* __restrict__ datt, T* __restrict__ dqg, i64 T_, int hq, int dh) {
    const int row = hq * dh, nv = row >> 3;
    const i64 total = T_ * nv;
    for (i64 v = (i64)blockIdx.x * blockDim.x + threadIdx.x; v < total; v += (i64)gridDim.x * blockDim.x) {
        const i64 t = v / nv;
        const int o = (int)(v - t * nv) << 3;
        const int h = o / dh, j = o - h * dh;
        const i64 go = t * 2 * row + (i64)h * 2 * dh + dh + j;
        float d[8], a[8], g[8], da[8], dg[8];
        ld8(dy + t * row + o, d);
        ld8(att + t * row + o, a);
        ld8(qg + go, g);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float s = rnd<T>(sigmoid(g[k]));
            da[k] = d[k] * s;
            const float ds = rnd<T>(d[k] * a[k]);
            dg[k] = ds * (1.0f - s) * s;
        }
        st8(datt + t * row + o, da);
        st8(dqg + go, dg);
    }
}

extern "C" __global__ void __launch_bounds__(256) sigmoid_gate_fwd_bf16(const bf16_t* att, const bf16_t* qg, bf16_t* y,
                                                                      i64 T_, int hq, int dh) {
    sg_fwd<bf16_t>(att, qg, y, T_, hq, dh);
}
extern "C" __global__ void __launch_bounds__(256) sigmoid_gate_fwd_f32(const float* att, const float* qg, float* y, i64 T_,
                                                                     int hq, int dh) {
    sg_fwd<float>(att, qg, y, T_, hq, dh);
}
extern "C" __global__ void __launch_bounds__(256) sigmoid_gate_bwd_bf16(const bf16_t* dy, const bf16_t* att,
                                                                      const bf16_t* qg, bf16_t* datt, bf16_t* dqg,
                                                                      i64 T_, int hq, int dh) {
    sg_bwd<bf16_t>(dy, att, qg, datt, dqg, T_, hq, dh);
}
extern "C" __global__ void __launch_bounds__(256) sigmoid_gate_bwd_f32(const float* dy, const float* att, const float* qg,
                                                                     float* datt, float* dqg, i64 T_, int hq, int dh) {
    sg_bwd<float>(dy, att, qg, datt, dqg, T_, hq, dh);
}
