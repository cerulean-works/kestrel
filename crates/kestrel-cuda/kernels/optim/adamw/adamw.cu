// Multi-tensor gradient norm, clipping and AdamW (torch.optim.AdamW, single-tensor
// formula) over every parameter in one launch each. Parameters, gradients and both
// moments are FP32; an optional BF16 copy of each parameter is refreshed in the same pass.
//
//   norm  = sqrt(sum over all grads g^2)           (FP32 partials per chunk, fixed-order sum)
//   coef  = min(1, max_norm / (norm + 1e-6))       (1 when max_norm <= 0)
//   g    *= coef
//   p    *= 1 - lr * wd                            (only tensors with decay)
//   m     = m + (1 - b1) * (g - m)
//   v     = v * b2 + (1 - b2) * g * g
//   p    -= (lr / (1 - b1^t)) * (m / (sqrt(v) / sqrt(1 - b2^t) + eps))   (see adamw_elem)
//
// Bandwidth: both passes stream at H200 rates with enough loads in flight. The norm
// pass keeps each thread's element set and summation order (elements start + tid +
// k * blockDim, k ascending, one fmaf each) and only issues 8 loads ahead, so the norm
// is bitwise the same as a plain strided loop. The AdamW pass is elementwise: tensors
// whose arrays are 16-byte aligned (`vec`) go 4 elements per thread with 16-byte loads,
// the same per-element arithmetic (`adamw_elem`, explicit roundings) as the scalar path.
#include "common/kestrel.cuh"
using namespace kst;

struct TensorDesc {
    float* p;
    const float* g;
    float* m;
    float* v;
    bf16_t* lp;  // BF16 copy of p, or null
    i64 n;
    int decay;
    int vec;  // p, g, m, v 16-byte aligned and lp (if any) 8-byte aligned
};

struct Chunk {
    int tensor;
    int pad;
    i64 start;
    i64 len;
};

extern "C" __global__ void mt_grad_sumsq(const TensorDesc* __restrict__ td, const Chunk* __restrict__ ch,
                                         float* __restrict__ partial) {
    __shared__ float scratch[32];
    const Chunk c = ch[blockIdx.x];
    const float* __restrict__ g = td[c.tensor].g + c.start;
    const i64 stride = blockDim.x;
    float s = 0.0f;
    i64 i = threadIdx.x;
    for (; i + 7 * stride < c.len; i += 8 * stride) {
        float x[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] = __ldcs(g + i + k * stride);
#pragma unroll
        for (int k = 0; k < 8; ++k) s = fmaf(x[k], x[k], s);
    }
    for (; i < c.len; i += stride) {
        const float x = __ldcs(g + i);
        s = fmaf(x, x, s);
    }
    s = block_sum(s, scratch);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}

// One block: out[0] = norm, out[1] = clip coefficient.
extern "C" __global__ void mt_grad_norm_finalize(const float* __restrict__ partial, int n, float* __restrict__ out,
                                                 float max_norm) {
    __shared__ float scratch[32];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += partial[i];
    s = block_sum(s, scratch);
    if (threadIdx.x == 0) {
        const float norm = sqrtf(s);
        out[0] = norm;
        out[1] = max_norm > 0.0f ? fminf(1.0f, max_norm / (norm + 1e-6f)) : 1.0f;
    }
}

struct AdamScalars {
    float coef, decay_factor, one_minus_b1, b2, one_minus_b2, eps, step_size, bc2_sqrt;
};

// One element; `p`, `m`, `v` updated in place. Every rounding is explicit (`__f*_rn`
// cannot be contracted, `fmaf` is one rounding), so the result does not depend on how
// ptxas schedules or fuses the code: the float4 and scalar paths agree bitwise, on any
// compiler. The roundings follow torch's single-tensor AdamW kernels op by op:
//   g = g * coef                      (clip_grad_norm_: _foreach_mul_)
//   p = p * (1 - lr wd)               (param.mul_)
//   m = fma(1 - b1, g - m, m)         (exp_avg.lerp_, weight < 0.5 branch)
//   v = fma((1 - b2) g, g, v * b2)    (exp_avg_sq.mul_(b2).addcmul_(g, g, 1 - b2))
//   d = sqrt(v) / sqrt(bc2) + eps     (denom, three ops)
//   p = fma(-step_size, m / d, p)     (param.addcdiv_(m, d, value=-step_size))
__device__ __forceinline__ void adamw_elem(float gi, float& p, float& m, float& v, bool decay,
                                           const AdamScalars& a) {
    const float g = __fmul_rn(gi, a.coef);
    if (decay) p = __fmul_rn(p, a.decay_factor);
    m = fmaf(a.one_minus_b1, __fsub_rn(g, m), m);
    v = fmaf(__fmul_rn(a.one_minus_b2, g), g, __fmul_rn(v, a.b2));
    const float denom = __fadd_rn(__fdiv_rn(__fsqrt_rn(v), a.bc2_sqrt), a.eps);
    p = fmaf(-a.step_size, __fdiv_rn(m, denom), p);
}

extern "C" __global__ void mt_adamw(const TensorDesc* __restrict__ td, const Chunk* __restrict__ ch,
                                    const float* __restrict__ clip, float decay_factor, float one_minus_b1, float b2,
                                    float one_minus_b2, float eps, float step_size, float bc2_sqrt, int skip) {
    if (skip) return;
    const Chunk c = ch[blockIdx.x];
    const TensorDesc t = td[c.tensor];
    const AdamScalars a{clip ? clip[1] : 1.0f, decay_factor, one_minus_b1, b2, one_minus_b2, eps, step_size, bc2_sqrt};
    const bool decay = t.decay != 0;
    i64 done = 0;
    if (t.vec) {
        // Chunks start at multiples of 4 elements, so 16-byte alignment carries over.
        const i64 n4 = c.len >> 2;
        float4* __restrict__ p4 = reinterpret_cast<float4*>(t.p + c.start);
        const float4* __restrict__ g4 = reinterpret_cast<const float4*>(t.g + c.start);
        float4* __restrict__ m4 = reinterpret_cast<float4*>(t.m + c.start);
        float4* __restrict__ v4 = reinterpret_cast<float4*>(t.v + c.start);
        uint2* __restrict__ l4 = t.lp ? reinterpret_cast<uint2*>(t.lp + c.start) : nullptr;
        for (i64 q = threadIdx.x; q < n4; q += blockDim.x) {
            const float4 g = __ldcs(g4 + q);
            float4 p = __ldcs(p4 + q);
            float4 m = __ldcs(m4 + q);
            float4 v = __ldcs(v4 + q);
            adamw_elem(g.x, p.x, m.x, v.x, decay, a);
            adamw_elem(g.y, p.y, m.y, v.y, decay, a);
            adamw_elem(g.z, p.z, m.z, v.z, decay, a);
            adamw_elem(g.w, p.w, m.w, v.w, decay, a);
            __stcs(m4 + q, m);
            __stcs(v4 + q, v);
            __stcs(p4 + q, p);
            if (l4) {
                const unsigned lo = (unsigned)from_f32<bf16_t>(p.x) | ((unsigned)from_f32<bf16_t>(p.y) << 16);
                const unsigned hi = (unsigned)from_f32<bf16_t>(p.z) | ((unsigned)from_f32<bf16_t>(p.w) << 16);
                __stcs(l4 + q, make_uint2(lo, hi));
            }
        }
        done = n4 << 2;
    }
    for (i64 j = done + threadIdx.x; j < c.len; j += blockDim.x) {
        const i64 i = c.start + j;
        float p = t.p[i], m = t.m[i], v = t.v[i];
        adamw_elem(t.g[i], p, m, v, decay, a);
        t.m[i] = m;
        t.v[i] = v;
        t.p[i] = p;
        if (t.lp) t.lp[i] = from_f32<bf16_t>(p);
    }
}
