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
//   p    -= (lr / (1 - b1^t)) * m / (sqrt(v) / sqrt(1 - b2^t) + eps)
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
    int pad;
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
    const float* g = td[c.tensor].g + c.start;
    float s = 0.0f;
    for (i64 i = threadIdx.x; i < c.len; i += blockDim.x) s = fmaf(g[i], g[i], s);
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

extern "C" __global__ void mt_adamw(const TensorDesc* __restrict__ td, const Chunk* __restrict__ ch,
                                    const float* __restrict__ clip, float decay_factor, float one_minus_b1, float b2,
                                    float one_minus_b2, float eps, float step_size, float bc2_sqrt, int skip) {
    if (skip) return;
    const Chunk c = ch[blockIdx.x];
    const TensorDesc t = td[c.tensor];
    const float coef = clip ? clip[1] : 1.0f;
    for (i64 j = threadIdx.x; j < c.len; j += blockDim.x) {
        const i64 i = c.start + j;
        const float g = t.g[i] * coef;
        float p = t.p[i];
        if (t.decay) p = p * decay_factor;
        float m = t.m[i];
        m = fmaf(one_minus_b1, g - m, m);
        float v = t.v[i] * b2;
        v = fmaf(one_minus_b2 * g, g, v);
        const float denom = sqrtf(v) / bc2_sqrt + eps;
        p = p + (-step_size * m) / denom;
        t.m[i] = m;
        t.v[i] = v;
        t.p[i] = p;
        if (t.lp) t.lp[i] = from_f32<bf16_t>(p);
    }
}
