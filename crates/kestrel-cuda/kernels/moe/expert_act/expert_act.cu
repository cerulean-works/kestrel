// Expert FFN activations on row-strided inputs, so the fused gate_up GEMM output
// H [R, 2F] (gate = H[:, :F], up = H[:, F:], the HF chunk(2) order) is used in place.
// Also serves separate g, u tensors (ld = F) and non-gated MLPs (u = null).
//   kind 0 SwiGLU:          a = silu(g) * u
//   kind 1 clamped SwiGLU:  g' = min(g, L), u' = clamp(u, -L, L), a = silu(g') * u'
//                           (DeepSeek-V4 swiglu_limit; the gradient passes where
//                           g <= L and -L <= u <= L, like torch.clamp)
//   kind 2 ReLU^2:          a = relu(h)^2 (Nemotron-H relu2; non-gated, g = h)
// Math in FP32, stored as T. Backward writes dg (and du) with the input's layout.
#include "common/kestrel.cuh"
using namespace kst;

template <typename T>
__device__ __forceinline__ void act_fwd_impl(const T* __restrict__ g, const T* __restrict__ u, i64 ld_in,
                                             T* __restrict__ a, i64 ld_out, i64 rows, int F, int kind, float L) {
    const i64 n = rows * F;
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) {
        const i64 r = i / F;
        const int f = (int)(i - r * F);
        float x = to_f32(g[r * ld_in + f]);
        float out;
        if (kind == 2) {
            const float p = fmaxf(x, 0.0f);
            out = p * p;
        } else {
            float v = to_f32(u[r * ld_in + f]);
            if (kind == 1) {
                x = fminf(x, L);
                v = fminf(fmaxf(v, -L), L);
            }
            out = x / (1.0f + __expf(-x)) * v;
        }
        a[r * ld_out + f] = from_f32<T>(out);
    }
}

template <typename T>
__device__ __forceinline__ void act_bwd_impl(const T* __restrict__ g, const T* __restrict__ u, i64 ld_in,
                                             const T* __restrict__ da, i64 ld_da, T* __restrict__ dg,
                                             T* __restrict__ du, i64 rows, int F, int kind, float L) {
    const i64 n = rows * F;
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) {
        const i64 r = i / F;
        const int f = (int)(i - r * F);
        const float d = to_f32(da[r * ld_da + f]);
        const float x0 = to_f32(g[r * ld_in + f]);
        if (kind == 2) {
            dg[r * ld_in + f] = from_f32<T>(x0 > 0.0f ? 2.0f * x0 * d : 0.0f);
            continue;
        }
        const float v0 = to_f32(u[r * ld_in + f]);
        float x = x0, v = v0, pass_g = 1.0f, pass_u = 1.0f;
        if (kind == 1) {
            if (x0 > L) { x = L; pass_g = 0.0f; }
            if (v0 > L) { v = L; pass_u = 0.0f; }
            if (v0 < -L) { v = -L; pass_u = 0.0f; }
        }
        const float sig = 1.0f / (1.0f + __expf(-x));
        du[r * ld_in + f] = from_f32<T>(pass_u * d * x * sig);
        dg[r * ld_in + f] = from_f32<T>(pass_g * d * v * sig * (1.0f + x * (1.0f - sig)));
    }
}

extern "C" __global__ void moe_act_fwd_f32(const float* g, const float* u, i64 ld_in, float* a, i64 ld_out, i64 rows,
                                           int F, int kind, float L) {
    act_fwd_impl<float>(g, u, ld_in, a, ld_out, rows, F, kind, L);
}
extern "C" __global__ void moe_act_fwd_bf16(const bf16_t* g, const bf16_t* u, i64 ld_in, bf16_t* a, i64 ld_out,
                                            i64 rows, int F, int kind, float L) {
    act_fwd_impl<bf16_t>(g, u, ld_in, a, ld_out, rows, F, kind, L);
}
extern "C" __global__ void moe_act_bwd_f32(const float* g, const float* u, i64 ld_in, const float* da, i64 ld_da,
                                           float* dg, float* du, i64 rows, int F, int kind, float L) {
    act_bwd_impl<float>(g, u, ld_in, da, ld_da, dg, du, rows, F, kind, L);
}
extern "C" __global__ void moe_act_bwd_bf16(const bf16_t* g, const bf16_t* u, i64 ld_in, const bf16_t* da, i64 ld_da,
                                            bf16_t* dg, bf16_t* du, i64 rows, int F, int kind, float L) {
    act_bwd_impl<bf16_t>(g, u, ld_in, da, ld_da, dg, du, rows, F, kind, L);
}
