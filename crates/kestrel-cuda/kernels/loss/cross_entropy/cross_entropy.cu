// Token cross-entropy, forward and backward in one pass over the logits.
//   row_loss[t] = logsumexp(z[t,:]) - z[t, target[t]]       (0 when target[t] < 0)
//   z[t, j] is overwritten by dz = (softmax(z[t])_j - [j == target[t]]) * grad_scale
// Logits are read as T and the math is FP32 (HF upcasts logits to FP32 for the loss).
// loss_sum sums row_loss in a fixed order (one block) and multiplies by `scale`.
#include "common/kestrel.cuh"
using namespace kst;

template <typename T>
__device__ __forceinline__ void ce_fwd_bwd_impl(T* __restrict__ z, const int* __restrict__ target,
                                                float* __restrict__ row_loss, int V, float grad_scale) {
    __shared__ float scratch[32];
    const i64 row = blockIdx.x;
    T* zr = z + row * V;
    const int tgt = target[row];
    if (tgt < 0 || tgt >= V) {
        for (int j = threadIdx.x; j < V; j += blockDim.x) zr[j] = from_f32<T>(0.0f);
        if (threadIdx.x == 0) row_loss[row] = 0.0f;
        return;
    }
    float m = -__int_as_float(0x7f800000);
    for (int j = threadIdx.x; j < V; j += blockDim.x) m = fmaxf(m, to_f32(zr[j]));
    m = block_max(m, scratch);
    float s = 0.0f;
    for (int j = threadIdx.x; j < V; j += blockDim.x) s += expf(to_f32(zr[j]) - m);
    s = block_sum(s, scratch);
    const float lse = m + logf(s);
    const float zt = to_f32(zr[tgt]);
    __syncthreads();  // every thread has read zr[tgt] before it is overwritten
    if (threadIdx.x == 0) row_loss[row] = lse - zt;
    const float inv = 1.0f / s;
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        const float p = expf(to_f32(zr[j]) - m) * inv;
        zr[j] = from_f32<T>((p - (j == tgt ? 1.0f : 0.0f)) * grad_scale);
    }
}

extern "C" __global__ void ce_fwd_bwd_f32(float* z, const int* t, float* l, int V, float gs) { ce_fwd_bwd_impl<float>(z, t, l, V, gs); }
extern "C" __global__ void ce_fwd_bwd_bf16(bf16_t* z, const int* t, float* l, int V, float gs) { ce_fwd_bwd_impl<bf16_t>(z, t, l, V, gs); }

extern "C" __global__ void ce_loss_sum(const float* __restrict__ row_loss, float* __restrict__ out, i64 n, float scale) {
    __shared__ float scratch[32];
    float s = 0.0f;
    for (i64 i = threadIdx.x; i < n; i += blockDim.x) s += row_loss[i];
    s = block_sum(s, scratch);
    if (threadIdx.x == 0) out[0] = s * scale;
}
