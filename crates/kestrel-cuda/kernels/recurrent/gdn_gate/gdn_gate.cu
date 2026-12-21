// Qwen3.5 / Qwen4 Gated DeltaNet gates (HF Qwen3_5GatedDeltaNet.forward, autocast BF16):
//   beta = b.sigmoid()                                  (b BF16 -> beta rounded to BF16)
//   g    = -A_log.float().exp() * softplus(a.float() + dt_bias)   (FP32, softplus threshold 20)
// a, b: columns [col, col+Hv) of row-major [T, ld] matrices (one fused in_proj GEMM output);
// A_log, dt_bias F32 [Hv]; g, beta F32 [T, Hv] dense.
//
// Backward (autograd, BF16 tensors rounded where torch keeps BF16):
//   db = bf16(bf16(dbeta) * (1 - y) * y),   y = bf16(sigmoid(b))
//   du = softplus'(dg * (-exp(A_log)))      (u = a + dt_bias; u > 20: identity; else z/(z+1))
//   da = bf16(du);  d_dt_bias += sum_t du;  d_A_log += (-sum_t dg * softplus(u)) * exp(A_log)
// The sums are deterministic: per-block partials over a fixed row partition (gdn_gate_bwd),
// then a fixed-order column sum (gdn_gate_reduce). No atomics.
#include "common/kestrel.cuh"
using namespace kst;

template <typename T> __device__ __forceinline__ float rnd(float v) { return to_f32(from_f32<T>(v)); }

__device__ __forceinline__ float softplus(float u) { return u > 20.0f ? u : log1pf(expf(u)); }

template <typename T>
__device__ __forceinline__ void gate_fwd(const T* __restrict__ a, i64 lda, const T* __restrict__ b, i64 ldb,
                                         const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                         float* __restrict__ g, float* __restrict__ beta, i64 T_, int hv) {
    const i64 total = T_ * hv;
    for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (i64)gridDim.x * blockDim.x) {
        const i64 t = i / hv;
        const int h = (int)(i - t * hv);
        const float bv = to_f32(b[t * ldb + h]);
        beta[i] = rnd<T>(1.0f / (1.0f + expf(-bv)));
        const float u = to_f32(a[t * lda + h]) + dt_bias[h];
        g[i] = -expf(a_log[h]) * softplus(u);
    }
}

// Block: 256 threads; thread (lane = tid / hv, h = tid % hv), `lanes = 256 / hv` row lanes.
// Block `blk` handles rows [blk*rpb, min(T, (blk+1)*rpb)); writes partial[blk][0..hv) =
// sum dg*softplus(u), partial[blk][hv..2hv) = sum du.
template <typename T>
__device__ __forceinline__ void gate_bwd(const T* __restrict__ a, i64 lda, const T* __restrict__ b, i64 ldb,
                                         const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                         const float* __restrict__ dg, const float* __restrict__ dbeta, T* __restrict__ da,
                                         i64 ldda, T* __restrict__ db, i64 lddb, float* __restrict__ partial, i64 T_,
                                         int hv, int rpb) {
    __shared__ float s_sp[256], s_du[256];
    const int tid = threadIdx.x, lanes = 256 / hv;
    const int lane = tid / hv, h = tid - lane * hv;
    float acc_sp = 0.0f, acc_du = 0.0f;
    if (lane < lanes) {
        const float neg_e = -expf(a_log[h]);
        const float bias = dt_bias[h];
        const i64 r0 = (i64)blockIdx.x * rpb;
        const i64 r1 = min(T_, r0 + rpb);
        for (i64 t = r0 + lane; t < r1; t += lanes) {
            const i64 i = t * hv + h;
            // beta
            const float bv = to_f32(b[t * ldb + h]);
            const float y = rnd<T>(1.0f / (1.0f + expf(-bv)));
            const float gb = rnd<T>(dbeta[i]);
            db[t * lddb + h] = from_f32<T>(gb * (1.0f - y) * y);
            // g
            const float u = to_f32(a[t * lda + h]) + bias;
            const float dgi = dg[i];
            const float dsp = dgi * neg_e;
            float du;
            if (u > 20.0f) {
                du = dsp;
                acc_sp += dgi * u;
            } else {
                const float z = expf(u);
                du = dsp * z / (z + 1.0f);
                acc_sp += dgi * log1pf(z);
            }
            acc_du += du;
            da[t * ldda + h] = from_f32<T>(du);
        }
    }
    s_sp[tid] = acc_sp;
    s_du[tid] = acc_du;
    __syncthreads();
    if (tid < hv) {
        float sp = 0.0f, su = 0.0f;
        for (int l = 0; l < lanes; ++l) {
            sp += s_sp[l * hv + tid];
            su += s_du[l * hv + tid];
        }
        partial[(i64)blockIdx.x * 2 * hv + tid] = sp;
        partial[(i64)blockIdx.x * 2 * hv + hv + tid] = su;
    }
}

// One block of 32 x 8 threads per 32 columns of the partials: column j < hv -> d_A_log[j],
// j >= hv -> d_dt_bias[j - hv]. Fixed order: rows y, y+8, ... per thread, then the 8 in order.
extern "C" __global__ void __launch_bounds__(256) gdn_gate_reduce(const float* __restrict__ partial, int blocks, int hv,
                                                                 const float* __restrict__ a_log,
                                                                 float* __restrict__ d_a_log,
                                                                 float* __restrict__ d_dt_bias) {
    __shared__ float part[8][33];
    const int j = blockIdx.x * 32 + threadIdx.x, P = 2 * hv;
    float s = 0.0f;
    if (j < P)
        for (int r = threadIdx.y; r < blocks; r += 8) s += partial[(i64)r * P + j];
    part[threadIdx.y][threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.y == 0 && j < P) {
        float tot = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) tot += part[r][threadIdx.x];
        if (j < hv) d_a_log[j] += (-tot) * expf(a_log[j]);
        else d_dt_bias[j - hv] += tot;
    }
}

#define GATE_ENTRY(S, T)                                                                                            \
    extern "C" __global__ void __launch_bounds__(256)                                                               \
        gdn_gate_fwd_##S(const T* a, i64 lda, const T* b, i64 ldb, const float* a_log, const float* dt_bias,        \
                         float* g, float* beta, i64 T_, int hv) {                                                   \
        gate_fwd<T>(a, lda, b, ldb, a_log, dt_bias, g, beta, T_, hv);                                               \
    }                                                                                                               \
    extern "C" __global__ void __launch_bounds__(256)                                                               \
        gdn_gate_bwd_##S(const T* a, i64 lda, const T* b, i64 ldb, const float* a_log, const float* dt_bias,        \
                         const float* dg, const float* dbeta, T* da, i64 ldda, T* db, i64 lddb, float* partial,     \
                         i64 T_, int hv, int rpb) {                                                                 \
        gate_bwd<T>(a, lda, b, ldb, a_log, dt_bias, dg, dbeta, da, ldda, db, lddb, partial, T_, hv, rpb);           \
    }
GATE_ENTRY(bf16, bf16_t)
GATE_ENTRY(f32, float)
