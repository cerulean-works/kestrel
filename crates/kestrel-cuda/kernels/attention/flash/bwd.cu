// Flash attention backward entry points: Di = rowsum(dO * O), dQ, dK/dV (F32 or BF16
// gradient buffers, overwrite or accumulate), sink gradients (see flash.cuh).
#include "attention/flash/flash.cuh"

#define FA_DOT(D)                                                                                              \
    extern "C" __global__ void flash_dot_d##D(const bf16_t* O, const bf16_t* dO, float* Di, i64 rows, int S,  \
                                              int Hq) {                                                        \
        fa::dot_impl<D>(O, dO, Di, rows, S, Hq);                                                               \
    }
#define FA_DQ(D, WC, BN, NB)                                                                                       \
    extern "C" __global__ void __launch_bounds__(128 * WC) flash_dq_d##D(                                           \
        const bf16_t* Q, const bf16_t* K, const bf16_t* V, const bf16_t* dO, const float* LSE,               \
        const float* Di, const int* ds, bf16_t* dQ, int S, int Hq, int Hkv, int window, float scale) {        \
        fa::dq_impl<D, WC, BN, NB>(Q, K, V, dO, LSE, Di, ds, dQ, S, Hq, Hkv, window, scale);                     \
    }
#define FA_DKV(D, DC, WC, BQ, NB, SUF, TG)                                                                     \
    extern "C" __global__ void __launch_bounds__(128 * WC) flash_dkv_d##D##_##SUF(                             \
        const bf16_t* Q, const bf16_t* K, const bf16_t* V, const bf16_t* dO, const float* LSE,               \
        const float* Di, const int* ds, TG* dK, TG* dV, int S, int Hq, int Hkv, int window, float scale,     \
        int flags, int hsplit, long long split_stride) {                                                       \
        fa::dkv_impl<D, DC, WC, BQ, NB, TG>(Q, K, V, dO, LSE, Di, ds, dK, dV, S, Hq, Hkv, window, scale,     \
                                            flags, hsplit, split_stride);                                      \
    }
// Per head dim: dQ (column warps, key tile, K/V buffers) and dK/dV (column chunk, column warps, query
// tile, buffers). Must match `plan()` in mod.rs.
#define FA_BWD(D, WCQ, BNQ, NBQ, DCK, WCK, BQK, NBK)                                                                \
    FA_DOT(D)                                                                                                  \
    FA_DQ(D, WCQ, BNQ, NBQ)                                                                                       \
    FA_DKV(D, DCK, WCK, BQK, NBK, bf16, bf16_t)                                                                \
    FA_DKV(D, DCK, WCK, BQK, NBK, f32, float)

FA_BWD(64, 1, 64, 2, 64, 1, 64, 2)
FA_BWD(96, 1, 64, 2, 96, 1, 64, 2)
FA_BWD(128, 1, 64, 2, 128, 1, 64, 2)
FA_BWD(256, 1, 32, 1, 256, 2, 64, 2)
FA_BWD(512, 2, 32, 1, 256, 2, 32, 1)

extern "C" __global__ void flash_dkv_reduce_bf16(const float* wk, const float* wv, bf16_t* dK, bf16_t* dV,
                                                 long long n, int hsplit, int flags) {
    fa::dkv_reduce_impl<bf16_t>(wk, wv, dK, dV, n, hsplit, flags);
}
extern "C" __global__ void flash_dkv_reduce_f32(const float* wk, const float* wv, float* dK, float* dV, long long n,
                                                int hsplit, int flags) {
    fa::dkv_reduce_impl<float>(wk, wv, dK, dV, n, hsplit, flags);
}

extern "C" __global__ void flash_dsink(const float* sinks, const float* LSE, const float* Di, float* dsink, int B,
                                       int S, int Hq, int accumulate) {
    fa::dsink_impl(sinks, LSE, Di, dsink, B, S, Hq, accumulate);
}
