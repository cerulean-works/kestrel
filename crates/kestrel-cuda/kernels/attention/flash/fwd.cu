// Flash attention forward entry points, one per head dim (see flash.cuh).
#include "attention/flash/flash.cuh"

#define FA_FWD(D, WC, NB)                                                                                          \
    extern "C" __global__ void __launch_bounds__(128 * WC) flash_fwd_d##D(                                          \
        const bf16_t* Q, const bf16_t* K, const bf16_t* V, bf16_t* O, float* LSE, const int* ds,             \
        const float* sinks, int S, int Hq, int Hkv, int window, float scale) {                                \
        fa::fwd_impl<D, WC, NB>(Q, K, V, O, LSE, ds, sinks, S, Hq, Hkv, window, scale);                          \
    }
// (head dim, column warps, K/V buffers); must match `plan()` in mod.rs.
FA_FWD(64, 1, 2)
FA_FWD(96, 1, 2)
FA_FWD(128, 1, 2)
FA_FWD(256, 1, 1)
FA_FWD(512, 2, 1)
