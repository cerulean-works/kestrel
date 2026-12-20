// Flash attention forward entry points, one per head dim (see flash.cuh).
#include "attention/flash/flash.cuh"

#define FA_FWD(D, DO, NB)                                                                                          \
    extern "C" __global__ void __launch_bounds__(128) flash_fwd_d##D(                                          \
        const bf16_t* Q, const bf16_t* K, const bf16_t* V, bf16_t* O, float* LSE, const int* ds,             \
        const float* sinks, int S, int Hq, int Hkv, int window, float scale) {                                \
        fa::fwd_impl<D, DO, NB>(Q, K, V, O, LSE, ds, sinks, S, Hq, Hkv, window, scale);                          \
    }
// (head dim, output columns per CTA, K/V buffers); must match `plan()` in mod.rs.
FA_FWD(64, 64, 2)
FA_FWD(96, 96, 2)
FA_FWD(128, 128, 2)
FA_FWD(256, 256, 1)
FA_FWD(512, 256, 1)
