// Flash attention forward entry points, one per head dim (see flash.cuh).
#include "attention/flash/flash.cuh"

#define FA_FWD(D, DO)                                                                                          \
    extern "C" __global__ void __launch_bounds__(128) flash_fwd_d##D(                                          \
        const bf16_t* Q, const bf16_t* K, const bf16_t* V, bf16_t* O, float* LSE, const int* ds,             \
        const float* sinks, int S, int Hq, int Hkv, int window, float scale) {                                \
        fa::fwd_impl<D, DO>(Q, K, V, O, LSE, ds, sinks, S, Hq, Hkv, window, scale);                          \
    }
FA_FWD(64, 64)
FA_FWD(96, 96)
FA_FWD(128, 128)
FA_FWD(256, 256)
FA_FWD(512, 256)
