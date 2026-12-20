// Device code shared by both CUDA paths, so they run the same kernel:
//  - nvcc ahead of time: included by smoke.cu and linked into the binary;
//  - NVRTC at run time: embedded with include_str! and compiled for the device found.
// Keep it free of includes: NVRTC compiles it without host headers.

extern "C" __global__ void kestrel_saxpy_kernel(unsigned long long n, float a,
                                                const float* __restrict__ x,
                                                const float* __restrict__ y,
                                                float* __restrict__ out) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = fmaf(a, x[i], y[i]);
    }
}
