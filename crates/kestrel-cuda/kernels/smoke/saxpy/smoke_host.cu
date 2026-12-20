// Toolchain smoke kernel (nvcc path): out = a * x + y in FP32, one element per thread.
// The kernel itself lives in saxpy.cuh, shared with the NVRTC path.
//
// The host wrappers use a C ABI and only the CUDA runtime API, so Rust calls them
// directly. Every wrapper returns a cudaError_t (0 on success) and never aborts the
// process. Compiling this file needs nvcc and a host C++ compiler (g++).

#include <cuda_runtime.h>

#include <stddef.h>
#include <string.h>

extern "C" {

typedef struct {
    char name[256];
    int device_count;
    int device;
    int cc_major;
    int cc_minor;
    int multiprocessors;
    size_t total_global_mem;
    int driver_version;
    int runtime_version;
} kestrel_device_info;

}  // extern "C"

#include "saxpy.cuh"

extern "C" {

int kestrel_device_info_query(kestrel_device_info* info) {
    memset(info, 0, sizeof(*info));
    cudaError_t err = cudaDriverGetVersion(&info->driver_version);
    if (err != cudaSuccess) return (int)err;
    err = cudaRuntimeGetVersion(&info->runtime_version);
    if (err != cudaSuccess) return (int)err;
    err = cudaGetDeviceCount(&info->device_count);
    if (err != cudaSuccess) return (int)err;
    err = cudaGetDevice(&info->device);
    if (err != cudaSuccess) return (int)err;
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, info->device);
    if (err != cudaSuccess) return (int)err;
    strncpy(info->name, prop.name, sizeof(info->name) - 1);
    info->cc_major = prop.major;
    info->cc_minor = prop.minor;
    info->multiprocessors = prop.multiProcessorCount;
    info->total_global_mem = prop.totalGlobalMem;
    return 0;
}

// Copies x and y to the device, runs the kernel, copies the result back to out.
// elapsed_ms receives the kernel time measured with CUDA events (diagnostic only).
int kestrel_saxpy(size_t n, float a, const float* x, const float* y, float* out,
                  float* elapsed_ms) {
    float *dx = NULL, *dy = NULL, *dout = NULL;
    cudaEvent_t start = NULL, stop = NULL;
    size_t bytes = n * sizeof(float);
    cudaError_t err = cudaSuccess;

#define KESTREL_CHECK(call)          \
    do {                             \
        err = (call);                \
        if (err != cudaSuccess) goto done; \
    } while (0)

    KESTREL_CHECK(cudaMalloc((void**)&dx, bytes));
    KESTREL_CHECK(cudaMalloc((void**)&dy, bytes));
    KESTREL_CHECK(cudaMalloc((void**)&dout, bytes));
    KESTREL_CHECK(cudaMemcpy(dx, x, bytes, cudaMemcpyHostToDevice));
    KESTREL_CHECK(cudaMemcpy(dy, y, bytes, cudaMemcpyHostToDevice));
    KESTREL_CHECK(cudaEventCreate(&start));
    KESTREL_CHECK(cudaEventCreate(&stop));
    {
        const unsigned int threads = 256;
        const unsigned int blocks = (unsigned int)((n + threads - 1) / threads);
        KESTREL_CHECK(cudaEventRecord(start));
        if (n > 0) {
            kestrel_saxpy_kernel<<<blocks, threads>>>(n, a, dx, dy, dout);
        }
        KESTREL_CHECK(cudaGetLastError());
        KESTREL_CHECK(cudaEventRecord(stop));
        KESTREL_CHECK(cudaEventSynchronize(stop));
        KESTREL_CHECK(cudaEventElapsedTime(elapsed_ms, start, stop));
    }
    KESTREL_CHECK(cudaMemcpy(out, dout, bytes, cudaMemcpyDeviceToHost));

#undef KESTREL_CHECK

done:
    if (start) cudaEventDestroy(start);
    if (stop) cudaEventDestroy(stop);
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dout);
    return (int)err;
}

const char* kestrel_cuda_error_string(int code) {
    return cudaGetErrorString((cudaError_t)code);
}

}  // extern "C"
