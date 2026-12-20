// Token embedding lookup.
//   forward:  out[t, :] = scale * table[ids[t], :]           (F32 table, F32 out)
//   backward: dtable[ids[t], :] += scale * dout[t, :]        (atomic adds; order of
//             additions for a repeated id is not fixed, so the sum is not bitwise
//             reproducible across runs)
// Out-of-range ids produce a zero row and are skipped in backward.
#include "common/kestrel.cuh"
using namespace kst;

extern "C" __global__ void embed_fwd(const int* __restrict__ ids, const float* __restrict__ table,
                                     float* __restrict__ out, int D, int V, float scale) {
    const i64 t = blockIdx.x;
    const int id = ids[t];
    float* o = out + t * D;
    if (id < 0 || id >= V) {
        for (int i = threadIdx.x; i < D; i += blockDim.x) o[i] = 0.0f;
        return;
    }
    const float* row = table + (i64)id * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) o[i] = scale == 1.0f ? row[i] : row[i] * scale;
}

extern "C" __global__ void embed_bwd(const int* __restrict__ ids, const float* __restrict__ dout,
                                     float* __restrict__ dtable, int D, int V, float scale) {
    const i64 t = blockIdx.x;
    const int id = ids[t];
    if (id < 0 || id >= V) return;
    const float* g = dout + t * D;
    float* row = dtable + (i64)id * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) atomicAdd(row + i, scale == 1.0f ? g[i] : g[i] * scale);
}
