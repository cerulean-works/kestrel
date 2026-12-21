// Token embedding lookup.
//   forward:  out[t, :] = scale * table[ids[t], :]           (F32 table, F32 out)
//   backward: dtable[ids[t], :] += scale * dout[t, :]
//     embed_bwd:        atomic adds (order of a repeated id's additions is not fixed)
//     embed_bwd_sorted: deterministic; positions grouped by id on the host
//                       (`order`, `offsets`, `uniq`), one block per distinct id
//                       summing its rows in position order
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

extern "C" __global__ void embed_bwd_sorted(const int* __restrict__ uniq, const int* __restrict__ offsets,
                                            const int* __restrict__ order, const float* __restrict__ dout,
                                            float* __restrict__ dtable, int D, float scale) {
    const int u = blockIdx.x;
    const int id = uniq[u];
    const int lo = offsets[u], hi = offsets[u + 1];
    float* row = dtable + (i64)id * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float acc = 0.0f;
        for (int j = lo; j < hi; ++j) acc += dout[(i64)order[j] * D + i];
        row[i] += scale == 1.0f ? acc : acc * scale;
    }
}

// With a padding row (`nn.Embedding(padding_idx=pad)`, Gemma 4: pad 0): that row gets no
// lookup gradient. Same sums as the kernels above for every other row (bitwise).
extern "C" __global__ void embed_bwd_pad(const int* __restrict__ ids, const float* __restrict__ dout,
                                         float* __restrict__ dtable, int D, int V, float scale, int pad) {
    const i64 t = blockIdx.x;
    const int id = ids[t];
    if (id < 0 || id >= V || id == pad) return;
    const float* g = dout + t * D;
    float* row = dtable + (i64)id * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) atomicAdd(row + i, scale == 1.0f ? g[i] : g[i] * scale);
}

extern "C" __global__ void embed_bwd_sorted_pad(const int* __restrict__ uniq, const int* __restrict__ offsets,
                                                const int* __restrict__ order, const float* __restrict__ dout,
                                                float* __restrict__ dtable, int D, float scale, int pad) {
    const int u = blockIdx.x;
    const int id = uniq[u];
    if (id == pad) return;
    const int lo = offsets[u], hi = offsets[u + 1];
    float* row = dtable + (i64)id * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float acc = 0.0f;
        for (int j = lo; j < hi; ++j) acc += dout[(i64)order[j] * D + i];
        row[i] += scale == 1.0f ? acc : acc * scale;
    }
}
