// Shifted labels for next-token (shift 1) and multi-token prediction (shift 1 + depth).
//   out[t] = tokens[t + shift]   when t + shift is in t's row and, with `document`,
//                                in t's document (doc_start equal; rows are `s` tokens)
//          = -1                  otherwise
#include "common/kestrel.cuh"
using namespace kst;

extern "C" __global__ void mtp_labels(const int* __restrict__ tokens, const int* __restrict__ doc_start,
                                      int* __restrict__ out, i64 n, int s, int shift, int document) {
    const i64 t = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (t >= n) return;
    const int i = (int)(t % s);
    const i64 row0 = t - i;
    const int j = i + shift;
    const bool ok = j < s && (!document || doc_start[row0 + j] == doc_start[t]);
    out[t] = ok ? tokens[row0 + j] : -1;
}
