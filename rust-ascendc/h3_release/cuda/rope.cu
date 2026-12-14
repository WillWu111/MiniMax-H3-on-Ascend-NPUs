// Paired H3 RoPE on contiguous [batch, tokens, heads, width] BF16 tensors.
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace {
using bf16 = __nv_bfloat16;

__device__ __forceinline__ float rounded(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ void rotate(
    const bf16* x, bf16* out, int i, int j, float ci, float cj, float si, float sj) {
    const float a = __bfloat162float(x[i]);
    const float b = __bfloat162float(x[j]);
    // Match Diffusers' BF16 products and separate BF16 sum, not an FP32 FMA.
    out[i] = __float2bfloat16_rn(rounded(a * ci) + rounded(-b * si));
    out[j] = __float2bfloat16_rn(rounded(b * cj) + rounded(a * sj));
}

__global__ void rope_pair(const bf16* q, const bf16* k, const float* cos, const float* sin,
                          bf16* qo, bf16* ko, int pairs, int tokens, int heads, int width, int rotary) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pairs) return;
    const int row = p / (width / 2);
    const int col = p % (width / 2);
    const int base = row * width;
    const int half_r = rotary / 2;
    if (col < half_r) {
        const int t = (row / heads % tokens) * rotary + col;
        const float ci = rounded(cos[t]), cj = rounded(cos[t + half_r]);
        const float si = rounded(sin[t]), sj = rounded(sin[t + half_r]);
        const int i = base + col;
        rotate(q, qo, i, i + half_r, ci, cj, si, sj);
        rotate(k, ko, i, i + half_r, ci, cj, si, sj);
    } else {
        // H3 rotates the first 96 of 128 channels; other even widths work too.
        const int i = base + half_r + col, j = base + width / 2 + col;
        qo[i] = q[i];
        qo[j] = q[j];
        ko[i] = k[i];
        ko[j] = k[j];
    }
}
}  // namespace

extern "C" int h3_rope_pair_bf16_v1(
    const bf16* q, const bf16* k, const float* cos, const float* sin, bf16* qo, bf16* ko,
    int n, int tokens, int heads, int width, int rotary, cudaStream_t stream) {
    if (!q || !k || !cos || !sin || !qo || !ko || n <= 0 || tokens <= 0 || heads <= 0 ||
        width <= 0 || width % 2 || rotary <= 0 || rotary % 2 || rotary > width ||
        n % width || n / width % heads || n / width / heads % tokens)
        return cudaErrorInvalidValue;
    // Do not turn an earlier asynchronous CUDA failure into a backend fallback.
    const auto pending = cudaPeekAtLastError();
    if (pending != cudaSuccess) return pending;
    const int pairs = n / 2;
    rope_pair<<<(pairs + 255) / 256, 256, 0, stream>>>(
        q, k, cos, sin, qo, ko, pairs, tokens, heads, width, rotary);
    const auto err = cudaGetLastError();
    if (err == cudaErrorNoKernelImageForDevice || err == cudaErrorInvalidDeviceFunction ||
        err == cudaErrorUnsupportedPtxVersion) return -1;
    return err;
}
