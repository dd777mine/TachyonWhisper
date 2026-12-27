#pragma once
// [Wispher-Custom] Общие математические примитивы Whisper-ядер (GELU, warp-редукции, FWHT64, упаковка half2).
// Единственное место определения — не копировать в ядра.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// GELU (tanh-приближение), совпадает с ggml-cuda / PyTorch Whisper
__device__ __forceinline__ float wenc_gelu(float x) {
    const float k0 = 0.79788456080286535588f; // sqrt(2/pi)
    const float k1 = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(k0 * x * (1.0f + k1 * x * x)));
}

// Редукции внутри квады (4 лейна MMA-фрагмента)
__device__ __forceinline__ float wenc_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float wenc_warp_sum2(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ uint32_t wenc_f2h(float x, float y) {
    __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<uint32_t *>(&h);
}

// Ортонормальное преобразование Уолша-Адамара длины 64 на варпе (2 элемента на лейн), масштаб 1/8
__device__ __forceinline__ void fwht64_reg(float &x0, float &x1, int lane) {
    float a = x0, b = x1;
    x0 = a + b;
    x1 = a - b;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float y0 = __shfl_xor_sync(0xffffffff, x0, mask);
        float y1 = __shfl_xor_sync(0xffffffff, x1, mask);
        if ((lane & mask) == 0) {
            x0 = x0 + y0;
            x1 = x1 + y1;
        } else {
            x0 = y0 - x0;
            x1 = y1 - x1;
        }
    }
    x0 *= 0.125f;
    x1 *= 0.125f;
}
