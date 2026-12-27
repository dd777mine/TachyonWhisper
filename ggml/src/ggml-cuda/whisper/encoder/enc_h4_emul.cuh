#pragma once
// [Wispher-Custom] whisper/encoder/enc_h4_emul.cuh — ЭМУЛЯЦИЯ точности W4A4 (поворот Адамара + INT4 на строку) поверх INT8-пути.
// Назначение: до написания INT4-ядра узнать, какие GEMM/внимание выдерживают 4 бита. Скорость не меняется (лишние проходы).
// Схема для строки x: v = деквант(x) -> H (блоки WH4_HB, ортонормированный) -> квант s4 по строке (amax*alpha/7) ->
//                     деквант -> H^-1 (= H) -> реквант INT8 по строке. Эквивалентно (Hx)_q4 · (Hw) при точных весах.
// Ручки (маски битов): WENC_H4  — активации: 1 QKV-вход, 2 Out-вход, 4 FC1-вход, 8 FC2-вход, 16 Q и K внимания, 32 V внимания;
//                      WENC_H4W — веса (строчный путь): 1 QKV, 2 Out, 4 FC1.
//                      WENC_H4_HB — размер блока Адамара (степень 2, по умолчанию 128); WENC_H4_ALPHA — клиппинг (по умолчанию 1.0).
// Включается ТОЛЬКО из whisper-encoder.cu.

static inline int wenc_h4_mask()  { static const int m = getenv("WENC_H4")  ? atoi(getenv("WENC_H4"))  : 0; return m; }
static inline int wenc_h4w_mask() { static const int m = getenv("WENC_H4W") ? atoi(getenv("WENC_H4W")) : 0; return m; }
static inline int wenc_h4_hb()    { static const int m = getenv("WENC_H4_HB") ? atoi(getenv("WENC_H4_HB")) : 128; return m; }
static inline float wenc_h4_alpha() { static const float a = getenv("WENC_H4_ALPHA") ? (float)atof(getenv("WENC_H4_ALPHA")) : 1.0f; return a; }

// Ортонормированное FWHT по блокам hb внутри v[0..n) (SMEM), все потоки CTA
__device__ static void wh4_fwht(float * v, int n, int hb) {
    for (int h = 1; h < hb; h <<= 1) {
        for (int p = threadIdx.x; p < n / 2; p += blockDim.x) {
            const int blk = p / (hb / 2), w = p % (hb / 2);
            const int i = blk * hb + (w / h) * 2 * h + (w % h), j = i + h;
            const float a = v[i], b = v[j];
            v[i] = a + b; v[j] = a - b;
        }
        __syncthreads();
    }
    const float s = rsqrtf((float)hb);
    for (int k = threadIdx.x; k < n; k += blockDim.x) v[k] *= s;
    __syncthreads();
}

__device__ static float wh4_block_amax(float m) {
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        m = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (threadIdx.x == 0) red[0] = m;
    }
    __syncthreads();
    const float r = red[0];
    __syncthreads();
    return r;
}

// Общая часть: v (SMEM, n) -> H -> s4 по строке -> H^-1; возвращает amax результата
__device__ static float wh4_roundtrip(float * v, int n, int hb, float alpha) {
    wh4_fwht(v, n, hb);
    float m = 0.f;
    for (int k = threadIdx.x; k < n; k += blockDim.x) m = fmaxf(m, fabsf(v[k]));
    const float amax = wh4_block_amax(m) * alpha;
    const float s = amax > 0.f ? amax / 7.0f : 1.0f, inv = amax > 0.f ? 7.0f / amax : 0.f;
    for (int k = threadIdx.x; k < n; k += blockDim.x) v[k] = (float)max(-8, min(7, __float2int_rn(v[k] * inv))) * s;
    __syncthreads();
    wh4_fwht(v, n, hb);
    m = 0.f;
    for (int k = threadIdx.x; k < n; k += blockDim.x) m = fmaxf(m, fabsf(v[k]));
    return wh4_block_amax(m);
}

// Активации во фрагментной раскладке m8n8k16 (Af) с масштабом на строку (arow, float) ИЛИ на группу 128 (gscale, half)
__global__ static void wenc_h4_emul_act_kernel(uint32_t * __restrict__ Af, float * __restrict__ arow, __half * __restrict__ gscale,
                                               int M, int K, int hb, float alpha) {
    extern __shared__ float wh4_v[];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int mt = row >> 3, r8 = row & 7, KG = K / 128;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const uint32_t word = Af[((size_t)mt * (K / 16) + k / 16) * 32 + r8 * 4 + (k % 16) / 4];
        const int q = (int8_t)(word >> (8 * (k & 3)));
        const float sc = gscale ? __half2float(gscale[(size_t)row * KG + k / 128]) : arow[row];
        wh4_v[k] = (float)q * sc;
    }
    __syncthreads();
    const float amax = wh4_roundtrip(wh4_v, K, hb, alpha);
    const float inv = amax > 0.f ? 127.0f / amax : 0.f;
    for (int kc = threadIdx.x; kc < K / 4; kc += blockDim.x) {
        const int k = kc * 4;
        uint32_t o = 0;
        #pragma unroll
        for (int b = 0; b < 4; ++b) o |= (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(wh4_v[k + b] * inv))) << (8 * b);
        Af[((size_t)mt * (K / 16) + k / 16) * 32 + r8 * 4 + (k % 16) / 4] = o;
    }
    __syncthreads();
    const float ns = amax > 0.f ? amax / 127.0f : 1.0f;
    if (gscale) { for (int g = threadIdx.x; g < KG; g += blockDim.x) gscale[(size_t)row * KG + g] = __float2half(ns); }
    else if (threadIdx.x == 0) arow[row] = ns;
}

// Веса строчного пути: B8 в тайловой раскладке [n/128][k/64][128][64], масштаб строки snb[n]
__global__ static void wenc_h4_emul_w_kernel(uint8_t * __restrict__ B8, float * __restrict__ snb, int N, int K, int hb, float alpha) {
    extern __shared__ float wh4_v[];
    const int n = blockIdx.x;
    if (n >= N) return;
    auto idx = [&](int k) { return ((size_t)(n / 128) * (K / 64) + k / 64) * (128 * 64) + (size_t)(n % 128) * 64 + (k % 64); };
    for (int k = threadIdx.x; k < K; k += blockDim.x) wh4_v[k] = (float)(int8_t)B8[idx(k)] * snb[n];
    __syncthreads();
    const float amax = wh4_roundtrip(wh4_v, K, hb, alpha);
    const float inv = amax > 0.f ? 127.0f / amax : 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) B8[idx(k)] = (uint8_t)(int8_t)max(-127, min(127, __float2int_rn(wh4_v[k] * inv)));
    __syncthreads();
    if (threadIdx.x == 0) snb[n] = amax > 0.f ? amax / 127.0f : 1.0f;
}

// Q/K/V внимания в c->qkv (half, строка ld): по голове (64) — H64 + s4 на (строку, голову), обратно в half
__global__ static void wenc_h4_emul_qkv_kernel(__half * __restrict__ qkv, int M, int ld, int col0, int ncols, float alpha) {
    __shared__ float v[256 * 2];
    // блок: 4 головы x 64 = 256 значений одной строки; blockDim = 256
    const int row = blockIdx.x, hgrp = blockIdx.y;
    if (row >= M) return;
    const int c = col0 + hgrp * 256 + threadIdx.x;
    const bool ok = (hgrp * 256 + threadIdx.x) < ncols;
    v[threadIdx.x] = ok ? __half2float(qkv[(size_t)row * ld + c]) : 0.f;
    __syncthreads();
    wh4_fwht(v, 256, 64);
    // amax на голову (64 подряд) через варпы: 2 варпа на голову
    float m = fabsf(v[threadIdx.x]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float * hm = v + 256;
    if ((threadIdx.x & 31) == 0) hm[threadIdx.x >> 5] = m;
    __syncthreads();
    const int head = threadIdx.x >> 6;
    const float amax = fmaxf(hm[head * 2], hm[head * 2 + 1]) * alpha;
    const float s = amax > 0.f ? amax / 7.0f : 1.0f, inv = amax > 0.f ? 7.0f / amax : 0.f;
    const float q = (float)max(-8, min(7, __float2int_rn(v[threadIdx.x] * inv))) * s;
    __syncthreads();
    v[threadIdx.x] = q;
    __syncthreads();
    wh4_fwht(v, 256, 64);
    if (ok) qkv[(size_t)row * ld + c] = __float2half(v[threadIdx.x]);
}

static inline void wenc_h4_act(uint32_t * Af, float * arow, __half * gscale, int M, int K, cudaStream_t st) {
    wenc_h4_emul_act_kernel<<<M, 256, K * sizeof(float), st>>>(Af, arow, gscale, M, K, wenc_h4_hb(), wenc_h4_alpha());
}
static inline void wenc_h4_w(uint8_t * B8, float * snb, int N, int K, cudaStream_t st) {
    wenc_h4_emul_w_kernel<<<N, 256, K * sizeof(float), st>>>(B8, snb, N, K, wenc_h4_hb(), wenc_h4_alpha());
}
static inline void wenc_h4_qkv(__half * qkv, int M, int ld, int col0, int ncols, cudaStream_t st) {
    wenc_h4_emul_qkv_kernel<<<dim3(M, (ncols + 255) / 256), 256, 0, st>>>(qkv, M, ld, col0, ncols, wenc_h4_alpha());
}
