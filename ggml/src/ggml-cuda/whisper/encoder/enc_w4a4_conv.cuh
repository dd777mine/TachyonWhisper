#pragma once
// [Wispher-Custom] whisper/encoder/enc_w4a4_conv.cuh — conv2 энкодера на W4A4-GEMM (секция 'W4C1' блоба, enc_w4a4_weights.cuh).
// Включается ТОЛЬКО из whisper-encoder.cu (единая единица трансляции).
//
// conv1 (fp16, whisper-conv.cu) пишет выход время-мажор [окно][3000][1280] half; здесь: im2col + Адамар 256 + INT4 одним ядром
// (wenc_w4a_quant_k1280<..., 3840, CONV>), GEMM N 1280 x K 3840 с GELU в эпилоге — сразу в поток остатка c->s [M][1280] half.
// Позиционное вложение добавляет whisper_cuda_enc_forward (флаг s_wconv_in_s вместо транспонирования d_conv_out).
// WENC_W4C=0 — conv2 по старому fp16-пути.

static bool s_wconv_in_s = false;   // c->s уже содержит GELU(conv2) текущего пакета (без e_pe)

// c->s[m][k] += e_pe[t][k] (t = m % 1500), по 8 каналов на нить
__global__ void wenc_add_pe_kernel(half * __restrict__ s, const float * __restrict__ pe, int M) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;   // индекс восьмёрки
    if (i >= (size_t)M * 160) return;
    const int m = (int)(i / 160), k8 = (int)(i % 160), t = m % 1500;
    uint4 u = reinterpret_cast<uint4 *>(s)[i];
    __half2 * h2 = reinterpret_cast<__half2 *>(&u);
    const float4 * p4 = reinterpret_cast<const float4 *>(pe + (size_t)t * 1280 + k8 * 8);
    const float4 a = p4[0], b = p4[1];
    const float pv[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float2 f = __half22float2(h2[e]);
        h2[e] = __floats2half2_rn(f.x + pv[2 * e], f.y + pv[2 * e + 1]);
    }
    reinterpret_cast<uint4 *>(s)[i] = u;
}

static inline bool wenc_w4c_enabled() {
    static const bool off = getenv("WENC_W4C") && atoi(getenv("WENC_W4C")) == 0;
    return !off && wenc_w4a4_load() && s_w4c_ok;
}

// h1 — выход conv1 время-мажор; результат GELU(conv2) -> c->s. Рабочая память A/сдвигов — d_conv_buf (выход conv2 в float не нужен).
static cudaError_t wenc_conv2_w4a4(whisper_cuda_enc_ctx * c, const half * h1, int B, cudaStream_t st) {
    const int M = B * 1500, Mp = (M + W4K_BM - 1) / W4K_BM * W4K_BM;
    if (M > c->max_M) return cudaErrorInvalidValue;
    wenc_calib_conv2(h1, B, st);   // [Wispher-Custom] калибровка GPTQ (WENC_CALIB)
    uint8_t * A = (uint8_t *)c->d_conv_buf;
    uint8_t * sap = A + (((size_t)(3840 / 128) * Mp * 64 + 255) & ~(size_t)255);
    wenc_w4a_quant_k1280<false, half, 3840, true><<<dim3(Mp / 8), dim3(32, 8), 0, st>>>(h1, nullptr, nullptr, 0, 0.f, M, Mp, A, sap, c->arow);
    cudaError_t e = wenc_w4a_gemm<W4A_3B, W4A_GELU>(A, sap, c->arow, s_w4c, nullptr, c->s, M, Mp, st);
    if (e == cudaSuccess) s_wconv_in_s = true;
    return e;
}
