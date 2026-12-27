#pragma once
#include "whisper/config/precision_plan.h"
// [Wispher-Custom] whisper/encoder/enc_weights_w4.cuh — конвертация весов Q4_K -> W4 (Hadamard), in-place
// Включается ТОЛЬКО из whisper-encoder.cu (единая единица трансляции: тот же код ядер, что и до разбиения).

// ============================================================================
//  Stage 7: W4A4KV4 Native Turing INT4 m8n8k32 (QuaRot Walsh-Hadamard FWHT64)
//  Peak Turing Tensor Core compute: 226 TOPS INT4 (m8n8k32.s4.s4.s32)
// ============================================================================

#define W4_STRIDE 9

// Weight converter: block_q4_K -> W4 (packed uint32_t) + FP16 scales + FP16 DC w0
__global__ void convert_q4k_to_w4_hadamard_kernel(
    const block_q4_K * __restrict__ src_q4k,
    uint32_t * __restrict__ dst_w4,
    __half * __restrict__ dst_scale,
    __half * __restrict__ dst_w0,
    int N, int K
) {
    int group_idx = blockIdx.x; // 0 .. (K/64 - 1)
    int row_n = blockIdx.y;     // 0 .. N - 1
    int lane = threadIdx.x;     // 0 .. 31

    if (row_n >= N || group_idx >= (K / 64)) return;

    int block_k = group_idx / 4;
    int il = group_idx % 4;
    int is = 2 * il;

    const block_q4_K * b = src_q4k + (size_t)row_n * (K / QK_K) + block_k;

    const float dall = __low2float(b->dm);
    const float dmin = __high2float(b->dm);

    uint8_t sc0, m0, sc1, m1;
    wenc_get_scale_min_k4(is + 0, b->scales, sc0, m0);
    wenc_get_scale_min_k4(is + 1, b->scales, sc1, m1);
    const float d1 = dall * sc0; const float m_val1 = dmin * m0;
    const float d2 = dall * sc1; const float m_val2 = dmin * m1;

    float x0, x1;
    const uint8_t * q_base = b->qs + 32 * il;

    auto get_dequant_val = [&](int idx) -> float {
        if (idx < 32) {
            uint8_t q_byte = q_base[idx];
            return d1 * float(q_byte & 0xF) - m_val1;
        } else {
            uint8_t q_byte = q_base[idx - 32];
            return d2 * float(q_byte >> 4) - m_val2;
        }
    };

    x0 = get_dequant_val(lane * 2 + 0);
    x1 = get_dequant_val(lane * 2 + 1);

    // Pure Walsh-Hadamard H64 without Bernoulli signs
    fwht64_reg(x0, x1, lane);

    // Exact DC-Channel separation: lane 0 isolates (H64 w)_0
    float w0_val = 0.0f;
    if (lane == 0) {
        w0_val = x0;
        x0 = 0.0f; // Zero out DC so AC dynamic range [-8, +7] is uncorrupted
    }

    float amax = fmaxf(fabsf(x0), fabsf(x1));
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, mask));
    }

    float scale = (amax * 0.95f) / 7.0f;
    float inv_scale = (scale > 1e-8f) ? (1.0f / scale) : 0.0f;

    int q0 = max(-8, min(7, int(roundf(x0 * inv_scale))));
    int q1 = max(-8, min(7, int(roundf(x1 * inv_scale))));

    uint32_t u0 = uint32_t(q0) & 0xF;
    uint32_t u1 = uint32_t(q1) & 0xF;
    uint32_t byte_val = (u1 << 4) | u0;

    uint32_t b0 = __shfl_sync(0xffffffff, byte_val, (lane & ~3) + 0);
    uint32_t b1 = __shfl_sync(0xffffffff, byte_val, (lane & ~3) + 1);
    uint32_t b2 = __shfl_sync(0xffffffff, byte_val, (lane & ~3) + 2);
    uint32_t b3 = __shfl_sync(0xffffffff, byte_val, (lane & ~3) + 3);

    uint32_t word_val = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

    if ((lane & 3) == 0) {
        int word_idx = group_idx * 8 + (lane / 4);
        dst_w4[(size_t)row_n * (K / 8) + word_idx] = word_val;
    }

    if (lane == 0) {
        dst_scale[(size_t)row_n * (K / 64) + group_idx] = __float2half(scale);
        dst_w0[(size_t)row_n * (K / 64) + group_idx]    = __float2half(w0_val);
    }
}

// Временный буфер конвертации весов (макс. FC1: 3.48 МБ); освобождается в whisper_cuda_encoder_free_scratch.
static void * s_tmp_w4 = nullptr;
static void wenc_free_tmp_w4() {
    if (s_tmp_w4) { cudaFree(s_tmp_w4); s_tmp_w4 = nullptr; }
}

static void wenc_convert_weights_w4a4(whisper_cuda_enc_layer_w * w, cudaStream_t stream) {
    int K = w->K, N1 = w->N1, N2 = w->N2;

    const wenc_precision_plan & plan = wenc_precision_plan_get();
    const bool conv_qkv = plan.w4_qkv;
    const bool conv_o   = plan.w4_o;
    const bool conv_fc1 = plan.w4_fc1;
    const bool conv_fc2 = plan.w4_fc2;

    if (!s_tmp_w4 && (conv_qkv || conv_o || conv_fc1 || conv_fc2)) {
        // Max size is FC1: 3.48 MB
        cudaMalloc(&s_tmp_w4, 4 * 1024 * 1024);
    }

    // 1. QKV: [3*K, K] = [3840, 1280]
    // In-place packing: converted W4 (128B) + scale (8B) + w0 (8B) = 144B fits directly inside block_q4_K!
    if (conv_qkv) {
        const size_t w4_qkv_bytes = size_t(3 * K) * (K / 8) * sizeof(uint32_t);
        const size_t sw_qkv_bytes = size_t(3 * K) * (K / 64) * sizeof(__half);
        const size_t w0_qkv_bytes = size_t(3 * K) * (K / 64) * sizeof(__half);
        uint32_t * tmp_w4_qkv = (uint32_t *)s_tmp_w4;
        __half   * tmp_sw_qkv = (__half *)((char *)s_tmp_w4 + w4_qkv_bytes);
        __half   * tmp_w0_qkv = (__half *)((char *)s_tmp_w4 + w4_qkv_bytes + sw_qkv_bytes);
        convert_q4k_to_w4_hadamard_kernel<<<dim3(K / 64, 3 * K), 32, 0, stream>>>(
            (const block_q4_K *)w->w_qkv, tmp_w4_qkv, tmp_sw_qkv, tmp_w0_qkv, 3 * K, K);
        cudaMemcpyAsync((void *)w->w_qkv, s_tmp_w4, w4_qkv_bytes + sw_qkv_bytes + w0_qkv_bytes, cudaMemcpyDeviceToDevice, stream);
        w->w4_qkv = (uint32_t *)w->w_qkv;
        w->sw_qkv = (__half *)((char *)w->w_qkv + w4_qkv_bytes);
        w->w0_qkv = (__half *)((char *)w->w_qkv + w4_qkv_bytes + sw_qkv_bytes);
    } else {
        w->w4_qkv = nullptr;
        w->sw_qkv = nullptr;
        w->w0_qkv = nullptr;
    }

    // 2. Out: [K, K] = [1280, 1280]
    if (conv_o) {
        const size_t w4_o_bytes = size_t(K) * (K / 8) * sizeof(uint32_t);
        const size_t sw_o_bytes = size_t(K) * (K / 64) * sizeof(__half);
        const size_t w0_o_bytes = size_t(K) * (K / 64) * sizeof(__half);
        uint32_t * tmp_w4_o = (uint32_t *)s_tmp_w4;
        __half   * tmp_sw_o = (__half *)((char *)s_tmp_w4 + w4_o_bytes);
        __half   * tmp_w0_o = (__half *)((char *)s_tmp_w4 + w4_o_bytes + sw_o_bytes);
        convert_q4k_to_w4_hadamard_kernel<<<dim3(K / 64, K), 32, 0, stream>>>(
            (const block_q4_K *)w->w_o, tmp_w4_o, tmp_sw_o, tmp_w0_o, K, K);
        cudaMemcpyAsync((void *)w->w_o, s_tmp_w4, w4_o_bytes + sw_o_bytes + w0_o_bytes, cudaMemcpyDeviceToDevice, stream);
        w->w4_o = (uint32_t *)w->w_o;
        w->sw_o = (__half *)((char *)w->w_o + w4_o_bytes);
        w->w0_o = (__half *)((char *)w->w_o + w4_o_bytes + sw_o_bytes);
    } else {
        w->w4_o = nullptr;
        w->sw_o = nullptr;
        w->w0_o = nullptr;
    }

    // 3. FC1: [N1, K] = [5120, 1280]
    if (conv_fc1) {
        const size_t w4_0_bytes = size_t(N1) * (K / 8) * sizeof(uint32_t);
        const size_t sw_0_bytes = size_t(N1) * (K / 64) * sizeof(__half);
        const size_t w0_0_bytes = size_t(N1) * (K / 64) * sizeof(__half);
        uint32_t * tmp_w4_0 = (uint32_t *)s_tmp_w4;
        __half   * tmp_sw_0 = (__half *)((char *)s_tmp_w4 + w4_0_bytes);
        __half   * tmp_w0_0 = (__half *)((char *)s_tmp_w4 + w4_0_bytes + sw_0_bytes);
        convert_q4k_to_w4_hadamard_kernel<<<dim3(K / 64, N1), 32, 0, stream>>>(
            (const block_q4_K *)w->w_0, tmp_w4_0, tmp_sw_0, tmp_w0_0, N1, K);
        cudaMemcpyAsync((void *)w->w_0, s_tmp_w4, w4_0_bytes + sw_0_bytes + w0_0_bytes, cudaMemcpyDeviceToDevice, stream);
        w->w4_0 = (uint32_t *)w->w_0;
        w->sw_0 = (__half *)((char *)w->w_0 + w4_0_bytes);
        w->w0_0 = (__half *)((char *)w->w_0 + w4_0_bytes + sw_0_bytes);
    } else {
        w->w4_0 = nullptr;
        w->sw_0 = nullptr;
        w->w0_0 = nullptr;
    }

    // 4. FC2: [N2, N1] = [1280, 5120]
    if (conv_fc2) {
        const size_t w4_1_bytes = size_t(N2) * (N1 / 8) * sizeof(uint32_t);
        const size_t sw_1_bytes = size_t(N2) * (N1 / 64) * sizeof(__half);
        const size_t w0_1_bytes = size_t(N2) * (N1 / 64) * sizeof(__half);
        uint32_t * tmp_w4_1 = (uint32_t *)s_tmp_w4;
        __half   * tmp_sw_1 = (__half *)((char *)s_tmp_w4 + w4_1_bytes);
        __half   * tmp_w0_1 = (__half *)((char *)s_tmp_w4 + w4_1_bytes + sw_1_bytes);
        convert_q4k_to_w4_hadamard_kernel<<<dim3(N1 / 64, N2), 32, 0, stream>>>(
            (const block_q4_K *)w->w_1, tmp_w4_1, tmp_sw_1, tmp_w0_1, N2, N1);
        cudaMemcpyAsync((void *)w->w_1, s_tmp_w4, w4_1_bytes + sw_1_bytes + w0_1_bytes, cudaMemcpyDeviceToDevice, stream);
        w->w4_1 = (uint32_t *)w->w_1;
        w->sw_1 = (__half *)((char *)w->w_1 + w4_1_bytes);
        w->w0_1 = (__half *)((char *)w->w_1 + w4_1_bytes + sw_1_bytes);
    } else {
        w->w4_1 = nullptr;
        w->sw_1 = nullptr;
        w->w0_1 = nullptr;
    }
}
