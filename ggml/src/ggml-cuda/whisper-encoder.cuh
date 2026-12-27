#pragma once

#include "ggml-backend.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stddef.h>
#include <stdint.h>

// ===========================================================================
//  whisper-encoder.cuh
//  Fused Whisper Large-v3-Turbo encoder forward pass for NVIDIA Turing (sm_75)
//  Tensor-Core path. Zero-copy: runs entirely in VRAM.
// ===========================================================================

#include "whisper/config/dims.h"

#define WENC_M      WHISPER_DIM_ENC_FRAMES
#define WENC_K      WHISPER_DIM_D_MODEL
#define WENC_N1     WHISPER_DIM_FFN
#define WENC_N2     WHISPER_DIM_D_MODEL
#define WENC_NH     WHISPER_DIM_N_HEAD
#define WENC_DH     WHISPER_DIM_D_HEAD

#ifdef __cplusplus
extern "C" {
#endif

typedef struct whisper_cuda_enc_layer_w {
    const void * w_qkv;     // [3*K, K] block_q4_K raw pointers (zero extra VRAM!)
    const void * w_o;       // [K,   K] block_q4_K
    float * b_qkv;          // [3*K] fp32
    float * b_o;            // [K]   fp32
    const void * w_0;       // [N1, K] block_q4_K
    const void * w_1;       // [N2, N1] block_q4_K
    float * b_0;            // [N1] fp32
    float * b_1;            // [N2] fp32
    const void * ln1_w; const void * ln1_b;
    const void * ln2_w; const void * ln2_b;
    int ln_is_f16;
    const void * src_w0_q4k;
    const void * src_w1_q4k;
    const void * src_wqkv_q4k;
    const void * src_wo_q4k;
    int K, N1, N2;

    // Pure INT32 GEMM per-channel scales (zero weight expansion in VRAM)
    float  * s_qkv;
    float  * s_o;
    float  * s_0;
    float  * s_1;

    // Stage 7: W4A4KV4 Native INT4 m8n8k32 Tensors (QuaRot FWHT64)
    uint32_t * w4_qkv;    __half * sw_qkv;    __half * w0_qkv;
    uint32_t * w4_o;      __half * sw_o;      __half * w0_o;
    uint32_t * w4_0;      __half * sw_0;      __half * w0_0;
    uint32_t * w4_1;      __half * sw_1;      __half * w0_1;

    // W4P (прогрессивная W4): тензор содержит нагрузку W4P вместо Q4_K (признак — заголовок 'W4P1' в данных весов).
    // QKV: три нагрузки Q|K|V подряд, каждая в слоте Q4_K-размера (K*K/256*144 байт).
    int w4p_qkv, w4p_o, w4p_0, w4p_1;
} whisper_cuda_enc_layer_w;

GGML_BACKEND_API whisper_cuda_enc_layer_w * whisper_cuda_enc_layer_w_get(
        const void * d_w_qkv_q4k, const void * d_w_o_q4k,
        const void * d_w_0_q4k,   const void * d_w_1_q4k,
        const void * d_b_qkv,     const void * d_b_o,
        const void * d_b_0,       const void * d_b_1,
        const void * d_ln1_w,     const void * d_ln1_b,
        const void * d_ln2_w,     const void * d_ln2_b,
        int K, int N1, int N2, int bias_is_f16, int ln_is_f16,
        cudaStream_t stream);

GGML_BACKEND_API void whisper_cuda_enc_layer_w_free(whisper_cuda_enc_layer_w * w);
GGML_BACKEND_API void whisper_cuda_enc_layer_w_free_all(void);

typedef struct whisper_cuda_enc_ctx {
    half   * s;          // [M, K]      residual stream (also final output)
    half   * xn;         // [M, K]      LN output
    half   * qkv;        // [M, 3K]     fused Q|K|V
    half   * o;          // [M, K]      attention output
    half   * y1;         // [M, N1]     FC1 output (post-GELU)
    half   * vt;         // [K, M]      transposed V for flash attention
    float  * rs;         // [M, 2]      row sum / sum-of-squares for LN
    uint32_t * Af;         // [ceil(M/8), Kmax/16, 32] legacy mma-ready fragments
    int16_t  * Asum;       // [M, Kmax/32] legacy row activation partial sums
    half     * Ascale;     // [M, Kmax/GA] legacy grouped activation scales
    uint32_t * Af4;        // [M, N1 / 8] Stage 7 W4A4 mma-ready words
    half     * Ascale4;    // [M, N1 / 64] Stage 7 W4A4 grouped activation scales
    half     * Ay0_4;      // [M, N1 / 64] Stage 13 W4A4 activation DC component y0
    int16_t  * Asum2;      // [M, N1 / 32] FC1 output row activation partial sums
    half     * Ascale2;    // [M, N1 / GA] FC1 output grouped activation scales
    uint8_t  * w8;         // транзитный scratch INT8-весов одной матрицы (<= 1280*5120 байт), переиспользуется
    float    * arow;       // [M] масштаб активаций на строку (строчный GEMM, enc_gemm_row.cuh)
    float    * snb;        // [<= N1] масштабы строк весов текущей матрицы (строчный GEMM)
    float    * d_conv_buf; // [max_M, K] persistent buffer for Conv1D output
    float    * d_enc_buf;  // [max_M, K] persistent buffer for Encoder output
    int        M;
    int        max_M;
    int        device;
} whisper_cuda_enc_ctx;

GGML_BACKEND_API whisper_cuda_enc_ctx * whisper_cuda_enc_ctx_create(int M, cudaStream_t stream);
GGML_BACKEND_API void whisper_cuda_enc_ctx_free(whisper_cuda_enc_ctx * c);

GGML_BACKEND_API bool whisper_cuda_enc_get_io_buffers(
    int      B_chunk,
    float ** out_d_conv,
    float ** out_d_enc,
    void   * stream_ptr);

// Fused forward pass:
//   d_conv_out : [1280, 1500] float (output from Conv1D)
//   d_e_pe     : [1280, 1500] float (positional embeddings)
//   d_enc_out  : [1280, 1500] float (destination in wstate.embd_enc->data)
GGML_BACKEND_API cudaError_t whisper_cuda_enc_forward(
        whisper_cuda_enc_ctx            * c,
        const whisper_cuda_enc_layer_w ** layers,
        int                               n_layers,
        const float                     * d_conv_out,
        const float                     * d_e_pe,
        float                           * d_enc_out,
        const float                     * ln_scale_w,
        const float                     * ln_scale_b,
        float                             eps,
        cudaStream_t                      stream);

GGML_BACKEND_API bool        whisper_cuda_enc_supported(void);

#ifdef __cplusplus
}
#endif
