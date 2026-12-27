#pragma once

#include "ggml-backend.h"
#include <cstddef>
#include <cstdint>

#ifndef WHISPER_CONV_NCTX
#define WHISPER_CONV_NCTX 1500
#endif


#ifdef __cplusplus
extern "C" {
#endif

// Returns false if current device < sm_75
GGML_BACKEND_API bool whisper_cuda_conv1d_supported(void);

// Fast fused Conv1D on GPU (sm_75 Tensor Cores)
//   d_mel : [B][128][3000]   F32 (time-contiguous)
//   d_w1  : [1280][128][3]   F16
//   d_b1  : [1280]           F32
//   d_w2  : [1280][1280][3]  F16
//   d_b2  : [1280]           F32
//   d_out : [B][1280][1500]  F32 (time-contiguous)
GGML_BACKEND_API bool whisper_cuda_conv1d_fused(
        const float * d_mel,
        const void  * d_w1,
        const float * d_b1,
        const void  * d_w2,
        const float * d_b2,
        float       * d_out,
        int           n_ctx,
        int           B,
        void        * stream);

// Pinned host staging buffer
GGML_BACKEND_API float * whisper_cuda_conv1d_mel_staging(size_t bytes);

// Free scratch buffers
GGML_BACKEND_API void whisper_cuda_conv1d_free_scratch(void);
GGML_BACKEND_API bool whisper_cuda_conv1d_fused_dev(const float * d_mel, int n_len, const int * offs, const void * d_w1, const float * d_b1,
                                                    const void * d_w2, const float * d_b2, float * d_out, int n_ctx, int B, void * stream);

#ifdef __cplusplus
}
#endif
