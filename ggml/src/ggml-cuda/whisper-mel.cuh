#pragma once

#include "ggml-backend.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Fast CUDA log-mel spectrogram computation
// Takes:
//   samples: raw float audio array [n_samples] (Host memory)
//   n_samples: number of samples
//   hann_window: precomputed 400-point Hann window [400]
//   filters_data: mel filters [n_mel * n_fft]
//   n_mel: 128 or 80
//   n_fft: 201 (1 + frame_size / 2)
//   frame_size: 400
//   frame_step: 160
//   out_mel: destination buffer [n_mel * n_len] (Host memory)
//   n_len: number of frames
//   stream_ptr: cudaStream_t (or nullptr for default stream)
GGML_BACKEND_API bool whisper_cuda_mel_compute(
    const float * samples,
    int           n_samples,
    const float * hann_window,
    const float * filters_data,
    int           n_mel,
    int           n_fft,
    int           frame_size,
    int           frame_step,
    float       * out_mel,
    int           n_len,
    void        * stream_ptr);

GGML_BACKEND_API void whisper_cuda_mel_free_scratch(void);
GGML_BACKEND_API void whisper_cuda_mel_reserve(size_t n_samples);
GGML_BACKEND_API const float * whisper_cuda_mel_device(void);
GGML_BACKEND_API bool          whisper_cuda_mel_download(float * dst, size_t n_floats);
GGML_BACKEND_API bool          whisper_cuda_mel_stage_gather(const float * d_src, const int * seg, int n_seg, int n_out, void * stream);
// [Wispher-Custom] ранний mel (см. ggml-cuda.h)
GGML_BACKEND_API bool          whisper_cuda_mel_precompute(const float * d_src, const int * seg, int n_seg, int n_out,
                                                           const float * hann_window, const float * filters_data, int n_mel, int n_fft,
                                                           int frame_size, int frame_step, int n_len);
GGML_BACKEND_API bool          whisper_cuda_mel_staged(int n_samples);

#ifdef __cplusplus
}
#endif
