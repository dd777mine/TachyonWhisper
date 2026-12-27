// [Wispher-Custom] architectures/vega/vega_cuda_stubs.cpp
// Безопасные CPU-заглушки для символов ggml-cuda.h в сборке без NVIDIA CUDA
// (используется ТОЛЬКО при отсутствии GGML_USE_CUDA в ROCm/Vega-сборке).
#include "ggml-cuda.h"
#include <cstddef>
#include <cstdint>

extern "C" {

ggml_backend_t ggml_backend_cuda_init(int) { return nullptr; }
bool ggml_backend_is_cuda(ggml_backend_t) { return false; }
void * ggml_backend_cuda_get_stream(ggml_backend_t) { return nullptr; }
void ggml_backend_cuda_set_stream_priority(ggml_backend_t, int) {}
ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int) { return nullptr; }
bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t *, struct ggml_tensor **, size_t) { return false; }
ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void) { return nullptr; }
int ggml_backend_cuda_get_device_count(void) { return 0; }
void ggml_backend_cuda_get_device_description(int, char * d, size_t s) { if (d && s) d[0] = '\0'; }
void ggml_backend_cuda_get_device_memory(int, size_t * free_b, size_t * total_b) {
    if (free_b) *free_b = 0;
    if (total_b) *total_b = 0;
}
bool ggml_backend_cuda_register_host_buffer(void *, size_t) { return false; }
void ggml_backend_cuda_unregister_host_buffer(void *) {}
ggml_backend_reg_t ggml_backend_cuda_reg(void) { return nullptr; }

void ggml_cuda_memcpy_d2d(void *, const void *, size_t) {}
void ggml_cuda_set_base_suppressed(const uint8_t *, size_t) {}
void ggml_cuda_set_slot_finished(const uint8_t *, int, void *) {}
void ggml_cuda_set_slot_chunk_id(const int32_t *, int, void *) {}
void ggml_cuda_fast_sample(const float *, int, int, int, bool, int, int, int *, int *, void *, const int32_t *, int) {}

const float * whisper_cuda_dec_step(const char *, const struct whisper_cuda_dec_args *) { return nullptr; }
void whisper_cuda_dec_move_slot(void *, void *, int, int, int, int, int, int, void *) {}
void whisper_cuda_d2h(void *, const void *, size_t, void *) {}
bool whisper_cuda_upload_begin(size_t) { return false; }
uint64_t whisper_cuda_enc_a8_layers(void) { return 0; }
void * whisper_cuda_upload_buf(size_t * cap) { if (cap) *cap = 0; return nullptr; }
bool whisper_cuda_upload_commit(void *, size_t) { return false; }
void whisper_cuda_upload_end(void) {}
bool whisper_cuda_d2d_batch(const void * const *, void * const *, const size_t *, int) { return false; }
void whisper_cuda_mel_reserve(size_t) {}
void whisper_cuda_preload_async(void) {}
void whisper_cuda_preload_wait(void) {}
bool ggml_cuda_dequantize_to_fp16(const void *, void *, enum ggml_type, int64_t) { return false; }

bool whisper_cuda_conv1d_supported(void) { return false; }
bool whisper_cuda_conv1d_fused(const float *, const void *, const float *, const void *, const float *, float *, int, int, void *) { return false; }
float * whisper_cuda_conv1d_mel_staging(size_t) { return nullptr; }
void whisper_cuda_conv1d_free_scratch(void) {}
bool whisper_cuda_conv1d_fused_dev(const float *, int, const int *, const void *, const float *, const void *, const float *, float *, int, int, void *) { return false; }

bool whisper_cuda_enc_supported(void) { return false; }
bool whisper_cuda_encoder_fused_run(int, const void **, const void **, const void **, const void **,
                                    const float **, const float **, const float **, const float **,
                                    const void **, const void **, const void **, const void **,
                                    const float *, const float *, float *, const float *, const float *,
                                    float, void *, int) { return false; }
bool whisper_cuda_enc_get_io_buffers(int, float **, float **, void *) { return false; }
void whisper_cuda_encoder_free_scratch(void) {}

void whisper_cuda_cross_transpose_store(const float *, const float *, void *, void *, int, int, int, int, void *) {}
bool whisper_cuda_cross_proj_fused(const float *, const void **, const void **, const float **,
                                   void *, void *, int, int, int, void *, int) { return false; }
void whisper_cuda_stream_sync(void *) {}

bool whisper_cuda_mel_compute(const float *, int, const float *, const float *, int, int, int, int, float *, int, void *) { return false; }
void whisper_cuda_mel_free_scratch(void) {}
const float * whisper_cuda_mel_device(void) { return nullptr; }
bool whisper_cuda_mel_download(float *, size_t) { return false; }
bool whisper_cuda_mel_stage_gather(const float *, const int *, int, int, void *) { return false; }
bool whisper_cuda_mel_staged(int) { return false; }

bool whisper_cuda_vad_probs(const float *, int, const whisper_cuda_vad_weights *, float *, int, void *) { return false; }
void whisper_cuda_vad_free(void) {}
const float * whisper_cuda_vad_device_samples(const float *, int) { return nullptr; }
void whisper_cuda_vad_release_samples(void) {}
bool whisper_cuda_vad_probs_pcm16(const short *, int, const whisper_cuda_vad_weights *, float *, int) { return false; }
void whisper_cuda_vad_rekey(const float *, int) {}
const float * whisper_cuda_vad_device_samples_n(int) { return nullptr; }
bool whisper_cuda_mel_precompute(const float *, const int *, int, int, const float *, const float *, int, int, int, int, int) { return false; }

} // extern "C"
