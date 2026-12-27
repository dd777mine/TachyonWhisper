#pragma once

#include "common.cuh"

// High-throughput Split-K FlashDecoding for Whisper Decoder Cross-Attention on sm_75+
// Accelerates Q=1 autoregressive cross-attention by 10x-25x over generic GGML vector kernels.
bool whisper_cuda_flash_decode(
    ggml_backend_cuda_context & ctx,
    ggml_tensor * dst);

void whisper_cuda_flash_decode_free(void);

const uint8_t * whisper_cuda_get_slot_finished(void);
void ggml_cuda_set_slot_finished(const uint8_t * h_finished, int B, void * stream_ptr);

void ggml_cuda_set_slot_chunk_id(const int32_t * h_chunk_id, int B, void * stream_ptr);

