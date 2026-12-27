#pragma once
// [Wispher-Custom] whisper/decoder/dec_state.cuh — константы Split-K, scratch-буферы и device-состояние слотов (finished/chunk_id)
// Включается ТОЛЬКО из whisper-dec-attn.cu (единая единица трансляции: код ядер не менялся).

constexpr int WDEC_D = 64;
constexpr int WDEC_SPLIT_K = 8;
constexpr int WDEC_THREADS = 128; // 16 groups of 8 threads = 16 tokens per step

static float * s_d_partial_O = nullptr;
static float * s_d_partial_m = nullptr;
static float * s_d_partial_l = nullptr;
static size_t  s_scratch_allocated_B = 0;

static uint8_t * s_d_slot_finished = nullptr;
static size_t    s_slot_finished_allocated_B = 0;

static int32_t * s_d_slot_chunk_id = nullptr;
static size_t    s_slot_chunk_id_allocated_B = 0;


const uint8_t * whisper_cuda_get_slot_finished(void) {
    return s_d_slot_finished;
}

void ggml_cuda_set_slot_finished(const uint8_t * h_finished, int B, void * stream_ptr) {
    if (!h_finished || B <= 0) {
        if (s_d_slot_finished) {
            cudaStream_t s = stream_ptr ? (cudaStream_t)stream_ptr : cudaStreamPerThread;
            CUDA_CHECK(cudaMemsetAsync(s_d_slot_finished, 0, s_slot_finished_allocated_B, s));
        }
        return;
    }
    cudaStream_t s = stream_ptr ? (cudaStream_t)stream_ptr : cudaStreamPerThread;
    if (s_slot_finished_allocated_B < (size_t)B) {
        if (s_d_slot_finished) cudaFree(s_d_slot_finished);
        size_t alloc_sz = ((size_t)B + 255) & ~255;
        CUDA_CHECK(cudaMalloc(&s_d_slot_finished, alloc_sz));
        s_slot_finished_allocated_B = alloc_sz;
    }
    CUDA_CHECK(cudaMemcpyAsync(s_d_slot_finished, h_finished, B, cudaMemcpyHostToDevice, s));
}

void ggml_cuda_set_slot_chunk_id(const int32_t * h_chunk_id, int B, void * stream_ptr) {
    if (!h_chunk_id || B <= 0) {
        if (s_d_slot_chunk_id) {
            cudaStream_t s = stream_ptr ? (cudaStream_t)stream_ptr : cudaStreamPerThread;
            CUDA_CHECK(cudaMemsetAsync(s_d_slot_chunk_id, 0, s_slot_chunk_id_allocated_B * sizeof(int32_t), s));
        }
        return;
    }
    cudaStream_t s = stream_ptr ? (cudaStream_t)stream_ptr : cudaStreamPerThread;
    if (s_slot_chunk_id_allocated_B < (size_t)B) {
        if (s_d_slot_chunk_id) cudaFree(s_d_slot_chunk_id);
        size_t alloc_sz = ((size_t)B + 255) & ~255;
        CUDA_CHECK(cudaMalloc(&s_d_slot_chunk_id, alloc_sz * sizeof(int32_t)));
        s_slot_chunk_id_allocated_B = alloc_sz;
    }
    CUDA_CHECK(cudaMemcpyAsync(s_d_slot_chunk_id, h_chunk_id, B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
}

void whisper_cuda_flash_decode_free(void) {
    if (s_d_partial_O) { cudaFree(s_d_partial_O); s_d_partial_O = nullptr; }
    if (s_d_partial_m) { cudaFree(s_d_partial_m); s_d_partial_m = nullptr; }
    if (s_d_partial_l) { cudaFree(s_d_partial_l); s_d_partial_l = nullptr; }
    if (s_d_slot_finished) { cudaFree(s_d_slot_finished); s_d_slot_finished = nullptr; }
    if (s_d_slot_chunk_id) { cudaFree(s_d_slot_chunk_id); s_d_slot_chunk_id = nullptr; }
    s_scratch_allocated_B = 0;
    s_slot_finished_allocated_B = 0;
    s_slot_chunk_id_allocated_B = 0;
}
