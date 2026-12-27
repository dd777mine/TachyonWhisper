// ggml/src/ggml-cuda/whisper-dec-attn.cu
// Fast Split-K FlashDecoding and Native INT8/Q8_0 Self-Attention for Whisper Decoder on NVIDIA Turing (sm_75+)
// Eliminates GGML VRAM f16_extra dequantization bottleneck and accelerates attention to ~2-3 ms per batch step.

#include "whisper-dec-attn.cuh"
#include "whisper/config/dims.h"
#include "whisper/common/math.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <float.h>
#include <algorithm>

// [Wispher-Custom] Ядра декодера разнесены по whisper/decoder/*.cuh (порядок включения = порядок зависимостей).
#include "whisper/decoder/dec_state.cuh"
#include "whisper/decoder/dec_attn_cross_f16.cuh"
#include "whisper/decoder/dec_attn_cross_q4_0.cuh"
#include "whisper/decoder/dec_attn_cross_q8_0.cuh"
#include "whisper/decoder/dec_attn_reduce.cuh"
#include "whisper/decoder/dec_attn_self_q8_0.cuh"
#include "whisper/decoder/dec_attn_self_f16.cuh"
#include "ggml-cuda.h"
#include "whisper/decoder/dec_w4a8.cuh"
#include "whisper/decoder/dec_attn_cross_sparse.cuh"
#include "whisper/decoder/dec_step.cuh"

// ============================================================================
// 3. Dispatcher: whisper_cuda_flash_decode
// ============================================================================
bool whisper_cuda_flash_decode(
    ggml_backend_cuda_context & ctx,
    ggml_tensor * dst)
{
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int H = (int) Q->ne[2];
    const int B = (int) Q->ne[3];

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    cudaStream_t stream = ctx.stream();

    if (mask == nullptr) {
        // Cross-Attention (unmasked, K and V in Q4_0, Q8_0 or F16)
        const bool is_q4  = (K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0);
        const bool is_q8  = (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0);
        const bool is_f16 = (K->type == GGML_TYPE_F16  && V->type == GGML_TYPE_F16);
        if (!is_q4 && !is_q8 && !is_f16) return false;

        const int S = std::min((int) K->ne[1], 1500);

        // Scratch buffer for Split-K
        const size_t req_B = (size_t) std::max(B, 64);
        if (s_scratch_allocated_B < req_B) {
            if (s_d_partial_O) cudaFree(s_d_partial_O);
            if (s_d_partial_m) cudaFree(s_d_partial_m);
            if (s_d_partial_l) cudaFree(s_d_partial_l);

            size_t sz_O     = req_B * WHISPER_DIM_N_HEAD * WDEC_SPLIT_K * WDEC_D * sizeof(float);
            size_t sz_stats = req_B * WHISPER_DIM_N_HEAD * WDEC_SPLIT_K * sizeof(float);

            CUDA_CHECK(cudaMalloc(&s_d_partial_O, sz_O));
            CUDA_CHECK(cudaMalloc(&s_d_partial_m, sz_stats));
            CUDA_CHECK(cudaMalloc(&s_d_partial_l, sz_stats));
            s_scratch_allocated_B = req_B;
        }

        const int64_t stride_q_h = Q->nb[2] / sizeof(float);
        const int64_t stride_q_b = Q->nb[3] / sizeof(float);

        const int64_t stride_out_h = dst->nb[1] / sizeof(float);
        const int64_t stride_out_b = dst->nb[3] / sizeof(float);

        dim3 grid_split(WDEC_SPLIT_K, H, B);
        dim3 block_split(WDEC_THREADS);
        dim3 grid_reduce(H, B);
        dim3 block_reduce(WDEC_D);

        if (is_q4) {
            const int64_t stride_k_s = K->nb[1];
            const int64_t stride_k_h = K->nb[2];
            const int64_t stride_k_b = K->nb[3];

            const int64_t stride_v_s = V->nb[1];
            const int64_t stride_v_h = V->nb[2];
            const int64_t stride_v_b = V->nb[3];

            wdec_flash_cross_split_kernel_q4_0<<<grid_split, block_split, 0, stream>>>(
                (const float *) Q->data,
                (const char  *) K->data,
                (const char  *) V->data,
                s_d_partial_O, s_d_partial_m, s_d_partial_l,
                s_d_slot_finished,
                s_d_slot_chunk_id,
                S, scale,
                stride_q_h, stride_q_b,
                stride_k_s, stride_k_h, stride_k_b,
                stride_v_s, stride_v_h, stride_v_b);
        } else if (is_q8) {
            const int64_t stride_k_s = K->nb[1];
            const int64_t stride_k_h = K->nb[2];
            const int64_t stride_k_b = K->nb[3];

            const int64_t stride_v_s = V->nb[1];
            const int64_t stride_v_h = V->nb[2];
            const int64_t stride_v_b = V->nb[3];

            wdec_flash_cross_split_kernel_q8_0<<<grid_split, block_split, 0, stream>>>(
                (const float *) Q->data,
                (const char  *) K->data,
                (const char  *) V->data,
                s_d_partial_O, s_d_partial_m, s_d_partial_l,
                s_d_slot_finished,
                s_d_slot_chunk_id,
                S, scale,
                stride_q_h, stride_q_b,
                stride_k_s, stride_k_h, stride_k_b,
                stride_v_s, stride_v_h, stride_v_b);
        } else {
            const int64_t stride_k_s = K->nb[1] / sizeof(half);
            const int64_t stride_k_h = K->nb[2] / sizeof(half);
            const int64_t stride_k_b = K->nb[3] / sizeof(half);

            const int64_t stride_v_s = V->nb[1] / sizeof(half);
            const int64_t stride_v_h = V->nb[2] / sizeof(half);
            const int64_t stride_v_b = V->nb[3] / sizeof(half);

            wdec_flash_split_kernel_f32<<<grid_split, block_split, 0, stream>>>(
                (const float *) Q->data,
                (const half  *) K->data,
                (const half  *) V->data,
                s_d_partial_O, s_d_partial_m, s_d_partial_l,
                s_d_slot_finished,
                s_d_slot_chunk_id,
                S, scale,
                stride_q_h, stride_q_b,
                stride_k_s, stride_k_h, stride_k_b,
                stride_v_s, stride_v_h, stride_v_b);
        }

        wdec_flash_reduce_kernel_f32<<<grid_reduce, block_reduce, 0, stream>>>(
            s_d_partial_O, s_d_partial_m, s_d_partial_l,
            (float *) dst->data,
            s_d_slot_finished,
            stride_out_h, stride_out_b);

        return true;
    } else {
        // Self-Attention (masked, K and V in Q8_0 or F16)
        const int S = (int) K->ne[1]; // n_text_ctx = 448

        const int64_t stride_q_h = Q->nb[2];
        const int64_t stride_q_b = Q->nb[3];

        const int64_t stride_k_s = K->nb[1];
        const int64_t stride_k_h = K->nb[2];
        const int64_t stride_k_b = K->nb[3];

        const int64_t stride_v_s = V->nb[1];
        const int64_t stride_v_h = V->nb[2];
        const int64_t stride_v_b = V->nb[3];

        const int64_t stride_m_b = mask->nb[3];

        const int64_t stride_out_h = dst->nb[1];
        const int64_t stride_out_b = dst->nb[3];

        dim3 grid_self(H, B);
        dim3 block_self(128); // 16 groups of 8 threads

        if (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0) {
            wdec_flash_self_kernel_q8_0<<<grid_self, block_self, 0, stream>>>(
                (const char *) Q->data,
                (const char *) K->data,
                (const char *) V->data,
                (const char *) mask->data,
                (char *) dst->data,
                s_d_slot_finished,
                S, scale,
                stride_q_h, stride_q_b,
                stride_k_s, stride_k_h, stride_k_b,
                stride_v_s, stride_v_h, stride_v_b,
                stride_m_b,
                stride_out_h, stride_out_b);
            return true;
        } else if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            wdec_flash_self_kernel_f16<<<grid_self, block_self, 0, stream>>>(
                (const char *) Q->data,
                (const char *) K->data,
                (const char *) V->data,
                (const char *) mask->data,
                (char *) dst->data,
                s_d_slot_finished,
                S, scale,
                stride_q_h, stride_q_b,
                stride_k_s, stride_k_h, stride_k_b,
                stride_v_s, stride_v_h, stride_v_b,
                stride_m_b,
                stride_out_h, stride_out_b);
            return true;
        }
        return false;
    }
}
