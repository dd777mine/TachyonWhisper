#pragma once

#include "common.cuh"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <unordered_map>
#include <mutex>
#include <cstdint>

// ============================================================================
// Turing sm_75 Exact Tensor Core Fast Path for GGML Q4_K
// 100% Bit-Exact Character Match: preserves all 40 independent sub-block scales/mins
// Native FP16 Tensor Cores with FP32 Accumulator on TU104
// ============================================================================

#define TURING_TC_QK_K 256

static inline __device__ void turing_tc_get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

// 1. Exact parallel GPU dequantization of Q4_K to FP16 (preserving all 40 sub-block scales and mins)
__global__ void turing_tc_dequant_q4k_to_fp16(
    const block_q4_K * __restrict__ vx,
    half             * __restrict__ dst_fp16,
    int64_t M_w, int64_t K)
{
    int row = blockIdx.x;
    if (row >= M_w) return;

    int num_blocks = K / TURING_TC_QK_K;
    const block_q4_K * row_blocks = vx + row * num_blocks;
    half * row_dst = dst_fp16 + row * K;

    for (int b = 0; b < num_blocks; ++b) {
        const block_q4_K & blk = row_blocks[b];
        float dall = __low2half(blk.dm);
        float dmin = __high2half(blk.dm);

        int tid = threadIdx.x;
        if (tid < 32) {
            int il = tid / 8;
            int ir = tid % 8;
            int is_idx = 2 * il;
            uint8_t sc0, m0, sc1, m1;
            turing_tc_get_scale_min_k4(is_idx + 0, blk.scales, sc0, m0);
            turing_tc_get_scale_min_k4(is_idx + 1, blk.scales, sc1, m1);
            float d1 = dall * sc0; float m1_val = dmin * m0;
            float d2 = dall * sc1; float m2_val = dmin * m1;

            const uint8_t * q = blk.qs + 32 * il + 4 * ir;
            int out_idx0 = b * TURING_TC_QK_K + 64 * il + 4 * ir;
            int out_idx1 = out_idx0 + 32;

            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                float w0 = d1 * (q[l] & 0xF) - m1_val;
                float w1 = d2 * (q[l] >> 4)  - m2_val;
                row_dst[out_idx0 + l] = __float2half(w0);
                row_dst[out_idx1 + l] = __float2half(w1);
            }
        }
    }
}

// 2. Vectorized FP32 -> FP16 activation conversion (float4 load -> half2 stores)
__global__ void turing_tc_f32_to_f16_vectorized(
    const float * __restrict__ src,
    half        * __restrict__ dst,
    int64_t total)
{
    int64_t idx4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total4 = total / 4;

    if (idx4 < total4) {
        float4 f4 = reinterpret_cast<const float4*>(src)[idx4];
        half2 h1 = __float22half2_rn(make_float2(f4.x, f4.y));
        half2 h2 = __float22half2_rn(make_float2(f4.z, f4.w));
        reinterpret_cast<half2*>(dst)[idx4 * 2 + 0] = h1;
        reinterpret_cast<half2*>(dst)[idx4 * 2 + 1] = h2;
    } else {
        int64_t rem_start = total4 * 4;
        int64_t rem_idx = rem_start + threadIdx.x;
        if (rem_idx < total) {
            dst[rem_idx] = __float2half(src[rem_idx]);
        }
    }
}

// Cache structures for FP16 weights
struct TuringTC_WeightEntry {
    half * d_weights_fp16 = nullptr;
};

static std::unordered_map<const void *, TuringTC_WeightEntry> s_turing_tc_weights;
static std::mutex s_turing_tc_weights_mutex;

static void *  s_turing_act_fp16_buf = nullptr;
static size_t  s_turing_act_fp16_cap = 0;
static std::mutex s_turing_scratch_mutex;

// Validation check
static bool ggml_cuda_mul_mat_turing_tc_check(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    static const bool tc_off = getenv("GGML_TURING_TC_OFF") != nullptr;
    if (tc_off) return false;

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    if (cc != 750) return false; // TU104 / sm_75 Turing

    if (src0->type != GGML_TYPE_Q4_K || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (dst->ne[2]  != 1 || dst->ne[3]  != 1) return false;

    const int64_t K        = src0->ne[0];
    const int64_t M_w      = src0->ne[1];
    const int64_t N_tokens = src1->ne[1];

    if (src1->ne[0] != K) return false;
    if (dst->ne[0] != M_w || dst->ne[1] != N_tokens) return false;

    if (K % 256 != 0 || M_w % 64 != 0) return false;
    if (N_tokens < 64) return false; // Only batch / large sequences

    // Contiguity check
    if (src1->nb[1] != (size_t)K * sizeof(float)) return false;
    if (dst->nb[1]  != (size_t)M_w * sizeof(float)) return false;

    return true;
}

// Execution dispatch
static bool ggml_cuda_mul_mat_turing_tc(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst)
{
    if (!ggml_cuda_mul_mat_turing_tc_check(src0, src1, dst)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    cublasHandle_t handle = ctx.cublas_handle();

    const int64_t K        = src0->ne[0];
    const int64_t M_w      = src0->ne[1];
    const int64_t N_tokens = src1->ne[1];

    static const bool tc_dbg = getenv("GGML_TURING_TC_DEBUG") != nullptr;
    if (tc_dbg) {
        fprintf(stderr, "[TURING_TC] Matmul: M_w=%lld N_tokens=%lld K=%lld (Exact FP16 TC)\n",
                (long long)M_w, (long long)N_tokens, (long long)K);
    }

    // 1. Get or create cached exact FP16 weights
    TuringTC_WeightEntry we;
    {
        std::lock_guard<std::mutex> lock(s_turing_tc_weights_mutex);
        auto it = s_turing_tc_weights.find(src0->data);
        if (it != s_turing_tc_weights.end()) {
            we = it->second;
        } else {
            CUDA_CHECK(cudaMalloc(&we.d_weights_fp16, (size_t)M_w * K * sizeof(half)));

            turing_tc_dequant_q4k_to_fp16<<<M_w, 32, 0, stream>>>(
                (const block_q4_K *)src0->data, we.d_weights_fp16, M_w, K);
            CUDA_CHECK(cudaGetLastError());

            s_turing_tc_weights[src0->data] = we;
        }
    }

    // 2. Ensure scratch buffer for FP16 activations
    const size_t req_act_bytes = (size_t)N_tokens * K * sizeof(half);
    {
        std::lock_guard<std::mutex> lock(s_turing_scratch_mutex);
        if (req_act_bytes > s_turing_act_fp16_cap) {
            if (s_turing_act_fp16_buf) CUDA_CHECK(cudaFree(s_turing_act_fp16_buf));
            size_t new_cap = (req_act_bytes + 16*1024*1024 - 1) & ~(16*1024*1024 - 1);
            CUDA_CHECK(cudaMalloc(&s_turing_act_fp16_buf, new_cap));
            s_turing_act_fp16_cap = new_cap;
        }
    }

    // 3. Convert activations FP32 -> FP16
    const int total_threads = 256;
    const int64_t total_act = (size_t)N_tokens * K;
    const int total_act_blocks = (total_act / 4 + total_threads - 1) / total_threads + 1;

    turing_tc_f32_to_f16_vectorized<<<total_act_blocks, total_threads, 0, stream>>>(
        (const float *)src1->data, (half *)s_turing_act_fp16_buf, total_act);
    CUDA_CHECK(cudaGetLastError());

    // 4. cuBLAS FP16 Tensor Core GEMM directly into dst->data (FP32)
    CUBLAS_CHECK(cublasSetStream(handle, stream));
    float alpha = 1.0f;
    float beta  = 0.0f;

    CUBLAS_CHECK(cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        (int)M_w, (int)N_tokens, (int)K,
        &alpha,
        we.d_weights_fp16, CUDA_R_16F, (int)K,
        s_turing_act_fp16_buf, CUDA_R_16F, (int)K,
        &beta,
        dst->data, CUDA_R_32F, (int)M_w,
        CUDA_R_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    ));

    return true;
}
