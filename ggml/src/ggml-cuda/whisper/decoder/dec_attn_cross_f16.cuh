#pragma once
// [Wispher-Custom] whisper/decoder/dec_attn_cross_f16.cuh — cross-attention Split-K, K/V = FP16
// Включается ТОЛЬКО из whisper-dec-attn.cu (единая единица трансляции: код ядер не менялся).

// ============================================================================
// 1. Cross-Attention: Split-K FlashDecoding for Q=float, K=half, V=half
// ============================================================================
__global__ void wdec_flash_split_kernel_f32(
    const float * __restrict__ Q,         // [D=64, 1, H, B]
    const half  * __restrict__ K,         // [D=64, S, H, B]
    const half  * __restrict__ V,         // [D=64, S, H, B]
    float       * __restrict__ partial_O, // [D=64, SPLIT_K, H, B]
    float       * __restrict__ partial_m, // [SPLIT_K, H, B]
    float       * __restrict__ partial_l, // [SPLIT_K, H, B]
    const uint8_t * __restrict__ slot_finished,
    const int32_t * __restrict__ slot_chunk_id,
    int S,
    float scale,
    int64_t stride_q_h, int64_t stride_q_b,
    int64_t stride_k_s, int64_t stride_k_h, int64_t stride_k_b,
    int64_t stride_v_s, int64_t stride_v_h, int64_t stride_v_b)
{
    const int split_id = blockIdx.x;
    const int h        = blockIdx.y;
    const int b        = blockIdx.z;

    if (slot_finished && slot_finished[b]) {
        return;
    }

    const int tid = threadIdx.x;
    const int group_id = tid / 8; // 0..15
    const int lane_id  = tid % 8; // 0..7

    __shared__ float s_Q[WDEC_D];
    if (tid < WDEC_D) {
        const float * q_ptr = Q + b * stride_q_b + h * stride_q_h;
        s_Q[tid] = q_ptr[tid];
    }
    __syncthreads();

    float q_reg[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = s_Q[lane_id * 8 + i];
    }

    const int tokens_per_split = (S + WDEC_SPLIT_K - 1) / WDEC_SPLIT_K;
    const int s_start = split_id * tokens_per_split;
    const int s_end   = min(s_start + tokens_per_split, S);

    float m_prev = -1e30f;
    float l_prev = 0.0f;
    float o_acc[8] = {0.0f};

    const int chunk_idx = slot_chunk_id ? slot_chunk_id[b] : b;
    const half * k_head_base = K + chunk_idx * stride_k_b + h * stride_k_h;
    const half * v_head_base = V + chunk_idx * stride_v_b + h * stride_v_h;

    constexpr int TOKENS_PER_STEP = WDEC_THREADS / 8; // 16

    for (int s_base = s_start; s_base < s_end; s_base += TOKENS_PER_STEP) {
        const int tok_idx = s_base + group_id;
        const bool active = (tok_idx < s_end);

        // Step 1: Vectorized prefetch of both K and V simultaneously to hide GDDR6 latency
        half k_reg[8] = {__float2half(0.0f)};
        half v_reg[8];
        if (active) {
            const float4 * k_vec = reinterpret_cast<const float4 *>(k_head_base + tok_idx * stride_k_s);
            const float4 * v_vec = reinterpret_cast<const float4 *>(v_head_base + tok_idx * stride_v_s);
            *reinterpret_cast<float4 *>(k_reg) = k_vec[lane_id];
            *reinterpret_cast<float4 *>(v_reg) = v_vec[lane_id];
        }

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot += q_reg[i] * __half2float(k_reg[i]);
        }

        dot += __shfl_xor_sync(0xffffffff, dot, 4);
        dot += __shfl_xor_sync(0xffffffff, dot, 2);
        dot += __shfl_xor_sync(0xffffffff, dot, 1);

        float score = active ? (dot * scale) : -1e30f;

        float m_curr = max(m_prev, score);
        float p_prev = expf(m_prev - m_curr);
        float p_curr = active ? expf(score - m_curr) : 0.0f;

        l_prev = l_prev * p_prev + p_curr;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            o_acc[i] *= p_prev;
        }

        if (active && p_curr > 0.0f) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                o_acc[i] += p_curr * __half2float(v_reg[i]);
            }
        }

        m_prev = m_curr;
    }

    __shared__ float s_m[TOKENS_PER_STEP];
    __shared__ float s_l[TOKENS_PER_STEP];
    __shared__ float s_O[TOKENS_PER_STEP][WDEC_D];

    if (lane_id == 0) {
        s_m[group_id] = m_prev;
        s_l[group_id] = l_prev;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_O[group_id][lane_id * 8 + i] = o_acc[i];
    }
    __syncthreads();

    if (tid < WDEC_D) {
        const int d = tid;
        float block_m = -1e30f;
        for (int g = 0; g < TOKENS_PER_STEP; ++g) {
            block_m = max(block_m, s_m[g]);
        }

        float block_l = 0.0f;
        float block_o = 0.0f;
        for (int g = 0; g < TOKENS_PER_STEP; ++g) {
            if (s_l[g] > 0.0f) {
                float alpha = expf(s_m[g] - block_m);
                block_l += s_l[g] * alpha;
                block_o += s_O[g][d] * alpha;
            }
        }

        const int out_idx = ((b * gridDim.y + h) * WDEC_SPLIT_K + split_id);
        partial_O[out_idx * WDEC_D + d] = block_o;
        if (d == 0) {
            partial_m[out_idx] = block_m;
            partial_l[out_idx] = block_l;
        }
    }
}
