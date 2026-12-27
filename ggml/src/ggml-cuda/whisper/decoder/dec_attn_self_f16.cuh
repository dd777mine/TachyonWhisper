#pragma once
// [Wispher-Custom] whisper/decoder/dec_attn_self_f16.cuh — self-attention по KV в FP16 (fallback)
// Включается ТОЛЬКО из whisper-dec-attn.cu (единая единица трансляции: код ядер не менялся).

// Stage 1 & 2 in single pass: Native FP16 Self-Attention for Whisper Decoder (Fallback)
__global__ void wdec_flash_self_kernel_f16(
    const char * __restrict__ Q,         // [D=64, 1, H, B] float
    const char * __restrict__ K,         // [D=64, S, H, B] half
    const char * __restrict__ V,         // [D=64, S, H, B] half
    const char * __restrict__ mask,      // [S, 1, 1, B] half causal mask (can be nullptr)
    char       * __restrict__ Out,       // [D=64, H, B] float
    const uint8_t * __restrict__ slot_finished,
    int S,
    float scale,
    int64_t stride_q_h, int64_t stride_q_b,
    int64_t stride_k_s, int64_t stride_k_h, int64_t stride_k_b,
    int64_t stride_v_s, int64_t stride_v_h, int64_t stride_v_b,
    int64_t stride_m_b,
    int64_t stride_out_h, int64_t stride_out_b)
{
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;

    if (slot_finished && slot_finished[b]) {
        return;
    }

    const int group_id = tid / 8; // 0..15
    const int lane_id  = tid % 8; // 0..7

    __shared__ float s_Q[WDEC_D];
    if (tid < WDEC_D) {
        const float * q_ptr = reinterpret_cast<const float *>(Q + b * stride_q_b + h * stride_q_h);
        s_Q[tid] = q_ptr[tid];
    }
    __syncthreads();

    float q_reg[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = s_Q[lane_id * 8 + i];
    }

    const char * k_head_byte_base = K + b * stride_k_b + h * stride_k_h;
    const char * v_head_byte_base = V + b * stride_v_b + h * stride_v_h;
    const half * mask_b = mask ? reinterpret_cast<const half *>(mask + b * stride_m_b) : nullptr;

    float m_prev = -1e30f;
    float l_prev = 0.0f;
    float o_acc[8] = {0.0f};

    constexpr int TOKENS_PER_STEP = 16;

    for (int s_base = 0; s_base < S; s_base += TOKENS_PER_STEP) {
        if (mask_b && __half2float(mask_b[s_base]) < -1e4f) {
            break;
        }

        const int tok_idx = s_base + group_id;
        bool active = (tok_idx < S);
        float m_val = 0.0f;
        if (active && mask_b) {
            m_val = __half2float(mask_b[tok_idx]);
            if (m_val < -1e4f) {
                active = false;
            }
        }

        half k_reg[8] = {__float2half(0.0f)};
        if (active) {
            const float4 * k_vec = reinterpret_cast<const float4 *>(k_head_byte_base + tok_idx * stride_k_s);
            *reinterpret_cast<float4 *>(k_reg) = k_vec[lane_id];
        }

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot += q_reg[i] * __half2float(k_reg[i]);
        }

        dot += __shfl_xor_sync(0xffffffff, dot, 4);
        dot += __shfl_xor_sync(0xffffffff, dot, 2);
        dot += __shfl_xor_sync(0xffffffff, dot, 1);

        float score = active ? (dot * scale + m_val) : -1e30f;

        float m_curr = max(m_prev, score);
        float p_prev = expf(m_prev - m_curr);
        float p_curr = active ? expf(score - m_curr) : 0.0f;

        l_prev = l_prev * p_prev + p_curr;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            o_acc[i] *= p_prev;
        }

        if (active && p_curr > 0.0f) {
            const float4 * v_vec = reinterpret_cast<const float4 *>(v_head_byte_base + tok_idx * stride_v_s);
            half v_reg[8];
            *reinterpret_cast<float4 *>(v_reg) = v_vec[lane_id];

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                o_acc[i] += p_curr * __half2float(v_reg[i]);
            }
        }

        m_prev = m_curr;
    }

    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_O[16][WDEC_D];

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
        for (int g = 0; g < 16; ++g) {
            block_m = max(block_m, s_m[g]);
        }

        float block_l = 0.0f;
        float block_o = 0.0f;
        for (int g = 0; g < 16; ++g) {
            if (s_l[g] > 0.0f) {
                float alpha = expf(s_m[g] - block_m);
                block_l += s_l[g] * alpha;
                block_o += s_O[g][d] * alpha;
            }
        }

        float final_val = (block_l > 0.0f) ? (block_o / block_l) : 0.0f;
        float * out_ptr = reinterpret_cast<float *>(Out + b * stride_out_b + h * stride_out_h);
        out_ptr[d] = final_val;
    }
}
