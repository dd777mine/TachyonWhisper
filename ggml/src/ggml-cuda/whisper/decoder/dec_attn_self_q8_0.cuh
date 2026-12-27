#pragma once
// [Wispher-Custom] whisper/decoder/dec_attn_self_q8_0.cuh — self-attention по KV в Q8_0 (__dp4a в регистрах)
// Включается ТОЛЬКО из whisper-dec-attn.cu (единая единица трансляции: код ядер не менялся).

// ============================================================================
// 2. Self-Attention: Native INT8/Q8_0 Flash Attention via __dp4a in registers
// ============================================================================
__global__ void wdec_flash_self_kernel_q8_0(
    const char * __restrict__ Q,         // [D=64, 1, H, B] float
    const char * __restrict__ K,         // [D=64, S, H, B] block_q8_0
    const char * __restrict__ V,         // [D=64, S, H, B] block_q8_0
    const char * __restrict__ mask,      // [S, 1, 1, B] half causal mask (can be nullptr)
    char       * __restrict__ Out,       // [D=64, H, B] float
    const uint8_t * __restrict__ slot_finished,
    int S,
    float scale,
    int64_t stride_q_h, int64_t stride_q_b,
    int64_t stride_k_s, int64_t stride_k_h, int64_t stride_k_b,
    int64_t stride_v_s, int64_t stride_v_h, int64_t stride_v_b,
    int64_t stride_m_b,
    int64_t stride_out_h, int64_t stride_out_b,
    const int * __restrict__ cslot = nullptr)   // [Wispher-Custom] слот кэша строки b (nullptr — b)
{
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;

    if (slot_finished && slot_finished[b]) {
        return;
    }

    const int group_id = tid / 8; // 0..15 (16 groups of 8 threads)
    const int lane_id  = tid % 8; // 0..7
    const int blk_idx  = lane_id >> 2; // 0 for lanes 0..3, 1 for lanes 4..7
    const int sub_lane = lane_id & 3;  // 0..3

    __shared__ float   s_Q[WDEC_D];
    __shared__ int32_t s_Q_i8[16];
    __shared__ float   s_q_scale;
    __shared__ float   s_warp_max[2];

    if (tid < WDEC_D) {
        const float * q_ptr = reinterpret_cast<const float *>(Q + b * stride_q_b + h * stride_q_h);
        s_Q[tid] = q_ptr[tid];
    }
    __syncthreads();

    // Find amax across all 64 elements of Q
    float amax = 0.0f;
    if (tid < WDEC_D) {
        amax = fabsf(s_Q[tid]);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset));
    }
    if (lane_id == 0 && (tid == 0 || tid == 32)) {
        s_warp_max[tid / 32] = amax;
    }
    __syncthreads();

    if (tid == 0) {
        const float global_max = fmaxf(s_warp_max[0], s_warp_max[1]);
        s_q_scale = (global_max > 1e-8f) ? (global_max / 127.0f) : 1.0f;
    }
    __syncthreads();

    const float q_scale = s_q_scale;
    const float inv_scale = (q_scale > 1e-8f) ? (1.0f / q_scale) : 0.0f;

    // Pack Q into 16 int32_t words (4 int8_t per word)
    if (tid < 16) {
        const int idx = tid * 4;
        const int8_t b0 = (int8_t) max(-128, min(127, __float2int_rn(s_Q[idx + 0] * inv_scale)));
        const int8_t b1 = (int8_t) max(-128, min(127, __float2int_rn(s_Q[idx + 1] * inv_scale)));
        const int8_t b2 = (int8_t) max(-128, min(127, __float2int_rn(s_Q[idx + 2] * inv_scale)));
        const int8_t b3 = (int8_t) max(-128, min(127, __float2int_rn(s_Q[idx + 3] * inv_scale)));

        s_Q_i8[tid] = (int)((uint32_t)(uint8_t)b0 |
                           ((uint32_t)(uint8_t)b1 << 8) |
                           ((uint32_t)(uint8_t)b2 << 16) |
                           ((uint32_t)(uint8_t)b3 << 24));
    }
    __syncthreads();

    const int q_pack0 = s_Q_i8[lane_id * 2 + 0];
    const int q_pack1 = s_Q_i8[lane_id * 2 + 1];

    const int cb = cslot ? cslot[b] : b;
    const char * k_head_byte_base = K + cb * stride_k_b + h * stride_k_h;
    const char * v_head_byte_base = V + cb * stride_v_b + h * stride_v_h;
    const half * mask_b = mask ? reinterpret_cast<const half *>(mask + b * stride_m_b) : nullptr;

    float m_prev = -1e30f;
    float l_prev = 0.0f;
    float o_acc[8] = {0.0f};

    constexpr int TOKENS_PER_STEP = 16;

    for (int s_base = 0; s_base < S; s_base += TOKENS_PER_STEP) {
        // Causal mask fast-break: if the first token of this chunk is masked out,
        // all subsequent tokens in this chunk and beyond are also masked out!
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

        int dot_i32 = 0;
        float d_k = 0.0f;
        if (active) {
            const block_q8_0 * k_row = reinterpret_cast<const block_q8_0 *>(k_head_byte_base + tok_idx * stride_k_s);
            d_k = __half2float(k_row[blk_idx].d);
            const uint16_t * k_u16 = reinterpret_cast<const uint16_t *>(k_row[blk_idx].qs + sub_lane * 8);
            const int k_pack0 = (int)((uint32_t)k_u16[0] | ((uint32_t)k_u16[1] << 16));
            const int k_pack1 = (int)((uint32_t)k_u16[2] | ((uint32_t)k_u16[3] << 16));

            dot_i32 = __dp4a(q_pack0, k_pack0, 0);
            dot_i32 = __dp4a(q_pack1, k_pack1, dot_i32);
        }

        float dot = (float)dot_i32 * (q_scale * d_k);

        // Reduce dot across 8 threads of the group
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
            const block_q8_0 * v_row = reinterpret_cast<const block_q8_0 *>(v_head_byte_base + tok_idx * stride_v_s);
            const float d_v = __half2float(v_row[blk_idx].d);
            const uint16_t * v_u16 = reinterpret_cast<const uint16_t *>(v_row[blk_idx].qs + sub_lane * 8);

            const uint16_t v01 = v_u16[0];
            const uint16_t v23 = v_u16[1];
            const uint16_t v45 = v_u16[2];
            const uint16_t v67 = v_u16[3];

            const float v_scale = p_curr * d_v;
            o_acc[0] += v_scale * (float)(int8_t)(v01 & 0xFF);
            o_acc[1] += v_scale * (float)(int8_t)(v01 >> 8);
            o_acc[2] += v_scale * (float)(int8_t)(v23 & 0xFF);
            o_acc[3] += v_scale * (float)(int8_t)(v23 >> 8);
            o_acc[4] += v_scale * (float)(int8_t)(v45 & 0xFF);
            o_acc[5] += v_scale * (float)(int8_t)(v45 >> 8);
            o_acc[6] += v_scale * (float)(int8_t)(v67 & 0xFF);
            o_acc[7] += v_scale * (float)(int8_t)(v67 >> 8);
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
