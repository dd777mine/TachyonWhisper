#pragma once
// [Wispher-Custom] whisper/decoder/dec_attn_cross_q4_0.cuh — cross-attention Split-K, K/V = Q4_0 (FWHT64 + __dp4a)
// Включается ТОЛЬКО из whisper-dec-attn.cu (единая единица трансляции: код ядер не менялся).

// ============================================================================
// 1a2. Cross-Attention: Split-K FlashDecoding for Q=float, K=block_q4_0, V=block_q4_0 via __dp4a
// ============================================================================
__global__ void wdec_flash_cross_split_kernel_q4_0(
    const float   * __restrict__ Q,         // [D=64, 1, H, B]
    const char    * __restrict__ K,         // [D=64, S, H, B] in block_q4_0
    const char    * __restrict__ V,         // [D=64, S, H, B] in block_q4_0
    float         * __restrict__ partial_O, // [D=64, SPLIT_K, H, B]
    float         * __restrict__ partial_m, // [SPLIT_K, H, B]
    float         * __restrict__ partial_l, // [SPLIT_K, H, B]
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

    const int tid      = threadIdx.x;
    const int group_id = tid / 8; // 0..15 (16 groups of 8 threads)
    const int lane_id  = tid % 8; // 0..7
    const int blk_idx  = lane_id >> 2; // 0 for lanes 0..3, 1 for lanes 4..7
    const int sub_lane = lane_id & 3;  // 0..3

    __shared__ float   s_Q[WDEC_D];
    __shared__ int32_t s_Q_i8[16];
    __shared__ float   s_q_scale;
    __shared__ float   s_warp_max[2];

    if (tid < WDEC_D) {
        const float * q_ptr = Q + b * stride_q_b + h * stride_q_h;
        s_Q[tid] = q_ptr[tid];
    }
    __syncthreads();

    if (tid < 32) {
        float q0 = s_Q[tid * 2 + 0];
        float q1 = s_Q[tid * 2 + 1];
        fwht64_reg(q0, q1, tid);
        s_Q[tid * 2 + 0] = q0;
        s_Q[tid * 2 + 1] = q1;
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

    const int tokens_per_split = (S + WDEC_SPLIT_K - 1) / WDEC_SPLIT_K;
    const int s_start = split_id * tokens_per_split;
    const int s_end   = min(s_start + tokens_per_split, S);

    float m_prev = -1e30f;
    float l_prev = 0.0f;
    float o_acc[8] = {0.0f};

    const int chunk_idx = slot_chunk_id ? slot_chunk_id[b] : b;
    const char * k_head_byte_base = K + chunk_idx * stride_k_b + h * stride_k_h;
    const char * v_head_byte_base = V + chunk_idx * stride_v_b + h * stride_v_h;

    constexpr int TOKENS_PER_STEP = WDEC_THREADS / 8; // 16

    for (int s_base = s_start; s_base < s_end; s_base += TOKENS_PER_STEP) {
        const int tok_idx = s_base + group_id;
        const bool active = (tok_idx < s_end);

        int dot_i32 = 0;
        float d_k = 0.0f;
        if (active) {
            const block_q4_0 * k_row = reinterpret_cast<const block_q4_0 *>(k_head_byte_base + tok_idx * stride_k_s);
            d_k = __half2float(k_row[blk_idx].d);
            const uint16_t * k_u16 = reinterpret_cast<const uint16_t *>(k_row[blk_idx].qs + (sub_lane < 2 ? sub_lane * 8 : (sub_lane - 2) * 8));
            uint32_t raw0 = (uint32_t)k_u16[0] | ((uint32_t)k_u16[1] << 16);
            uint32_t raw1 = (uint32_t)k_u16[2] | ((uint32_t)k_u16[3] << 16);
            if (sub_lane >= 2) {
                raw0 >>= 4;
                raw1 >>= 4;
            }
            int8_t k0 = (int8_t)(raw0 & 0x0F) - 8;
            int8_t k1 = (int8_t)((raw0 >> 8) & 0x0F) - 8;
            int8_t k2 = (int8_t)((raw0 >> 16) & 0x0F) - 8;
            int8_t k3 = (int8_t)((raw0 >> 24) & 0x0F) - 8;
            const int k_pack0 = (int)((uint32_t)(uint8_t)k0 | ((uint32_t)(uint8_t)k1 << 8) | ((uint32_t)(uint8_t)k2 << 16) | ((uint32_t)(uint8_t)k3 << 24));

            int8_t k4 = (int8_t)(raw1 & 0x0F) - 8;
            int8_t k5 = (int8_t)((raw1 >> 8) & 0x0F) - 8;
            int8_t k6 = (int8_t)((raw1 >> 16) & 0x0F) - 8;
            int8_t k7 = (int8_t)((raw1 >> 24) & 0x0F) - 8;
            const int k_pack1 = (int)((uint32_t)(uint8_t)k4 | ((uint32_t)(uint8_t)k5 << 8) | ((uint32_t)(uint8_t)k6 << 16) | ((uint32_t)(uint8_t)k7 << 24));

            dot_i32 = __dp4a(q_pack0, k_pack0, 0);
            dot_i32 = __dp4a(q_pack1, k_pack1, dot_i32);
        }

        float dot = (float)dot_i32 * (q_scale * d_k);

        // Reduce dot across 8 threads of the group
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
            const block_q4_0 * v_row = reinterpret_cast<const block_q4_0 *>(v_head_byte_base + tok_idx * stride_v_s);
            const float d_v = __half2float(v_row[blk_idx].d);
            const uint16_t * v_u16 = reinterpret_cast<const uint16_t *>(v_row[blk_idx].qs + (sub_lane < 2 ? sub_lane * 8 : (sub_lane - 2) * 8));
            uint32_t vraw0 = (uint32_t)v_u16[0] | ((uint32_t)v_u16[1] << 16);
            uint32_t vraw1 = (uint32_t)v_u16[2] | ((uint32_t)v_u16[3] << 16);
            if (sub_lane >= 2) {
                vraw0 >>= 4;
                vraw1 >>= 4;
            }
            const float v_scale = p_curr * d_v;
            o_acc[0] += v_scale * (float)((int)(vraw0 & 0x0F) - 8);
            o_acc[1] += v_scale * (float)((int)((vraw0 >> 8) & 0x0F) - 8);
            o_acc[2] += v_scale * (float)((int)((vraw0 >> 16) & 0x0F) - 8);
            o_acc[3] += v_scale * (float)((int)((vraw0 >> 24) & 0x0F) - 8);
            o_acc[4] += v_scale * (float)((int)(vraw1 & 0x0F) - 8);
            o_acc[5] += v_scale * (float)((int)((vraw1 >> 8) & 0x0F) - 8);
            o_acc[6] += v_scale * (float)((int)((vraw1 >> 16) & 0x0F) - 8);
            o_acc[7] += v_scale * (float)((int)((vraw1 >> 24) & 0x0F) - 8);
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
