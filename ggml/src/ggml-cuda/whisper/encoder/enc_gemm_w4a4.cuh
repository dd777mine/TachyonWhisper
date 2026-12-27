#pragma once
// [Wispher-Custom] whisper/encoder/enc_gemm_w4a4.cuh — INT4 GEMM (m8n8k32) с отделением DC-гармоники
// Включается ТОЛЬКО из whisper-encoder.cu (единая единица трансляции: тот же код ядер, что и до разбиения).

union wenc_w4_smem {
    struct {
        uint32_t As[2][WENC_BM][W4_STRIDE];
        uint32_t Ws[2][WENC_BN][W4_STRIDE];
        __half   As_scale[2][WENC_BM];
        __half   Ws_scale[2][WENC_BN];
        __half   As_y0[2][WENC_BM];
        __half   Ws_w0[2][WENC_BN];
    } g;
    half s_gelu[128][128];
};

// Native Turing INT4 Tensor Core GEMM: BM=128, BN=128, BK=64 (512 threads = 16 warps)
// Features Exact DC-Channel Separation in H64: x * w = AC_s32 * sa * sw + (y0 * w0)
template<int MODE>
__global__ void __launch_bounds__(WENC_NTHREADS, 1) wenc_gemm_w4a4_m8n8k32_kernel(
    const uint32_t * __restrict__ A,          // [M, K/8] packed s4 words
    const __half *   __restrict__ A_scale,    // [M, K/64]
    const __half *   __restrict__ A_y0,       // [M, K/64]
    const uint32_t * __restrict__ W,          // [N, K/8] packed s4 words (tiled)
    const __half *   __restrict__ W_scale,    // [N, K/64]
    const __half *   __restrict__ W_w0,       // [N, K/64]
    const float *    __restrict__ bias,
    const __half *   __restrict__ resid,
    __half *         __restrict__ Out,        // [M, N]
    uint32_t *       __restrict__ Af,
    int16_t *        __restrict__ Asum,
    __half *         __restrict__ Ascale,
    uint32_t *       __restrict__ Af4_out,
    __half *         __restrict__ Ascale4_out,
    __half *         __restrict__ Ay0_out,
    int M, int N, int K
) {
    const int num_blocks_m = (M + WENC_BM - 1) / WENC_BM;
    const int num_blocks_n = (N + WENC_BN - 1) / WENC_BN;
    const int block_idx = blockIdx.y * gridDim.x + blockIdx.x;
    constexpr int GROUP_M = 8;
    const int gsz0 = GROUP_M * num_blocks_n;
    const int group_id = block_idx / gsz0;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(num_blocks_m - first_pid_m, GROUP_M);
    const int rem = block_idx - group_id * gsz0;
    const int block_m = first_pid_m + (rem % group_size_m);
    const int block_n = rem / group_size_m;

    if (block_m >= num_blocks_m || block_n >= num_blocks_n) return;

    __shared__ wenc_w4_smem smem;
    __shared__ int8_t       s_q[128][128];

    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane = tid & 31;
    const int wid_m = warp_id / WENC_NWN; // 0..3
    const int wid_n = warp_id % WENC_NWN; // 0..3

    int32_t acc_s32[4][4][2];
    float out_fp32[4][4][2];

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out_fp32[i][j][0] = 0.0f;
            out_fp32[i][j][1] = 0.0f;
        }
    }

    const int num_k_tiles = K / WENC_BK; // BK = 64
    const int num_groups_k = K / 64;

    const int base_m = block_m * WENC_BM;
    const int base_n = block_n * WENC_BN;

    // Prefetch Tile 0
    {
        int row_a0 = tid / 4;
        int col_a0 = (tid % 4) * 2;
        if (base_m + row_a0 < M) {
            uint2 a_pair = *reinterpret_cast<const uint2*>(&A[(base_m + row_a0) * (K / 8) + 0 + col_a0]);
            smem.g.As[0][row_a0][col_a0 + 0] = a_pair.x;
            smem.g.As[0][row_a0][col_a0 + 1] = a_pair.y;
        } else {
            smem.g.As[0][row_a0][col_a0 + 0] = 0;
            smem.g.As[0][row_a0][col_a0 + 1] = 0;
        }

        int col_w0 = tid / 4;
        int k_w0 = (tid % 4) * 2;
        if (base_n + col_w0 < N) {
            uint2 w_pair = *reinterpret_cast<const uint2*>(&W[(base_n + col_w0) * (K / 8) + 0 + k_w0]);
            smem.g.Ws[0][col_w0][k_w0 + 0] = w_pair.x;
            smem.g.Ws[0][col_w0][k_w0 + 1] = w_pair.y;
        } else {
            smem.g.Ws[0][col_w0][k_w0 + 0] = 0;
            smem.g.Ws[0][col_w0][k_w0 + 1] = 0;
        }

        if (tid < WENC_BM) {
            smem.g.As_scale[0][tid] = ((base_m + tid) < M) ? A_scale[(base_m + tid) * num_groups_k + 0] : __float2half(0.0f);
            smem.g.As_y0[0][tid]    = (A_y0 && (base_m + tid) < M) ? A_y0[(base_m + tid) * num_groups_k + 0] : __float2half(0.0f);
        }
        if (tid < WENC_BN) {
            smem.g.Ws_scale[0][tid] = ((base_n + tid) < N) ? W_scale[(base_n + tid) * num_groups_k + 0] : __float2half(0.0f);
            smem.g.Ws_w0[0][tid]    = (W_w0 && (base_n + tid) < N) ? W_w0[(base_n + tid) * num_groups_k + 0] : __float2half(0.0f);
        }
    }
    __syncthreads();

    #pragma unroll 1
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int cur_buf = kt & 1;
        int next_buf = 1 - cur_buf;
        int next_kt = kt + 1;

        if (next_kt < num_k_tiles) {
            int row_a0 = tid / 4;
            int col_a0 = (tid % 4) * 2;
            int next_k_word = next_kt * 8;
            if (base_m + row_a0 < M) {
                uint2 a_pair = *reinterpret_cast<const uint2*>(&A[(base_m + row_a0) * (K / 8) + next_k_word + col_a0]);
                smem.g.As[next_buf][row_a0][col_a0 + 0] = a_pair.x;
                smem.g.As[next_buf][row_a0][col_a0 + 1] = a_pair.y;
            } else {
                smem.g.As[next_buf][row_a0][col_a0 + 0] = 0;
                smem.g.As[next_buf][row_a0][col_a0 + 1] = 0;
            }

            int col_w0 = tid / 4;
            int k_w0 = (tid % 4) * 2;
            if (base_n + col_w0 < N) {
                uint2 w_pair = *reinterpret_cast<const uint2*>(&W[(base_n + col_w0) * (K / 8) + next_k_word + k_w0]);
                smem.g.Ws[next_buf][col_w0][k_w0 + 0] = w_pair.x;
                smem.g.Ws[next_buf][col_w0][k_w0 + 1] = w_pair.y;
            } else {
                smem.g.Ws[next_buf][col_w0][k_w0 + 0] = 0;
                smem.g.Ws[next_buf][col_w0][k_w0 + 1] = 0;
            }

            if (tid < WENC_BM) {
                smem.g.As_scale[next_buf][tid] = ((base_m + tid) < M) ? A_scale[(base_m + tid) * num_groups_k + next_kt] : __float2half(0.0f);
                smem.g.As_y0[next_buf][tid]    = (A_y0 && (base_m + tid) < M) ? A_y0[(base_m + tid) * num_groups_k + next_kt] : __float2half(0.0f);
            }
            if (tid < WENC_BN) {
                smem.g.Ws_scale[next_buf][tid] = ((base_n + tid) < N) ? W_scale[(base_n + tid) * num_groups_k + next_kt] : __float2half(0.0f);
                smem.g.Ws_w0[next_buf][tid]    = (W_w0 && (base_n + tid) < N) ? W_w0[(base_n + tid) * num_groups_k + next_kt] : __float2half(0.0f);
            }
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc_s32[i][j][0] = 0;
                acc_s32[i][j][1] = 0;
            }
        }

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            int k_offset = k_step * 4;
            int lane_k = lane % 4;
            int lane_m = lane / 4;

            uint32_t a_reg[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int row_idx = wid_m * 32 + i * 8 + lane_m;
                a_reg[i] = smem.g.As[cur_buf][row_idx][k_offset + lane_k];
            }

            uint32_t w_reg[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int col_idx = wid_n * 32 + j * 8 + lane_m;
                w_reg[j] = smem.g.Ws[cur_buf][col_idx][k_offset + lane_k];
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    asm volatile(
                        "mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 "
                        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
                        : "+r"(acc_s32[i][j][0]), "+r"(acc_s32[i][j][1])
                        : "r"(a_reg[i]), "r"(w_reg[j])
                    );
                }
            }
        }

        float sa_reg[4];
        float y0_reg[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int m_lane = wid_m * 32 + i * 8 + (lane / 4);
            sa_reg[i] = __half2float(smem.g.As_scale[cur_buf][m_lane]);
            y0_reg[i] = __half2float(smem.g.As_y0[cur_buf][m_lane]);
        }

        float sw_reg[4][2];
        float w0_reg[4][2];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int n_lane0 = wid_n * 32 + j * 8 + (lane % 4) * 2 + 0;
            int n_lane1 = wid_n * 32 + j * 8 + (lane % 4) * 2 + 1;
            sw_reg[j][0] = __half2float(smem.g.Ws_scale[cur_buf][n_lane0]);
            sw_reg[j][1] = __half2float(smem.g.Ws_scale[cur_buf][n_lane1]);
            w0_reg[j][0] = __half2float(smem.g.Ws_w0[cur_buf][n_lane0]);
            w0_reg[j][1] = __half2float(smem.g.Ws_w0[cur_buf][n_lane1]);
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float sa = sa_reg[i];
            float y0 = y0_reg[i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                out_fp32[i][j][0] += float(acc_s32[i][j][0]) * (sa * sw_reg[j][0]) + (y0 * w0_reg[j][0]);
                out_fp32[i][j][1] += float(acc_s32[i][j][1]) * (sa * sw_reg[j][1]) + (y0 * w0_reg[j][1]);
            }
        }

        __syncthreads();
    }

    if constexpr (MODE == WENC_MODE_GELU_QUANT_INT8) {
        // Epilogue Step 1: Write GELU outputs to shared memory
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r_in_cta = wid_m * 32 + i * 8 + (lane / 4);
            int m_idx = base_m + r_in_cta;

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int c_in_cta0 = wid_n * 32 + j * 8 + (lane % 4) * 2 + 0;
                int c_in_cta1 = wid_n * 32 + j * 8 + (lane % 4) * 2 + 1;
                int n_idx0 = base_n + c_in_cta0;
                int n_idx1 = base_n + c_in_cta1;

                float val0 = out_fp32[i][j][0] + (bias ? (n_idx0 < N ? bias[n_idx0] : 0.0f) : 0.0f);
                float val1 = out_fp32[i][j][1] + (bias ? (n_idx1 < N ? bias[n_idx1] : 0.0f) : 0.0f);

                val0 = wenc_gelu(val0);
                val1 = wenc_gelu(val1);

                if (m_idx < M && n_idx0 < N) smem.s_gelu[r_in_cta][c_in_cta0] = __float2half(val0);
                if (m_idx < M && n_idx1 < N) smem.s_gelu[r_in_cta][c_in_cta1] = __float2half(val1);
            }
        }
        __syncthreads();

        // Epilogue Step 2: Intra-CTA 128-element group quantization to INT8
        const int grp      = block_n;
        const int r_in_cta = warp_id * 8 + (lane / 4);
        const int row      = base_m + r_in_cta;
        const int sub_blk  = lane & 3;

        float vals[32];
        float local_max = 0.0f;

        if (row < M) {
            #pragma unroll
            for (int e = 0; e < 32; ++e) {
                float v = (float)smem.s_gelu[r_in_cta][sub_blk * 32 + e];
                vals[e] = v;
                local_max = fmaxf(local_max, fabsf(v));
            }
        }

        #pragma unroll
        for (int mask = 2; mask > 0; mask >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, mask));
        }

        const float amax = local_max;
        const float inv_s = (amax > 0.f) ? (127.0f / amax) : 0.0f;
        const float scale = (amax > 0.f) ? (amax / 127.0f) : 1.0f;

        int sum32 = 0;
        if (row < M) {
            #pragma unroll
            for (int e = 0; e < 32; ++e) {
                int q_val = __float2int_rn(vals[e] * inv_s);
                int8_t q = (int8_t)max(-127, min(127, q_val));
                s_q[r_in_cta][sub_blk * 32 + e] = q;
                sum32 += (int)q;
            }

            Asum[(size_t)row * (N / 32) + grp * 4 + sub_blk] = (int16_t)sum32;
            if (sub_blk == 0) {
                Ascale[(size_t)row * (N / 128) + grp] = __float2half(scale);
            }
        }
        __syncthreads();

        // Epilogue Step 3: Write Af in MMA-ready fragment layout
        const int mt = (base_m / 8) + warp_id;
        const int r_tile = lane >> 2;
        const int l4_idx = lane & 3;

        if (base_m + warp_id * 8 + r_tile < M) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                uint32_t w = *reinterpret_cast<const uint32_t*>(&s_q[warp_id * 8 + r_tile][u * 16 + l4_idx * 4]);
                Af[((size_t)mt * (N / 16) + grp * 8 + u) * 32 + lane] = w;
            }
        }
    } else if constexpr (MODE == WENC_MODE_GELU_QUANT_W4) {
        // Epilogue Step 1: Write GELU outputs to shared memory
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r_in_cta = wid_m * 32 + i * 8 + (lane / 4);
            int m_idx = base_m + r_in_cta;

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int c_in_cta0 = wid_n * 32 + j * 8 + (lane % 4) * 2 + 0;
                int c_in_cta1 = wid_n * 32 + j * 8 + (lane % 4) * 2 + 1;
                int n_idx0 = base_n + c_in_cta0;
                int n_idx1 = base_n + c_in_cta1;

                float val0 = out_fp32[i][j][0] + (bias ? (n_idx0 < N ? bias[n_idx0] : 0.0f) : 0.0f);
                float val1 = out_fp32[i][j][1] + (bias ? (n_idx1 < N ? bias[n_idx1] : 0.0f) : 0.0f);

                val0 = wenc_gelu(val0);
                val1 = wenc_gelu(val1);

                if (m_idx < M && n_idx0 < N) smem.s_gelu[r_in_cta][c_in_cta0] = __float2half(val0);
                if (m_idx < M && n_idx1 < N) smem.s_gelu[r_in_cta][c_in_cta1] = __float2half(val1);
            }
        }
        __syncthreads();

        // Epilogue Step 2: Intra-CTA 64-element group quantization to INT4 with Exact DC separation
        const int base_grp = block_n * 2;
        const int num_groups_tot = N / 64;

        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int r_in_cta = warp_id * 8 + step;
            const int row = base_m + r_in_cta;
            if (row < M) {
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const int grp_idx = base_grp + g;
                    const int col0 = g * 64 + lane * 2 + 0;
                    const int col1 = g * 64 + lane * 2 + 1;

                    float v0 = __half2float(smem.s_gelu[r_in_cta][col0]);
                    float v1 = __half2float(smem.s_gelu[r_in_cta][col1]);

                    fwht64_reg(v0, v1, lane);

                    float y0_val = 0.0f;
                    if (lane == 0) {
                        y0_val = v0;
                        v0 = 0.0f;
                    }

                    float amax = fmaxf(fabsf(v0), fabsf(v1));
                    #pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, mask));
                    }

                    float scale = fmaxf((amax * 0.95f) / 7.0f, 1e-3f);
                    float inv_scale = 1.0f / scale;

                    int q0 = max(-8, min(7, int(roundf(v0 * inv_scale))));
                    int q1 = max(-8, min(7, int(roundf(v1 * inv_scale))));

                    uint32_t u0 = uint32_t(q0) & 0xF;
                    uint32_t u1 = uint32_t(q1) & 0xF;
                    uint32_t byte_val = (u1 << 4) | u0;

                    uint32_t b0 = __shfl_sync(0xffffffff, byte_val, (lane & ~3) + 0);
                    uint32_t b1 = __shfl_sync(0xffffffff, byte_val, (lane & ~3) + 1);
                    uint32_t b2 = __shfl_sync(0xffffffff, byte_val, (lane & ~3) + 2);
                    uint32_t b3 = __shfl_sync(0xffffffff, byte_val, (lane & ~3) + 3);

                    uint32_t word_val = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

                    if ((lane & 3) == 0) {
                        int word_idx = grp_idx * 8 + (lane / 4);
                        Af4_out[(size_t)row * (N / 8) + word_idx] = word_val;
                    }

                    if (lane == 0) {
                        Ascale4_out[(size_t)row * num_groups_tot + grp_idx] = __float2half(scale);
                        Ay0_out[(size_t)row * num_groups_tot + grp_idx]    = __float2half(y0_val);
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int m_idx = base_m + wid_m * 32 + i * 8 + (lane / 4);
            if (m_idx < M) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int n_idx0 = base_n + wid_n * 32 + j * 8 + (lane % 4) * 2 + 0;
                    int n_idx1 = base_n + wid_n * 32 + j * 8 + (lane % 4) * 2 + 1;

                    float val0 = out_fp32[i][j][0] + (bias ? (n_idx0 < N ? bias[n_idx0] : 0.0f) : 0.0f);
                    float val1 = out_fp32[i][j][1] + (bias ? (n_idx1 < N ? bias[n_idx1] : 0.0f) : 0.0f);

                    if (MODE == WENC_MODE_GELU || MODE == WENC_MODE_GELU_RESID) {
                        val0 = wenc_gelu(val0);
                        val1 = wenc_gelu(val1);
                    }
                    if (MODE == WENC_MODE_RESID || MODE == WENC_MODE_GELU_RESID) {
                        if (resid) {
                            val0 += __half2float(resid[m_idx * N + n_idx0]);
                            if (n_idx1 < N) {
                                val1 += __half2float(resid[m_idx * N + n_idx1]);
                            }
                        }
                    }

                    if (n_idx0 < N) Out[m_idx * N + n_idx0] = __float2half(val0);
                    if (n_idx1 < N) Out[m_idx * N + n_idx1] = __float2half(val1);
                }
            }
        }
    }
}

template<int MODE>
static inline cudaError_t wenc_gemm_w4a4_launch(
    const uint32_t * A, const __half * A_scale, const __half * A_y0,
    const uint32_t * W, const __half * W_scale, const __half * W_w0,
    const float * bias, const __half * resid, __half * Out,
    int M, int N, int K, cudaStream_t stream,
    uint32_t * Af = nullptr, int16_t * Asum = nullptr, __half * Ascale = nullptr,
    uint32_t * Af4_out = nullptr, __half * Ascale4_out = nullptr, __half * Ay0_out = nullptr)
{
    if (M <= 0 || N <= 0 || K <= 0) return cudaSuccess;
    const int num_blocks_m = (M + WENC_BM - 1) / WENC_BM;
    const int num_blocks_n = (N + WENC_BN - 1) / WENC_BN;
    dim3 grid(num_blocks_n, num_blocks_m);
    wenc_gemm_w4a4_m8n8k32_kernel<MODE><<<grid, WENC_NTHREADS, 0, stream>>>(
        A, A_scale, A_y0, W, W_scale, W_w0, bias, resid, Out, Af, Asum, Ascale, Af4_out, Ascale4_out, Ay0_out, M, N, K);
    return cudaGetLastError();
}
