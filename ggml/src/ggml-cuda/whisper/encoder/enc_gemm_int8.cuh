#pragma once
// [Wispher-Custom] whisper/encoder/enc_gemm_int8.cuh — INT8 GEMM (m8n8k16) по весам Q4_K, режимы эпилога
// Включается ТОЛЬКО из whisper-encoder.cu (единая единица трансляции: тот же код ядер, что и до разбиения).

// ---------------------------------------------------------------------------
//  2. Fused S4-S5 INT8 Tensor Core GEMM: Af[M, K] x W_q4k[N, K]^T -> C_fp16[M, N]
//     Native sm_75 mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32
//     Zero VRAM weight expansion: GGML block_q4_K remains byte-identical in VRAM.
//     On-the-fly register unpacking via & 0x0F0F0F0F directly into MMA instructions.
//     Shared Memory: only 8.2 KB (double-buffered raw nibbles + scales).
//     High occupancy (512 threads = 16 warps / CTA) + L2 Cache Swizzling (G=8).
// ---------------------------------------------------------------------------
enum {
    WENC_MODE_ACT             = 0,
    WENC_MODE_GELU            = 1,
    WENC_MODE_RESID           = 2,
    WENC_MODE_GELU_RESID      = 3,
    WENC_MODE_GELU_QUANT_INT8 = 4,
    WENC_MODE_GELU_QUANT_W4   = 5
};

#define WENC_BM        128
#define WENC_BN        128
#define WENC_BK        64
#define WENC_NWM       4
#define WENC_NWN       4
#define WENC_WM        (WENC_BM/WENC_NWM)     // 32
#define WENC_WN        (WENC_BN/WENC_NWN)     // 32
#define WENC_NTHREADS  (WENC_NWM*WENC_NWN*32) // 512
#define WENC_MT        (WENC_WM/8)            // 4
#define WENC_NT        (WENC_WN/8)            // 4
#define WENC_BS_STRIDE 12

union wenc_int8_smem {
    struct {
        uint32_t Bs[2][WENC_BN][WENC_BS_STRIDE];
        float    Bd[2][WENC_BN][2];
        float    Bm[2][WENC_BN][2];
        uint32_t As[2][16][4][32]; // 16 mt tiles for BM=128
        __half   Ascale_s[2][WENC_BM];
        int16_t  Asum_s[2][WENC_BM][2];
    } k;
    half s_gelu[128][128]; // 32 KB (aliased with K-loop smem, 0 extra bytes)
};

template<int MODE>
__global__ __launch_bounds__(WENC_NTHREADS, 1)
static void wenc_gemm_int8_q4k_kernel(
        const uint32_t    *__restrict__ Af,
        const int16_t     *__restrict__ Asum,
        const __half      *__restrict__ Ascale,
        const block_q4_K  *__restrict__ W,
        const float       *__restrict__ bias,
        __half            *__restrict__ C,
        const __half      *__restrict__ R,
        int M, int N, int K, int ldC, int ldR, int GA,
        uint32_t          *__restrict__ Af_out = nullptr,
        int16_t           *__restrict__ Asum_out = nullptr,
        __half            *__restrict__ Ascale_out = nullptr)
{
    // Bs padded to stride 12 -> 100% collision-free shared memory access (32 unique banks!)
    __shared__ wenc_int8_smem smem;

    auto & Bs       = smem.k.Bs;
    auto & Bd       = smem.k.Bd;
    auto & Bm       = smem.k.Bm;
    auto & As       = smem.k.As;
    auto & Ascale_s = smem.k.Ascale_s;
    auto & Asum_s   = smem.k.Asum_s;
    auto & s_gelu   = smem.s_gelu;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = warp % WENC_NWM;
    const int wn   = warp / WENC_NWM;
    const int l4   = lane & 3;
    const int l8   = lane >> 2;

    const int npm  = (M + WENC_BM - 1) / WENC_BM;
    const int npn  = (N + WENC_BN - 1) / WENC_BN;

    const int SWIZZLE_G = 8;
    const int gsz0 = SWIZZLE_G * npn;
    const int gid  = blockIdx.x / gsz0;
    const int fm   = gid * SWIZZLE_G;
    const int gsz  = min(npm - fm, SWIZZLE_G);
    const int rem  = blockIdx.x % gsz0;
    const int pid_m = fm + (rem % gsz);
    const int pid_n = rem / gsz;
    if (pid_m >= npm || pid_n >= npn) return;

    const int m0 = pid_m * WENC_BM;
    const int n0 = pid_n * WENC_BN;

    const int KGA = K / GA;
    const int nit = K / WENC_BK;

    float facc[WENC_MT][WENC_NT][2];
    #pragma unroll
    for (int i = 0; i < WENC_MT; ++i)
        #pragma unroll
        for (int j = 0; j < WENC_NT; ++j) {
            facc[i][j][0] = 0.f; facc[i][j][1] = 0.f;
        }

    union {
        uint4 pre_b_u4;
        struct {
            float pre_bd;
            float pre_bm;
        };
    } pre_b;
    uint32_t pre_a_val[4];
    __half   pre_asc;
    int16_t  pre_as0, pre_as1;

    auto issue_loads_to_reg = [&](int k0) {
        const int kb_idx  = k0 / QK_K;
        const int g64_idx = (k0 % QK_K) / 64;

        // 1. Vectorized 128-bit loads for weights (threads 0..255)
        if (tid < 256) {
            pre_b.pre_b_u4 = {0, 0, 0, 0};
            const int r    = tid >> 1; // 0..127 column in W
            const int half = tid & 1;  // 0 (words 0..3) or 1 (words 4..7)
            const int gn   = n0 + r;
            if (gn < N) {
                const block_q4_K * b = W + (size_t)gn * (K / QK_K) + kb_idx;
                const uint4 * src = reinterpret_cast<const uint4 *>(b->qs + g64_idx * 32 + half * 16);
                asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                    : "=r"(pre_b.pre_b_u4.x), "=r"(pre_b.pre_b_u4.y), "=r"(pre_b.pre_b_u4.z), "=r"(pre_b.pre_b_u4.w)
                    : "l"(src));
            }
        } else {
            // 2. Scale & Min loads (threads 256..511: parallelized)
            pre_b.pre_bd = 0.f; pre_b.pre_bm = 0.f;
            const int t2 = tid - 256;
            const int r  = t2 >> 1;
            const int gi = t2 & 1;
            const int gn = n0 + r;
            if (gn < N) {
                const int is_idx = g64_idx * 2 + gi;
                const block_q4_K * b = W + (size_t)gn * (K / QK_K) + kb_idx;
                const float d  = __half2float(__low2half(b->dm));
                const float dm = __half2float(__high2half(b->dm));
                uint8_t s6, m6;
                wenc_get_scale_min_k4(is_idx, b->scales, s6, m6);
                pre_b.pre_bd = d  * (float)s6;
                pre_b.pre_bm = dm * (float)m6;
            }
        }

        // 3. Activation matrix Af loads (4 iterations = 2048 words)
        const size_t m_tile_base = (size_t)m0 >> 3;
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx    = tid + iter * 512;
            const int mt_idx = idx >> 7;
            const int rem_a  = idx & 127;
            const int u_idx  = rem_a >> 5;
            const int lane_i = rem_a & 31;
            const size_t g_mt = m_tile_base + mt_idx;
            uint32_t val = 0;
            if (g_mt < (size_t)((M + 7) >> 3)) {
                val = wenc_ldsm4(&Af[(g_mt * (K / 16) + (k0 >> 4) + u_idx) * 32 + lane_i]);
            }
            pre_a_val[iter] = val;
        }

        // 4. Activation scales & sums (threads 0..127 for BM=128)
        pre_asc = __float2half(1.0f);
        pre_as0 = 0; pre_as1 = 0;
        if (tid < WENC_BM) {
            const int row = m0 + tid;
            if (row < M) {
                pre_asc = Ascale[(size_t)row * KGA + (k0 / GA)];
                pre_as0 = Asum[(size_t)row * (K / 32) + (k0 >> 5)];
                pre_as1 = Asum[(size_t)row * (K / 32) + (k0 >> 5) + 1];
            }
        }
    };

    auto commit_reg_to_smem = [&](int buf) {
        if (tid < 256) {
            const int r    = tid >> 1;
            const int half = tid & 1;
            Bs[buf][r][half * 4 + 0] = pre_b.pre_b_u4.x;
            Bs[buf][r][half * 4 + 1] = pre_b.pre_b_u4.y;
            Bs[buf][r][half * 4 + 2] = pre_b.pre_b_u4.z;
            Bs[buf][r][half * 4 + 3] = pre_b.pre_b_u4.w;
        } else {
            const int t2   = tid - 256;
            const int r    = t2 >> 1;
            const int half = t2 & 1;
            Bd[buf][r][half] = pre_b.pre_bd;
            Bm[buf][r][half] = pre_b.pre_bm;
        }
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = tid + iter * 512;
            As[buf][idx >> 7][(idx & 127) >> 5][idx & 31] = pre_a_val[iter];
        }
        if (tid < WENC_BM) {
            Ascale_s[buf][tid]  = pre_asc;
            Asum_s[buf][tid][0] = pre_as0;
            Asum_s[buf][tid][1] = pre_as1;
        }
    };

    issue_loads_to_reg(0);
    commit_reg_to_smem(0);
    __syncthreads();

    for (int it = 0; it < nit; ++it) {
        const int buf = it & 1;

        if (it + 1 < nit) {
            issue_loads_to_reg((it + 1) * WENC_BK);
        }

        // Group 0 (low nibbles)
        {
            unsigned af[WENC_MT][2];
            float    sa[WENC_MT], sa_asp[WENC_MT];
            #pragma unroll
            for (int i = 0; i < WENC_MT; ++i) {
                const int row_local = wm * WENC_WM + i * 8 + l8;
                const int mt_local  = row_local >> 3;
                af[i][0] = As[buf][mt_local][0][lane];
                af[i][1] = As[buf][mt_local][1][lane];
                sa[i]    = __half2float(Ascale_s[buf][row_local]);
                sa_asp[i] = sa[i] * (float)Asum_s[buf][row_local][0];
            }

            #pragma unroll
            for (int j = 0; j < WENC_NT; ++j) {
                const int nloc      = wn * WENC_WN + j * 8 + l8;
                const uint32_t w_lo = Bs[buf][nloc][l4];
                const uint32_t w_hi = Bs[buf][nloc][4 + l4];
                const unsigned b0   = w_lo & 0x0F0F0F0Fu;
                const unsigned b1   = w_hi & 0x0F0F0F0Fu;

                const int n_col_0   = wn * WENC_WN + j * 8 + 2 * l4;
                const float dsc0    = Bd[buf][n_col_0][0];
                const float dmn0    = Bm[buf][n_col_0][0];
                const float dsc1    = Bd[buf][n_col_0 + 1][0];
                const float dmn1    = Bm[buf][n_col_0 + 1][0];

                #pragma unroll
                for (int i = 0; i < WENC_MT; ++i) {
                    int acc0 = 0, acc1 = 0;
                    wenc_mma_s8(acc0, acc1, af[i][0], b0, acc0, acc1);
                    wenc_mma_s8(acc0, acc1, af[i][1], b1, acc0, acc1);
                    const float s_dsc0 = sa[i] * dsc0;
                    const float s_dsc1 = sa[i] * dsc1;
                    facc[i][j][0] = fmaf(s_dsc0, (float)acc0, fmaf(-dmn0, sa_asp[i], facc[i][j][0]));
                    facc[i][j][1] = fmaf(s_dsc1, (float)acc1, fmaf(-dmn1, sa_asp[i], facc[i][j][1]));
                }
            }
        }

        // Group 1 (high nibbles)
        {
            unsigned af[WENC_MT][2];
            float    sa[WENC_MT], sa_asp[WENC_MT];
            #pragma unroll
            for (int i = 0; i < WENC_MT; ++i) {
                const int row_local = wm * WENC_WM + i * 8 + l8;
                const int mt_local  = row_local >> 3;
                af[i][0] = As[buf][mt_local][2][lane];
                af[i][1] = As[buf][mt_local][3][lane];
                sa[i]    = __half2float(Ascale_s[buf][row_local]);
                sa_asp[i] = sa[i] * (float)Asum_s[buf][row_local][1];
            }

            #pragma unroll
            for (int j = 0; j < WENC_NT; ++j) {
                const int nloc      = wn * WENC_WN + j * 8 + l8;
                const uint32_t w_lo = Bs[buf][nloc][l4];
                const uint32_t w_hi = Bs[buf][nloc][4 + l4];
                const unsigned b0   = (w_lo >> 4) & 0x0F0F0F0Fu;
                const unsigned b1   = (w_hi >> 4) & 0x0F0F0F0Fu;

                const int n_col_0   = wn * WENC_WN + j * 8 + 2 * l4;
                const float dsc0    = Bd[buf][n_col_0][1];
                const float dmn0    = Bm[buf][n_col_0][1];
                const float dsc1    = Bd[buf][n_col_0 + 1][1];
                const float dmn1    = Bm[buf][n_col_0 + 1][1];

                #pragma unroll
                for (int i = 0; i < WENC_MT; ++i) {
                    int acc0 = 0, acc1 = 0;
                    wenc_mma_s8(acc0, acc1, af[i][0], b0, acc0, acc1);
                    wenc_mma_s8(acc0, acc1, af[i][1], b1, acc0, acc1);
                    const float s_dsc0 = sa[i] * dsc0;
                    const float s_dsc1 = sa[i] * dsc1;
                    facc[i][j][0] = fmaf(s_dsc0, (float)acc0, fmaf(-dmn0, sa_asp[i], facc[i][j][0]));
                    facc[i][j][1] = fmaf(s_dsc1, (float)acc1, fmaf(-dmn1, sa_asp[i], facc[i][j][1]));
                }
            }
        }

        if (it + 1 < nit) {
            commit_reg_to_smem(buf ^ 1);
            __syncthreads();
        }
    }

    if constexpr (MODE == WENC_MODE_GELU_QUANT_INT8) {
        // Step 1: Write GELU outputs to shared memory s_gelu
        #pragma unroll
        for (int j = 0; j < WENC_NT; ++j) {
            const int c_in_cta0 = wn * WENC_WN + j * 8 + l4 * 2;
            const int c_in_cta1 = c_in_cta0 + 1;
            const int ncol0 = n0 + c_in_cta0;
            const int ncol1 = n0 + c_in_cta1;

            float bv0 = 0.f, bv1 = 0.f;
            if (bias) {
                bv0 = (ncol0 < N) ? bias[ncol0] : 0.f;
                bv1 = (ncol1 < N) ? bias[ncol1] : 0.f;
            }

            #pragma unroll
            for (int i = 0; i < WENC_MT; ++i) {
                const int r_in_cta = wm * WENC_WM + i * 8 + l8;
                const int row = m0 + r_in_cta;

                float v0 = facc[i][j][0] + bv0;
                float v1 = facc[i][j][1] + bv1;

                v0 = wenc_gelu(v0);
                v1 = wenc_gelu(v1);

                if (row < M && ncol0 < N) s_gelu[r_in_cta][c_in_cta0] = __float2half(v0);
                if (row < M && ncol1 < N) s_gelu[r_in_cta][c_in_cta1] = __float2half(v1);
            }
        }
        __syncthreads();

        // Step 2: Intra-CTA 128-element group quantization to INT8
        const int grp      = pid_n;
        const int r_in_cta = warp * 8 + (lane / 4);
        const int row      = m0 + r_in_cta;
        const int sub_blk  = lane & 3;

        float vals[32];
        float local_max = 0.0f;

        if (row < M) {
            #pragma unroll
            for (int e = 0; e < 32; ++e) {
                float v = (float)s_gelu[r_in_cta][sub_blk * 32 + e];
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

        // Zero-overhead SMEM aliasing: reuse s_gelu row (256 bytes) for 128 INT8 elements
        int8_t (*s_q_row)[256] = (int8_t (*)[256])s_gelu;

        int sum32 = 0;
        if (row < M) {
            #pragma unroll
            for (int e = 0; e < 32; ++e) {
                int q_val = __float2int_rn(vals[e] * inv_s);
                int8_t q = (int8_t)max(-127, min(127, q_val));
                s_q_row[r_in_cta][sub_blk * 32 + e] = q;
                sum32 += (int)q;
            }

            Asum_out[(size_t)row * (N / 32) + grp * 4 + sub_blk] = (int16_t)sum32;
            if (sub_blk == 0) {
                Ascale_out[(size_t)row * (N / 128) + grp] = __float2half(scale);
            }
        }
        __syncthreads();

        // Step 3: Write Af in MMA-ready fragment layout
        const int mt = (m0 / 8) + warp;
        const int r_tile = lane >> 2;
        const int l4_idx = lane & 3;

        if (m0 + warp * 8 + r_tile < M) {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                uint32_t w = *reinterpret_cast<const uint32_t*>(&s_q_row[warp * 8 + r_tile][u * 16 + l4_idx * 4]);
                Af_out[((size_t)mt * (N / 16) + grp * 8 + u) * 32 + lane] = w;
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < WENC_NT; ++j) {
            const int ncol = n0 + wn * WENC_WN + j * 8 + l4 * 2;
            if (ncol >= N) continue;

            float bv0 = 0.f, bv1 = 0.f;
            if (bias) {
                bv0 = bias[ncol];
                bv1 = (ncol + 1 < N) ? bias[ncol + 1] : 0.f;
            }

            #pragma unroll
            for (int i = 0; i < WENC_MT; ++i) {
                const int row = m0 + wm * WENC_WM + i * 8 + l8;
                if (row >= M) continue;

                float v0 = facc[i][j][0] + bv0;
                float v1 = facc[i][j][1] + bv1;

                if (MODE == WENC_MODE_GELU || MODE == WENC_MODE_GELU_RESID) {
                    v0 = wenc_gelu(v0);
                    v1 = wenc_gelu(v1);
                }
                if (MODE == WENC_MODE_RESID || MODE == WENC_MODE_GELU_RESID) {
                    if (R) {
                        v0 += __half2float(R[(size_t)row * ldR + ncol]);
                        if (ncol + 1 < N) {
                            v1 += __half2float(R[(size_t)row * ldR + ncol + 1]);
                        }
                    }
                }

                __half2 p = __floats2half2_rn(v0, v1);
                *(__half2 *)(&C[(size_t)row * ldC + ncol]) = p;
            }
        }
    }
}

template<int MODE>
static inline cudaError_t wenc_gemm_int8_q4k_launch(
    const uint32_t   * Af,
    const int16_t    * Asum,
    const __half     * Ascale,
    const block_q4_K * W,
    const float      * bias,
    const half       * residual,
    half             * C_fp16,
    int M, int N, int K,
    cudaStream_t stream,
    int GA = 128,
    uint32_t         * Af_out = nullptr,
    int16_t          * Asum_out = nullptr,
    __half           * Ascale_out = nullptr)
{
    if (M <= 0 || N <= 0 || K <= 0) return cudaSuccess;

    const int npm = (M + WENC_BM - 1) / WENC_BM;
    const int npn = (N + WENC_BN - 1) / WENC_BN;
    const int grid = npm * npn;

    wenc_gemm_int8_q4k_kernel<MODE><<<grid, WENC_NTHREADS, 0, stream>>>(
        Af, Asum, Ascale, W, bias, C_fp16, residual, M, N, K, N, N, GA,
        Af_out, Asum_out, Ascale_out);

    return cudaGetLastError();
}
