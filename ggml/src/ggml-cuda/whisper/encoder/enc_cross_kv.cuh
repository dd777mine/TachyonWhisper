#pragma once
// [Wispher-Custom] whisper/encoder/enc_cross_kv.cuh — запись cross-attention K/V в kv_cross (FP32/FP16/Q4_0/Q8_0) + fused cross-проекция.
// Включается ТОЛЬКО из whisper-encoder.cu (использует g_enc_ctx, launch-функции GEMM и квантизации).

// ---------------------------------------------------------------------------
//  Cross-Attention Fast Transpose & Store to kv_cross
// ---------------------------------------------------------------------------
__global__ void whisper_cross_transpose_store_kernel(
    const float * __restrict__ Kcross,
    const float * __restrict__ Vcross,
    half        * __restrict__ k_dst,
    half        * __restrict__ v_dst,
    int B, int slot_base, int il, int max_chunks)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * 1500 * 1280;
    if (idx >= total) return;

    const int c  = idx % 1280;
    const int bt = idx / 1280;
    const int b  = bt / 1500;
    const int t  = bt % 1500;

    const int h = c / 64;
    const int d = c % 64;

    const size_t slot_idx = (size_t)il * max_chunks + slot_base + b;
    const size_t dst_idx  = slot_idx * (1280 * 1536) + (size_t)h * (1536 * 64) + (size_t)t * 64 + d;

    k_dst[dst_idx] = __float2half_rn(Kcross[idx]);
    v_dst[dst_idx] = __float2half_rn(Vcross[idx]);
}

extern "C" GGML_BACKEND_API void whisper_cuda_cross_transpose_store(
    const float * Kcross,
    const float * Vcross,
    void        * k_dst,
    void        * v_dst,
    int B, int slot_base, int il, int max_chunks,
    void * stream)
{
    const int total = B * 1500 * 1280;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    whisper_cross_transpose_store_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        Kcross, Vcross, (half *)k_dst, (half *)v_dst, B, slot_base, il, max_chunks);
}

// ---------------------------------------------------------------------------
//  Native INT8 Tensor Core Fused Cross-Attention Projection (Zero VRAM weight expansion)
//  Computes Kcross and Vcross directly on Turing sm_75 Tensor Cores using block_q4_K weights
//  and stores directly into kv_cross in head-contiguous FP16 layout.
// ---------------------------------------------------------------------------
__global__ void whisper_cross_transpose_store_half_kernel(
    const half  * __restrict__ Kcross,
    const half  * __restrict__ Vcross,
    half        * __restrict__ k_dst,
    half        * __restrict__ v_dst,
    int B, int slot_base, int il, int max_chunks,
    float k_scale)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * 1500 * 1280;
    if (idx >= total) return;

    const int c  = idx % 1280;
    const int bt = idx / 1280;
    const int b  = bt / 1500;
    const int t  = bt % 1500;

    const int h = c / 64;
    const int d = c % 64;

    const size_t slot_idx = (size_t)il * max_chunks + slot_base + b;
    const size_t dst_idx  = slot_idx * (1280 * 1536) + (size_t)h * (1536 * 64) + (size_t)t * 64 + d;

    float k_val = __half2float(Kcross[idx]) * k_scale;
    k_dst[dst_idx] = __float2half_rn(k_val);
    v_dst[dst_idx] = Vcross[idx];
}

// ---------------------------------------------------------------------------
//  Native INT4/Q4_0 Fused Cross-Attention Projection
//  Quantizes Kcross and Vcross directly into block_q4_0 in GDDR6
//  Cutting kv_cross memory footprint from 2.01 GB to 1.07 GB (1.88x savings)
// ---------------------------------------------------------------------------
__global__ void whisper_cross_transpose_store_q4_0_kernel(
    const half  * __restrict__ Kcross,
    const half  * __restrict__ Vcross,
    void        * __restrict__ k_dst_void,
    void        * __restrict__ v_dst_void,
    int B, int slot_base, int il, int max_chunks,
    float k_scale, int ld = 1280)   // [Wispher-Custom] ld — шаг строки K/V (2560: выход W4A4-GEMM [K | V])
{
    block_q4_0 * k_dst = (block_q4_0 *)k_dst_void;
    block_q4_0 * v_dst = (block_q4_0 *)v_dst_void;

    const int global_warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane_id        = threadIdx.x & 31;
    const int wid            = threadIdx.x >> 5;

    const int total_heads = B * 1500 * 20;
    if (global_warp_id >= total_heads) return;

    // Decode global_warp_id into (b, t, h)
    const int h    = global_warp_id % 20;              // 0..19
    const int rem1 = global_warp_id / 20;              // b * 1500 + t
    const int t    = rem1 % 1500;                      // 0..1499
    const int b    = rem1 / 1500;                      // 0..B-1

    // Channel index c in [0, 1280)
    const size_t row_src = ((size_t)b * 1500 + t) * ld;
    const int c0 = h * 64 + lane_id * 2 + 0;
    const int c1 = h * 64 + lane_id * 2 + 1;

    // Load K and V
    float k0 = __half2float(Kcross[row_src + c0]) * k_scale;
    float k1 = __half2float(Kcross[row_src + c1]) * k_scale;
    float v0 = __half2float(Vcross[row_src + c0]);
    float v1 = __half2float(Vcross[row_src + c1]);

    // Apply orthonormal Hadamard H64 on K (eliminates cross-attention outliers)
    fwht64_reg(k0, k1, lane_id);

    // Optimal L2 Scale for K (independent across lanes 0..15 and 16..31)
    float amax_k = fmaxf(fabsf(k0), fabsf(k1));
    #pragma unroll
    for (int mask = 8; mask > 0; mask >>= 1) {
        amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffff, amax_k, mask));
    }
    float s0_k = (amax_k * 0.90f) / 7.0f;
    float inv_s0_k = (s0_k > 1e-8f) ? (1.0f / s0_k) : 0.0f;
    int q0_k = max(-8, min(7, int(roundf(k0 * inv_s0_k))));
    int q1_k = max(-8, min(7, int(roundf(k1 * inv_s0_k))));

    float num_k = k0 * float(q0_k) + k1 * float(q1_k);
    float den_k = float(q0_k * q0_k + q1_k * q1_k);
    #pragma unroll
    for (int mask = 8; mask > 0; mask >>= 1) {
        num_k += __shfl_xor_sync(0xffffffff, num_k, mask);
        den_k += __shfl_xor_sync(0xffffffff, den_k, mask);
    }
    float d_k = (den_k > 0.0f) ? (num_k / den_k) : 0.0f;

    // Optimal L2 Scale for V
    float amax_v = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int mask = 8; mask > 0; mask >>= 1) {
        amax_v = fmaxf(amax_v, __shfl_xor_sync(0xffffffff, amax_v, mask));
    }
    float s0_v = (amax_v * 0.90f) / 7.0f;
    float inv_s0_v = (s0_v > 1e-8f) ? (1.0f / s0_v) : 0.0f;
    int q0_v = max(-8, min(7, int(roundf(v0 * inv_s0_v))));
    int q1_v = max(-8, min(7, int(roundf(v1 * inv_s0_v))));

    float num_v = v0 * float(q0_v) + v1 * float(q1_v);
    float den_v = float(q0_v * q0_v + q1_v * q1_v);
    #pragma unroll
    for (int mask = 8; mask > 0; mask >>= 1) {
        num_v += __shfl_xor_sync(0xffffffff, num_v, mask);
        den_v += __shfl_xor_sync(0xffffffff, den_v, mask);
    }
    float d_v = (den_v > 0.0f) ? (num_v / den_v) : 0.0f;

    // Shared memory for warp intra-block nibble permutation
    __shared__ uint8_t s_k_q[8][64];
    __shared__ uint8_t s_v_q[8][64];

    s_k_q[wid][lane_id * 2 + 0] = (uint8_t)(q0_k + 8);
    s_k_q[wid][lane_id * 2 + 1] = (uint8_t)(q1_k + 8);
    s_v_q[wid][lane_id * 2 + 0] = (uint8_t)(q0_v + 8);
    s_v_q[wid][lane_id * 2 + 1] = (uint8_t)(q1_v + 8);

    __syncwarp();

    const size_t slot_idx = (size_t)il * max_chunks + slot_base + b;
    const size_t dst_base = (slot_idx * 20 * 1536 + (size_t)h * 1536 + (size_t)t) * 2;
    const size_t dst_block0 = dst_base + 0;
    const size_t dst_block1 = dst_base + 1;

    if (lane_id == 0) {
        k_dst[dst_block0].d = __float2half_rn(d_k);
        v_dst[dst_block0].d = __float2half_rn(d_v);
    }
    if (lane_id == 16) {
        k_dst[dst_block1].d = __float2half_rn(d_k);
        v_dst[dst_block1].d = __float2half_rn(d_v);
    }

    if (lane_id < 16) {
        uint8_t low_k  = s_k_q[wid][lane_id];
        uint8_t high_k = s_k_q[wid][lane_id + 16];
        k_dst[dst_block0].qs[lane_id] = (uint8_t)(low_k | (high_k << 4));

        uint8_t low_v  = s_v_q[wid][lane_id];
        uint8_t high_v = s_v_q[wid][lane_id + 16];
        v_dst[dst_block0].qs[lane_id] = (uint8_t)(low_v | (high_v << 4));
    } else {
        int j = lane_id - 16;
        uint8_t low_k  = s_k_q[wid][32 + j];
        uint8_t high_k = s_k_q[wid][32 + j + 16];
        k_dst[dst_block1].qs[j] = (uint8_t)(low_k | (high_k << 4));

        uint8_t low_v  = s_v_q[wid][32 + j];
        uint8_t high_v = s_v_q[wid][32 + j + 16];
        v_dst[dst_block1].qs[j] = (uint8_t)(low_v | (high_v << 4));
    }
}

// ---------------------------------------------------------------------------
//  Native INT8/Q8_0 Fused Cross-Attention Projection
//  Quantizes Kcross and Vcross directly into block_q8_0 in GDDR6
//  Cutting kv_cross memory footprint from 2.01 GB to 1.07 GB (1.88x savings)
// ---------------------------------------------------------------------------
__global__ void whisper_cross_transpose_store_q8_0_kernel(
    const half  * __restrict__ Kcross,
    const half  * __restrict__ Vcross,
    void        * __restrict__ k_dst_void,
    void        * __restrict__ v_dst_void,
    int B, int slot_base, int il, int max_chunks,
    float k_scale)
{
    block_q8_0 * k_dst = (block_q8_0 *)k_dst_void;
    block_q8_0 * v_dst = (block_q8_0 *)v_dst_void;

    const int global_warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane_id        = threadIdx.x & 31;

    const int total_blocks = B * 1500 * 20 * 2;
    if (global_warp_id >= total_blocks) return;

    // Decode global_warp_id into (b, t, h, blk)
    const int blk  = global_warp_id & 1;               // 0 or 1
    const int rem0 = global_warp_id >> 1;              // b * 1500 * 20 + t * 20 + h
    const int h    = rem0 % 20;                        // 0..19
    const int rem1 = rem0 / 20;                        // b * 1500 + t
    const int t    = rem1 % 1500;                      // 0..1499
    const int b    = rem1 / 1500;                      // 0..B-1

    // Channel index c in [0, 1280)
    const int c = h * 64 + blk * 32 + lane_id;
    const size_t src_idx = ((size_t)b * 1500 + t) * 1280 + c;

    // --- Process K ---
    float k_val = __half2float(Kcross[src_idx]) * k_scale;
    float k_amax = fabsf(k_val);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        k_amax = fmaxf(k_amax, __shfl_xor_sync(0xffffffff, k_amax, mask));
    }
    const float k_d = (k_amax > 1e-8f) ? (k_amax / 127.0f) : 0.0f;
    const float k_inv_d = (k_d > 1e-8f) ? (1.0f / k_d) : 0.0f;
    const int8_t k_q = (int8_t) max(-128, min(127, __float2int_rn(k_val * k_inv_d)));

    const size_t slot_idx = (size_t)il * max_chunks + slot_base + b;
    const size_t dst_block_idx = (slot_idx * 20 * 1536 + (size_t)h * 1536 + (size_t)t) * 2 + blk;

    if (lane_id == 0) {
        k_dst[dst_block_idx].d = __float2half_rn(k_d);
    }
    k_dst[dst_block_idx].qs[lane_id] = k_q;

    // --- Process V ---
    float v_val = __half2float(Vcross[src_idx]);
    float v_amax = fabsf(v_val);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v_amax = fmaxf(v_amax, __shfl_xor_sync(0xffffffff, v_amax, mask));
    }
    const float v_d = (v_amax > 1e-8f) ? (v_amax / 127.0f) : 0.0f;
    const float v_inv_d = (v_d > 1e-8f) ? (1.0f / v_d) : 0.0f;
    const int8_t v_q = (int8_t) max(-128, min(127, __float2int_rn(v_val * v_inv_d)));

    if (lane_id == 0) {
        v_dst[dst_block_idx].d = __float2half_rn(v_d);
    }
    v_dst[dst_block_idx].qs[lane_id] = v_q;
}

extern "C" GGML_BACKEND_API bool whisper_cuda_cross_proj_fused(
    const float  * d_enc_out,
    const void  ** layers_cross_k_w,
    const void  ** layers_cross_v_w,
    const float ** layers_cross_v_b,
    void         * kv_cross_k,
    void         * kv_cross_v,
    int            B_chunk,
    int            slot_base,
    int            max_chunks,
    void         * stream_ptr,
    int            kv_type)
{
    if (!whisper_cuda_enc_supported()) return false;
    if (B_chunk <= 0 || !d_enc_out || !kv_cross_k || !kv_cross_v) return false;

    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const int M = B_chunk * 1500;
    const int K = 1280;
    const float k_scale = 0.35355339f; // powf(64.0f, -0.25f)

    if (g_enc_ctx && g_enc_ctx->max_M < M) {
        whisper_cuda_enc_ctx_free(g_enc_ctx);
        g_enc_ctx = nullptr;
    }
    if (!g_enc_ctx) {
        g_enc_ctx = whisper_cuda_enc_ctx_create(M, stream);
        if (!g_enc_ctx) return false;
    }
    g_enc_ctx->M = M;

    // [Wispher-Custom] W4A4: выход энкодера -> Адамар 256 + INT4 один раз, затем на слой декодера один GEMM N=2560 ([K | V])
    // в y1 и q4_0-транспонирование с шагом 2560. Только kv_cross Q4_0 и полный набор слоёв в секции 'W4X1' блоба.
    {
        static const bool w4x_off = getenv("WENC_W4X") && atoi(getenv("WENC_W4X")) == 0;
        bool all = !w4x_off && kv_type == GGML_TYPE_Q4_0 && wenc_w4a4_load() && s_w4x_nl >= WHISPER_DIM_N_DEC_LAYER;
        for (int il = 0; all && il < WHISPER_DIM_N_DEC_LAYER; ++il) all = layers_cross_k_w[il] && layers_cross_v_w[il];
        if (all) {
            const int Mp = (M + W4K_BM - 1) / W4K_BM * W4K_BM;
            uint8_t * A = (uint8_t *)g_enc_ctx->d_conv_buf;
            uint8_t * sap = A + (((size_t)(K / 128) * Mp * 64 + 255) & ~(size_t)255);
            wenc_w4a_quant_k1280<false, float><<<dim3(Mp / 8), dim3(32, 8), 0, stream>>>(d_enc_out, nullptr, nullptr, 0, 0.f, M, Mp, A, sap, g_enc_ctx->arow);
            const int blocks_x = ((B_chunk * 1500 * 20 * 32) + 127) / 128;
            for (int il = 0; il < WHISPER_DIM_N_DEC_LAYER; ++il) {
                if (wenc_w4a_gemm<W4A_3B, W4A_ACT>(A, sap, g_enc_ctx->arow, s_w4x[il], nullptr, g_enc_ctx->y1, M, Mp, stream) != cudaSuccess) return false;
                whisper_cross_transpose_store_q4_0_kernel<<<blocks_x, 128, 0, stream>>>(
                    g_enc_ctx->y1, g_enc_ctx->y1 + 1280, kv_cross_k, kv_cross_v, B_chunk, slot_base, il, max_chunks, k_scale, 2560);
            }
            return cudaGetLastError() == cudaSuccess;
        }
    }

    // 1. Quantize activations d_enc_out [M, K] into Af, Asum, Ascale ONCE for all layers
    wenc_quant_act_launch<float>(d_enc_out, g_enc_ctx->Af, g_enc_ctx->Asum, g_enc_ctx->Ascale, M, K, 128, stream);

    const bool is_q4 = (kv_type == GGML_TYPE_Q4_0);
    const bool is_q8 = (kv_type == GGML_TYPE_Q8_0);

    const int total_half = B_chunk * 1500 * 1280;
    const int threads_half = 256;
    const int blocks_half = (total_half + threads_half - 1) / threads_half;

    const int total_blocks_q = B_chunk * 1500 * 20 * 2;
    const int total_heads_q = B_chunk * 1500 * 20;
    const int threads_q = 128;
    const int blocks_q = ((total_blocks_q * 32) + threads_q - 1) / threads_q;
    const int blocks_q4 = ((total_heads_q * 32) + threads_q - 1) / threads_q;

    for (int il = 0; il < WHISPER_DIM_N_DEC_LAYER; ++il) {
        if (!layers_cross_k_w[il] || !layers_cross_v_w[il]) continue;

        // K projection: Af x W_k^T -> g_enc_ctx->xn [M, 1280] (half)
        wenc_gemm_int8_q4k_launch<WENC_MODE_ACT>(
            g_enc_ctx->Af, g_enc_ctx->Asum, g_enc_ctx->Ascale,
            (const block_q4_K *)layers_cross_k_w[il], nullptr,
            nullptr, g_enc_ctx->xn,
            M, K, K, stream);

        // V projection: Af x W_v^T + bias -> g_enc_ctx->y1 [M, 1280] (half)
        wenc_gemm_int8_q4k_launch<WENC_MODE_ACT>(
            g_enc_ctx->Af, g_enc_ctx->Asum, g_enc_ctx->Ascale,
            (const block_q4_K *)layers_cross_v_w[il], layers_cross_v_b[il],
            nullptr, g_enc_ctx->y1,
            M, K, K, stream);

        // Transpose and store into kv_cross
        if (is_q4) {
            whisper_cross_transpose_store_q4_0_kernel<<<blocks_q4, threads_q, 0, stream>>>(
                g_enc_ctx->xn, g_enc_ctx->y1,
                kv_cross_k, kv_cross_v,
                B_chunk, slot_base, il, max_chunks, k_scale);
        } else if (is_q8) {
            whisper_cross_transpose_store_q8_0_kernel<<<blocks_q, threads_q, 0, stream>>>(
                g_enc_ctx->xn, g_enc_ctx->y1,
                kv_cross_k, kv_cross_v,
                B_chunk, slot_base, il, max_chunks, k_scale);
        } else {
            whisper_cross_transpose_store_half_kernel<<<blocks_half, threads_half, 0, stream>>>(
                g_enc_ctx->xn, g_enc_ctx->y1,
                (half *)kv_cross_k, (half *)kv_cross_v,
                B_chunk, slot_base, il, max_chunks, k_scale);
        }
    }

    return (cudaGetLastError() == cudaSuccess);
}

extern "C" GGML_BACKEND_API void whisper_cuda_stream_sync(void * stream_ptr) {
    if (stream_ptr) {
        cudaStreamSynchronize((cudaStream_t)stream_ptr);
    }
}
