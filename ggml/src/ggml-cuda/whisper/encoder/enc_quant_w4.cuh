#pragma once
// [Wispher-Custom] whisper/encoder/enc_quant_w4.cuh — квантизация активаций в INT4 (FWHT64 + DC-отделение)
// Включается ТОЛЬКО из whisper-encoder.cu (единая единица трансляции: тот же код ядер, что и до разбиения).

// Fused LayerNorm + FWHT64 + Symmetric INT4 Quantization with Exact DC Separation
template<int K>
__global__ __launch_bounds__(256) void wenc_ln_fwht_quant4_kernel(
    const half * __restrict__ x,
    const void * __restrict__ gamma_,
    const void * __restrict__ beta_,
    uint32_t * __restrict__ out_q4,
    __half * __restrict__ out_scale,
    __half * __restrict__ out_y0,
    int M, float eps, int ln_is_f16
) {
    const int lane = threadIdx.x;
    const int r8   = threadIdx.y;
    const int row  = blockIdx.x * blockDim.y + r8;
    if (row >= M) return;

    const half * row_x = x + (size_t)row * K;

    const float * g  = (const float *)gamma_;
    const float * b  = (const float *)beta_;
    const half  * gh = (const half  *)gamma_;
    const half  * bh = (const half  *)beta_;

    float sum = 0.0f;
    constexpr int PER_THREAD = K / 32;
    #pragma unroll
    for (int i = 0; i < PER_THREAD; ++i) {
        const int k = i * 32 + lane;
        sum += __half2float(row_x[k]);
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, mask);
    }
    float mean = sum / float(K);

    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < PER_THREAD; ++i) {
        const int k = i * 32 + lane;
        float diff = __half2float(row_x[k]) - mean;
        sum_sq += diff * diff;
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, mask);
    }
    float inv_std = rsqrtf((sum_sq / float(K)) + eps);

    constexpr int NUM_GROUPS = K / 64;
    #pragma unroll
    for (int grp = 0; grp < NUM_GROUPS; ++grp) {
        int base_k = grp * 64;
        int k0 = base_k + lane * 2;
        int k1 = k0 + 1;

        float g0 = gamma_ ? (ln_is_f16 ? __half2float(gh[k0]) : g[k0]) : 1.0f;
        float b0 = beta_  ? (ln_is_f16 ? __half2float(bh[k0]) : b[k0]) : 0.0f;
        float g1 = gamma_ ? (ln_is_f16 ? __half2float(gh[k1]) : g[k1]) : 1.0f;
        float b1 = beta_  ? (ln_is_f16 ? __half2float(bh[k1]) : b[k1]) : 0.0f;

        float v0 = (__half2float(row_x[k0]) - mean) * inv_std * g0 + b0;
        float v1 = (__half2float(row_x[k1]) - mean) * inv_std * g1 + b1;

        // Pure Walsh-Hadamard H64 without Bernoulli signs
        fwht64_reg(v0, v1, lane);

        // Exact DC Separation: lane 0 isolates (H64 x)_0
        float y0_val = 0.0f;
        if (lane == 0) {
            y0_val = v0;
            v0 = 0.0f; // Zero out DC so AC dynamic range [-8, +7] is pure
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

        uint32_t b_lane0 = __shfl_sync(0xffffffff, byte_val, (lane & ~3) + 0);
        uint32_t b_lane1 = __shfl_sync(0xffffffff, byte_val, (lane & ~3) + 1);
        uint32_t b_lane2 = __shfl_sync(0xffffffff, byte_val, (lane & ~3) + 2);
        uint32_t b_lane3 = __shfl_sync(0xffffffff, byte_val, (lane & ~3) + 3);

        uint32_t word_val = b_lane0 | (b_lane1 << 8) | (b_lane2 << 16) | (b_lane3 << 24);

        if ((lane & 3) == 0) {
            int word_idx = grp * 8 + (lane / 4);
            out_q4[(size_t)row * (K / 8) + word_idx] = word_val;
        }

        if (lane == 0) {
            out_scale[(size_t)row * NUM_GROUPS + grp] = __float2half(scale);
            out_y0[(size_t)row * NUM_GROUPS + grp]    = __float2half(y0_val);
        }
    }
}

// FWHT64 + Symmetric INT4 Quantization from FP16 activations with Exact DC Separation
template<int K>
__global__ __launch_bounds__(256) void wenc_fwht_quant4_kernel(
    const half * __restrict__ in,
    uint32_t * __restrict__ out_q4,
    __half * __restrict__ out_scale,
    __half * __restrict__ out_y0,
    int M
) {
    const int lane = threadIdx.x;
    const int r8   = threadIdx.y;
    const int row  = blockIdx.x * blockDim.y + r8;
    if (row >= M) return;

    const half * row_in = in + (size_t)row * K;
    constexpr int NUM_GROUPS = K / 64;

    #pragma unroll
    for (int grp = 0; grp < NUM_GROUPS; ++grp) {
        int base_k = grp * 64;
        int k0 = base_k + lane * 2;
        int k1 = k0 + 1;

        float v0 = __half2float(row_in[k0]);
        float v1 = __half2float(row_in[k1]);

        // Pure Walsh-Hadamard H64 without Bernoulli signs
        fwht64_reg(v0, v1, lane);

        // Exact DC Separation: lane 0 isolates (H64 x)_0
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
            int word_idx = grp * 8 + (lane / 4);
            out_q4[(size_t)row * (K / 8) + word_idx] = word_val;
        }

        if (lane == 0) {
            out_scale[(size_t)row * NUM_GROUPS + grp] = __float2half(scale);
            out_y0[(size_t)row * NUM_GROUPS + grp]    = __float2half(y0_val);
        }
    }
}
