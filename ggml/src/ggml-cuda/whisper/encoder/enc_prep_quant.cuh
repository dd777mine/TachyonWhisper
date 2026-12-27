#pragma once
// [Wispher-Custom] whisper/encoder/enc_prep_quant.cuh — подготовка входа, квантизация активаций INT8, fused LN+quant
#include <type_traits>
// Включается ТОЛЬКО из whisper-encoder.cu (единая единица трансляции: тот же код ядер, что и до разбиения).

// ---------------------------------------------------------------------------
//  0. Input preparation: transpose Conv1D output [B, 1280, 1500] + e_pe [1500, 1280] -> FP16 [B * 1500, 1280]
// ---------------------------------------------------------------------------
__global__ void wenc_prep_input_kernel(
        const float * __restrict__ d_conv_out,
        const float * __restrict__ d_e_pe,
        half        * __restrict__ d_s,
        int M, int K)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * K;
    if (idx >= total) return;

    const int m = idx / K;
    const int k = idx % K;

    const int b = m / 1500;
    const int t = m % 1500;

    // d_conv_out has shape [B, channel=K, time=1500]
    // Chunk b starts at offset b * (K * 1500); channel k, time t is at k * 1500 + t
    const size_t conv_idx = (size_t)b * (K * 1500) + (size_t)k * 1500 + t;
    const float c_val = d_conv_out[conv_idx];

    // Positional embedding d_e_pe has shape [time=1500, channel=K]
    // Every chunk uses identical positional embeddings for time t
    const float p_val = d_e_pe ? d_e_pe[(size_t)t * K + k] : 0.0f;

    d_s[(size_t)m * K + k] = __float2half_rn(c_val + p_val);
}

// ---------------------------------------------------------------------------
//  1. Activation Dynamic Quantization: FP16 [M, K] -> MMA-ready Af + Asum + Ascale
//     Grouped Quantization per 128-element block (GA=128)
//     Af: [ceil(M/8), K/16, 32] mma-ready fragments (1 uint32 per thread)
//     Asum: [M, K/32] partial sums per 32-element group for dmin*mn correction
//     Ascale: [M, K/GA] FP16 scale factors per 128-element group
// ---------------------------------------------------------------------------
__device__ __forceinline__ float to_f32_val(half v)  { return __half2float(v); }
__device__ __forceinline__ float to_f32_val(float v) { return v; }

template<typename T>
__global__ __launch_bounds__(256)
static void wenc_quant_act_kernel(
        const T      *__restrict__ X,
        uint32_t     *__restrict__ Af,
        int16_t      *__restrict__ Asum,
        __half       *__restrict__ Ascale,
        int M, int K, int GA)
{
    const int lane  = threadIdx.x;
    const int r8    = threadIdx.y;
    const int row   = blockIdx.x * 8 + r8;
    const bool valid = (row < M);

    const int mt  = blockIdx.x;
    const int KGA = K / GA;

    __shared__ int8_t s_a[8][256];

    const T * xrow = valid ? (X + (size_t)row * K) : nullptr;

    for (int kb = 0; kb < K; kb += 256) {
        float vals[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int k = kb + i * 32 + lane;
            vals[i] = (valid && k < K) ? to_f32_val(xrow[k]) : 0.f;
        }

        float m0 = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3])));
        float m1 = fmaxf(fmaxf(fabsf(vals[4]), fabsf(vals[5])), fmaxf(fabsf(vals[6]), fabsf(vals[7])));

        #pragma unroll
        for (int o = 16; o; o >>= 1) {
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
        }

        const float inv_s0 = m0 > 0.f ? (127.0f / m0) : 0.f;
        const float inv_s1 = m1 > 0.f ? (127.0f / m1) : 0.f;

        int8_t q[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int q_val = valid ? __float2int_rn(vals[i] * inv_s0) : 0;
            q[i] = (int8_t)max(-127, min(127, q_val));
            s_a[r8][i * 32 + lane] = q[i];
        }
        #pragma unroll
        for (int i = 4; i < 8; ++i) {
            int q_val = valid ? __float2int_rn(vals[i] * inv_s1) : 0;
            q[i] = (int8_t)max(-127, min(127, q_val));
            s_a[r8][i * 32 + lane] = q[i];
        }

        int s[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = (int)q[i];

        #pragma unroll
        for (int o = 16; o; o >>= 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s[i] += __shfl_xor_sync(0xffffffffu, s[i], o);
            }
        }

        if (valid) {
            if (lane < 8 && Asum != nullptr) {
                Asum[(size_t)row * (K/32) + (kb >> 5) + lane] = (int16_t)s[lane];
            }
            if (lane == 0) {
                Ascale[(size_t)row * KGA + (kb / GA)]     = __float2half(m0 > 0.f ? m0 / 127.0f : 1.0f);
            }
            if (lane == 1) {
                Ascale[(size_t)row * KGA + (kb / GA) + 1] = __float2half(m1 > 0.f ? m1 / 127.0f : 1.0f);
            }
        }

        __syncthreads();

        #pragma unroll
        for (int u_loc = 0; u_loc < 2; ++u_loc) {
            const int u      = r8 * 2 + u_loc;
            const int r_tile = lane >> 2;
            const int l4_idx = lane & 3;
            unsigned w = 0;
            #pragma unroll
            for (int e = 3; e >= 0; --e)
                w = (w << 8) | (unsigned)(uint8_t)s_a[r_tile][u*16 + l4_idx*4 + e];
            Af[((size_t)mt * (K/16) + (kb >> 4) + u) * 32 + lane] = w;
        }
        __syncthreads();
    }
}

// Быстрый путь для half-входа (K кратно 256, группа 128): warp на строку, uint4-загрузки, редукции по 16/4 потокам (см. LN+quant ниже).
template<int K>
__global__ __launch_bounds__(256)
static void wenc_quant_act_half_kernel(
        const half * __restrict__ X, uint32_t * __restrict__ Af, int16_t * __restrict__ Asum, __half * __restrict__ Ascale, int M,
        float * __restrict__ arow = nullptr)       // arow != nullptr: один масштаб на строку, Ascale не пишется
{
    static_assert(K % 256 == 0, "[Wispher-Custom] quant_act: K кратно 256");
    constexpr int NI = K / 256, KGA = K / 128;
    const int lane = threadIdx.x, r8 = threadIdx.y;
    const int row = blockIdx.x * 8 + r8, mt = blockIdx.x;
    if (row >= M) return;
    float y[NI][8], gm[NI];
    #pragma unroll
    for (int i = 0; i < NI; ++i) {
        const uint4 v = *reinterpret_cast<const uint4 *>(X + (size_t)row * K + i * 256 + lane * 8);
        const __half2 * h2 = reinterpret_cast<const __half2 *>(&v);
        float m = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(h2[e]); y[i][2 * e] = f.x; y[i][2 * e + 1] = f.y; m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y))); }
        gm[i] = m;
    }
    float mrow = 0.0f;
    if (arow) {
        #pragma unroll
        for (int i = 0; i < NI; ++i) mrow = fmaxf(mrow, gm[i]);
        #pragma unroll
        for (int o = 16; o; o >>= 1) mrow = fmaxf(mrow, __shfl_xor_sync(0xffffffffu, mrow, o));
        if (lane == 0) arow[row] = mrow > 0.f ? mrow / 127.0f : 1.0f;
    }
    #pragma unroll
    for (int i = 0; i < NI; ++i) {
        float m = gm[i];
        if (arow) m = mrow;
        else {
            #pragma unroll
            for (int o = 8; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        }
        const float inv_s = m > 0.f ? (127.0f / m) : 0.f;
        unsigned w[2] = {0u, 0u}; int ssum = 0;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int q = max(-127, min(127, __float2int_rn(y[i][e] * inv_s)));
            w[e >> 2] |= (unsigned)(uint8_t)(int8_t)q << (8 * (e & 3));
            ssum += q;
        }
        ssum += __shfl_xor_sync(0xffffffffu, ssum, 1);
        ssum += __shfl_xor_sync(0xffffffffu, ssum, 2);
        if (Asum != nullptr && (lane & 3) == 0) Asum[(size_t)row * (K / 32) + i * 8 + (lane >> 2)] = (int16_t)ssum;
        if (!arow && (lane & 15) == 0) Ascale[(size_t)row * KGA + i * 2 + (lane >> 4)] = __float2half(m > 0.f ? m / 127.0f : 1.0f);
        const int kc = i * 16 + (lane >> 1), l4 = (lane & 1) * 2;
        *reinterpret_cast<uint2 *>(Af + ((size_t)mt * (K / 16) + kc) * 32 + r8 * 4 + l4) = make_uint2(w[0], w[1]);
    }
}

template<typename T>
static inline cudaError_t wenc_quant_act_launch(
    const T * X, uint32_t * Af, int16_t * Asum, __half * Ascale,
    int M, int K, int GA, cudaStream_t stream)
{
    if (M <= 0 || K <= 0) return cudaSuccess;
    dim3 grid((M + 7) / 8);
    dim3 blk(32, 8);
    if constexpr (std::is_same<T, half>::value) {
        if (K == 1280 && GA == 128) {
            wenc_quant_act_half_kernel<1280><<<grid, blk, 0, stream>>>(X, Af, Asum, Ascale, M);
            return cudaGetLastError();
        }
    }
    wenc_quant_act_kernel<T><<<grid, blk, 0, stream>>>(X, Af, Asum, Ascale, M, K, GA);
    return cudaGetLastError();
}

// LayerNorm + динамическое квантование INT8 (группа 128) за один проход: warp = одна строка, вся строка (K/256 векторов uint4 на поток)
// лежит в регистрах — один прочитанный вектор x на элемент (раньше: три чтения 2-байтами), векторные gamma/beta, редукции групп по 16/4 потокам.
// Выход: Af (фрагментная раскладка mma, 8 байт на поток), Asum [row][K/32], Ascale [row][K/128]. Блок 32x8: 8 строк = один mt-тайл.
template<int K, int GA>
__global__ __launch_bounds__(256)
static void wenc_ln_quant_act_fused_kernel(
        const half   *__restrict__ X,
        half         *__restrict__ Y_out,
        uint32_t     *__restrict__ Af,
        int16_t      *__restrict__ Asum,
        __half       *__restrict__ Ascale,
        const void   *__restrict__ gamma_,
        const void   *__restrict__ beta_,
        int gamma_is_f16, float eps,
        int M, float * __restrict__ arow = nullptr)   // arow != nullptr: один масштаб на строку (arow[row] = max|y|/127), Ascale не пишется
{
    static_assert(K % 256 == 0 && GA == 128, "[Wispher-Custom] LN+quant: K кратно 256, группа 128");
    constexpr int NI = K / 256;
    const int lane = threadIdx.x, r8 = threadIdx.y;
    const int row  = blockIdx.x * 8 + r8;
    if (row >= M) return;                                  // барьеров нет, все редукции внутри варпа (строка целиком в одном варпе)
    const int mt   = blockIdx.x;
    constexpr int KGA = K / GA;

    const half * xr = X + (size_t)row * K;
    float xf[NI][8];
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < NI; ++i) {
        const uint4 v = *reinterpret_cast<const uint4 *>(xr + i * 256 + lane * 8);
        const __half2 * h2 = reinterpret_cast<const __half2 *>(&v);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 f = __half22float2(h2[e]);
            xf[i][2 * e] = f.x; xf[i][2 * e + 1] = f.y;
            s += f.x + f.y;
        }
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mu = s / (float)K;

    float s2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < NI; ++i)
        #pragma unroll
        for (int e = 0; e < 8; ++e) { const float d = xf[i][e] - mu; s2 += d * d; }
    #pragma unroll
    for (int o = 16; o; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    const float rvar = rsqrtf(s2 / (float)K + eps);

    float gm[NI];                                          // max|y| по 8 элементам потока для каждого вектора i
    const float * g  = (const float *)gamma_;
    const float * b  = (const float *)beta_;
    const half  * gh = (const half  *)gamma_;
    const half  * bh = (const half  *)beta_;

    #pragma unroll
    for (int i = 0; i < NI; ++i) {
        const int k0 = i * 256 + lane * 8;
        float gv[8], bv[8];
        if (!gamma_) { for (int e = 0; e < 8; ++e) gv[e] = 1.0f; }
        else if (gamma_is_f16) {
            const uint4 t = *reinterpret_cast<const uint4 *>(gh + k0); const __half2 * p = reinterpret_cast<const __half2 *>(&t);
            #pragma unroll
            for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(p[e]); gv[2 * e] = f.x; gv[2 * e + 1] = f.y; }
        } else {
            const float4 t0 = *reinterpret_cast<const float4 *>(g + k0), t1 = *reinterpret_cast<const float4 *>(g + k0 + 4);
            gv[0] = t0.x; gv[1] = t0.y; gv[2] = t0.z; gv[3] = t0.w; gv[4] = t1.x; gv[5] = t1.y; gv[6] = t1.z; gv[7] = t1.w;
        }
        if (!beta_) { for (int e = 0; e < 8; ++e) bv[e] = 0.0f; }
        else if (gamma_is_f16) {
            const uint4 t = *reinterpret_cast<const uint4 *>(bh + k0); const __half2 * p = reinterpret_cast<const __half2 *>(&t);
            #pragma unroll
            for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(p[e]); bv[2 * e] = f.x; bv[2 * e + 1] = f.y; }
        } else {
            const float4 t0 = *reinterpret_cast<const float4 *>(b + k0), t1 = *reinterpret_cast<const float4 *>(b + k0 + 4);
            bv[0] = t0.x; bv[1] = t0.y; bv[2] = t0.z; bv[3] = t0.w; bv[4] = t1.x; bv[5] = t1.y; bv[6] = t1.z; bv[7] = t1.w;
        }

        float m = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            xf[i][e] = __half2float(__float2half((xf[i][e] - mu) * rvar * gv[e] + bv[e]));   // xf -> y на месте
            m = fmaxf(m, fabsf(xf[i][e]));
        }
        if (Y_out) {
            uint4 t; __half2 * p = reinterpret_cast<__half2 *>(&t);
            #pragma unroll
            for (int e = 0; e < 4; ++e) p[e] = __floats2half2_rn(xf[i][2 * e], xf[i][2 * e + 1]);
            *reinterpret_cast<uint4 *>(Y_out + (size_t)row * K + k0) = t;
        }
        gm[i] = m;
    }
    float mrow = 0.0f;
    if (arow) {
        #pragma unroll
        for (int i = 0; i < NI; ++i) mrow = fmaxf(mrow, gm[i]);
        #pragma unroll
        for (int o = 16; o; o >>= 1) mrow = fmaxf(mrow, __shfl_xor_sync(0xffffffffu, mrow, o));
        if (lane == 0) arow[row] = mrow > 0.f ? mrow / 127.0f : 1.0f;
    }
    #pragma unroll
    for (int i = 0; i < NI; ++i) {
        float m = gm[i];
        if (arow) m = mrow;
        else {
            #pragma unroll
            for (int o = 8; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));   // группа 128 = 16 потоков
        }
        const float inv_s = m > 0.f ? (127.0f / m) : 0.f;
        unsigned w[2] = {0u, 0u}; int ssum = 0;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int q = max(-127, min(127, __float2int_rn(xf[i][e] * inv_s)));
            w[e >> 2] |= (unsigned)(uint8_t)(int8_t)q << (8 * (e & 3));
            ssum += q;
        }
        ssum += __shfl_xor_sync(0xffffffffu, ssum, 1);
        ssum += __shfl_xor_sync(0xffffffffu, ssum, 2);                                    // группа 32 = 4 потока
        if (Asum != nullptr && (lane & 3) == 0) Asum[(size_t)row * (K / 32) + i * 8 + (lane >> 2)] = (int16_t)ssum;
        if (!arow && (lane & 15) == 0) Ascale[(size_t)row * KGA + i * 2 + (lane >> 4)] = __float2half(m > 0.f ? m / 127.0f : 1.0f);
        const int kc = i * 16 + (lane >> 1), l4 = (lane & 1) * 2;
        *reinterpret_cast<uint2 *>(Af + ((size_t)mt * (K / 16) + kc) * 32 + r8 * 4 + l4) = make_uint2(w[0], w[1]);
    }
}

// [Wispher-Custom] ЭМУЛЯЦИЯ (качество): масштаб активаций на строку вместо группы 128. Переквантует уже готовые Af/Ascale:
// q' = rint(q * s_g / s_row), s_row = max_g s_g; затем все Ascale строки = s_row. Только для оценки точности (env WENC_ROWSCALE).
__global__ __launch_bounds__(128)
static void wenc_rowscale_emul_kernel(uint32_t * __restrict__ Af, __half * __restrict__ Ascale, int M, int K) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int KG = K / 128;
    float smax = 0.f;
    for (int g = 0; g < KG; ++g) smax = fmaxf(smax, __half2float(Ascale[(size_t)row * KG + g]));
    const int mt = row >> 3, r8 = row & 7;
    for (int kc = threadIdx.x; kc < K / 16; kc += blockDim.x) {
        const float ratio = __half2float(Ascale[(size_t)row * KG + kc / 8]) / smax;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t & word = Af[((size_t)mt * (K / 16) + kc) * 32 + r8 * 4 + w];
            uint32_t o = 0;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int q = (int8_t)(word >> (8 * b));
                const int q2 = max(-127, min(127, __float2int_rn(q * ratio)));
                o |= (uint32_t)(uint8_t)(int8_t)q2 << (8 * b);
            }
            word = o;
        }
    }
    __syncthreads();
    for (int g = threadIdx.x; g < KG; g += blockDim.x) Ascale[(size_t)row * KG + g] = __float2half(smax);
}
static inline int wenc_rowscale_mask() { static const int m = getenv("WENC_ROWSCALE") ? atoi(getenv("WENC_ROWSCALE")) : 0; return m; }
