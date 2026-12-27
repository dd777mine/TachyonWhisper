#pragma once
// [Wispher-Custom] whisper/encoder/enc_norm.cuh — LayerNorm: статистики строк и финальная нормализация
// Включается ТОЛЬКО из whisper-encoder.cu (единая единица трансляции: тот же код ядер, что и до разбиения).

// ---------------------------------------------------------------------------
//  3. LayerNorm row stats & apply
// ---------------------------------------------------------------------------
template<int K, int NT>
__global__ __launch_bounds__(NT)
void wenc_ln_stats_kernel(const half * __restrict__ x, float * __restrict__ rs)
{
    __shared__ float s_red[32];
    const int m   = blockIdx.x;
    const half * xr = x + (size_t)m * K;
    const int tid = threadIdx.x;

    constexpr int PER = K / NT;
    float v[PER];
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        v[i] = __half2float(xr[tid + i * NT]);
        s   += v[i];
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((tid & 31) == 0) s_red[tid >> 5] = s;
    __syncthreads();

    if (tid < 32) {
        float t = (tid < (NT / 32)) ? s_red[tid] : 0.0f;
        #pragma unroll
        for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (tid == 0) s_red[0] = t / (float)K;
    }
    __syncthreads();
    const float mu = s_red[0];

    float s2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        const float d = v[i] - mu;
        s2 += d * d;
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    if ((tid & 31) == 0) s_red[tid >> 5] = s2;
    __syncthreads();

    if (tid < 32) {
        float t = (tid < (NT / 32)) ? s_red[tid] : 0.0f;
        #pragma unroll
        for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (tid == 0) {
            rs[(size_t)m * 2]     = mu;
            rs[(size_t)m * 2 + 1] = t;
        }
    }
}


// ---------------------------------------------------------------------------
//  6. Final LayerNorm + Output conversion to FP32 [1280, 1500]
// ---------------------------------------------------------------------------
template<int K, int NT>
__global__ __launch_bounds__(NT)
void wenc_final_norm_kernel(
        const half  * __restrict__ x,
        const float * __restrict__ rs,
        const float * __restrict__ gamma,
        const float * __restrict__ beta,
        float       * __restrict__ out,
        int M, float eps)
{
    const int m   = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;

    const float mu   = rs[(size_t)m * 2];
    const float sum2 = rs[(size_t)m * 2 + 1];
    const float scale = 1.0f / sqrtf(sum2 / (float)K + eps);

    const half * xr = x + (size_t)m * K;

    constexpr int PER = K / NT;
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int k = tid + i * NT;
        const float xx = __half2float(xr[k]);
        const float gg = gamma ? gamma[k] : 1.0f;
        const float bb = beta  ? beta[k]  : 0.0f;
        float val = (xx - mu) * scale * gg + bb;
        // Output into wstate.embd_enc layout: [time=1500][channel=1280] => m * K + k
        out[(size_t)m * K + k] = val;
    }
}
