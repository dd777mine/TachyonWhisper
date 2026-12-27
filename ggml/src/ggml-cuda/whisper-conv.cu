// ggml/src/ggml-cuda/whisper-conv.cu
// Fast Fused Conv1D for Whisper Large-v3-Turbo on NVIDIA Turing (sm_75+)
// Architecture: Tensor Cores mma.m16n8k8 (Turing) / m16n8k16 (Ampere+) + ldmatrix
// Direct activation fusion: Conv1 -> GELU -> FP16 SMEM/DRAM -> Conv2 (stride 2) -> GELU -> Output

#include "whisper-conv.cuh"
#include "whisper/common/ptx_sm75.cuh"
#include "whisper/common/math.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <algorithm>

#define WC_BM       128
#define WC_BN       128
#define WC_BK        32
#define WC_NTHREADS 256
#define WC_WARPS_M   4
#define WC_WARPS_N   2
#define WC_WARP_M  (WC_BM / WC_WARPS_M)   // 32
#define WC_WARP_N  (WC_BN / WC_WARPS_N)   // 64
#define WC_MI      (WC_WARP_M / 16)       // 2
#define WC_NI      (WC_WARP_N / 8)        // 8

#define WC_SA_ROW  (WC_BK + 8)            // 40 halves = 80 B (skewed to eliminate bank conflicts)
#define WC_SB_ROW  (WC_BN + 8)            // 136 halves = 272 B

__device__ __forceinline__ void wc_mma_m16n8k16(float (&d)[4],
                                                const uint32_t (&a)[4],
                                                const uint32_t (&b)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#endif
}

template <typename T> struct WCLoad;
template <> struct WCLoad<float> {
    static __device__ __forceinline__ float get(const float * p) { return *p; }
};
template <> struct WCLoad<__half> {
    static __device__ __forceinline__ float get(const __half * p) { return __half2float(*p); }
};

template <typename T> struct WCStore;
template <> struct WCStore<float> {
    static __device__ __forceinline__ void x1(float * p, float v) { *p = v; }
    static __device__ __forceinline__ void x2(float * p, float a, float b) {
        *reinterpret_cast<float2 *>(p) = make_float2(a, b);
    }
};
template <> struct WCStore<__half> {
    static __device__ __forceinline__ void x1(__half * p, float v) { *p = __float2half_rn(v); }
    static __device__ __forceinline__ void x2(__half * p, float a, float b) {
        *reinterpret_cast<__half2 *>(p) = __floats2half2_rn(a, b);
    }
};

// TMAJOR: выход время-мажор [окно][T_OUT][C_OUT] (вход conv2 на W4A4), иначе канал-мажор [окно][C_OUT][T_OUT]
template <int C_OUT, int C_IN, int T_IN, int T_STRIDE, int T_OUT, typename XT, typename YT, bool TMAJOR = false>
static __global__ __launch_bounds__(WC_NTHREADS, 1)
void whisper_conv1d_gelu_kernel(
        const void * __restrict__ x_all,
        const __half * __restrict__ w_all,
        const float  * __restrict__ bias,
        void       * __restrict__ y_all,
        int n_batch)
{
    constexpr int KTOT  = 3 * C_IN;
    constexpr int NUM_N = (T_OUT + WC_BN - 1) / WC_BN;
    constexpr int NUM_M = C_OUT / WC_BM;

    __shared__ __half sA[2][WC_BM * WC_SA_ROW];
    __shared__ __half sB[2][WC_BK * WC_SB_ROW];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_m = warp / WC_WARPS_N;
    const int warp_n = warp % WC_WARPS_N;

    int m0, n0;
    {
        constexpr int GROUP_M = 8;
        const int per_group = GROUP_M * NUM_N;
        const int pid = blockIdx.y * NUM_N + blockIdx.x;
        const int g   = pid / per_group;
        const int rem = pid - g * per_group;
        const int first_m = g * GROUP_M;
        const int gm = (NUM_M - first_m) < GROUP_M ? (NUM_M - first_m) : GROUP_M;
        m0 = (first_m + rem % gm) * WC_BM;
        n0 = (rem / gm) * WC_BN;
    }
    const int bb = blockIdx.z;

    const XT      * xb  = (const XT *) x_all + (size_t) bb * C_IN * T_IN;
    const __half  * wbase = w_all + (size_t) m0 * KTOT;
    YT            * yb  = (YT *) y_all + (size_t) bb * C_OUT * T_OUT;

    auto load_A = [&](int stage, int ks) {
        const int kk = ks * WC_BK;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int q  = tid + i * WC_NTHREADS;
            const int ol = q >> 2;
            const int c  = q & 3;
            const __half * src = wbase + (size_t) ol * KTOT + kk + c * 8;
            __half * dst = sA[stage] + ol * WC_SA_ROW + c * 8;
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
        }
    };

    auto fill_B = [&](int stage, int ks) {
        const int kk  = ks * WC_BK;
        const int clo = kk / 3;
        const int chi = (kk + WC_BK - 1) / 3;

        const int n    = tid & (WC_BN - 1);
        const int cgrp = tid >> 7;
        const int t    = n0 + n;
        const bool tv  = (t < T_OUT);
        const int  ts  = tv ? (t * T_STRIDE) : 0;

        __half * sb = sB[stage];

        for (int c = clo + cgrp; c <= chi; c += 2) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
            if (tv) {
                const XT * p = xb + (size_t) c * T_IN;
                if (ts - 1 >= 0)     v0 = WCLoad<XT>::get(p + ts - 1);
                if (ts      < T_IN)  v1 = WCLoad<XT>::get(p + ts);
                if (ts + 1  < T_IN)  v2 = WCLoad<XT>::get(p + ts + 1);
            }
            const int kl = 3 * c - kk;
            if (kl     >= 0 && kl     < WC_BK) sb[kl     * WC_SB_ROW + n] = __float2half_rn(v0);
            if (kl + 1 >= 0 && kl + 1 < WC_BK) sb[(kl+1) * WC_SB_ROW + n] = __float2half_rn(v1);
            if (kl + 2 >= 0 && kl + 2 < WC_BK) sb[(kl+2) * WC_SB_ROW + n] = __float2half_rn(v2);
        }
    };

    float acc[WC_MI][WC_NI][4];
#pragma unroll
    for (int i = 0; i < WC_MI; ++i)
#pragma unroll
        for (int j = 0; j < WC_NI; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[i][j][k] = 0.0f;

    // Prologue: fill stage 0
    load_A(0, 0);
    fill_B(0, 0);
    __syncthreads();

    constexpr int NKS = KTOT / WC_BK;
    for (int ks = 0; ks < NKS; ++ks) {
        const int cur = ks & 1;
        const int nxt = 1 - cur;

        // Prefetch next stage while computing current
        if (ks + 1 < NKS) {
            load_A(nxt, ks + 1);
            fill_B(nxt, ks + 1);
        }

#pragma unroll
        for (int ks2 = 0; ks2 < WC_BK / 16; ++ks2) {
            uint32_t afrag[WC_MI][4];
#pragma unroll
            for (int mi = 0; mi < WC_MI; ++mi) {
                const int ol = warp_m * WC_WARP_M + mi * 16 + (lane & 15);
                const int cs = lane >> 4;
                const __half * p = sA[cur] + ol * WC_SA_ROW + ks2 * 16 + cs * 8;
                wenc_ldmatrix_x4(afrag[mi], wenc_sptr(p));
            }

            uint32_t bfrag[WC_NI][2];
#pragma unroll
            for (int q = 0; q < WC_NI / 2; ++q) {
                const int krow = ks2 * 16 + (lane & 7) + 8 * ((lane >> 4) & 1);
                const int noff = 8 * ((lane >> 3) & 1);
                const __half * p = sB[cur] + krow * WC_SB_ROW
                                 + warp_n * WC_WARP_N + q * 16 + noff;
                uint32_t r[4];
                wenc_ldmatrix_x4_trans(r, wenc_sptr(p));
                bfrag[2 * q    ][0] = r[0]; bfrag[2 * q    ][1] = r[2];
                bfrag[2 * q + 1][0] = r[1]; bfrag[2 * q + 1][1] = r[3];
            }

#pragma unroll
            for (int mi = 0; mi < WC_MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < WC_NI; ++ni)
                    wc_mma_m16n8k16(acc[mi][ni], afrag[mi], bfrag[ni]);
        }

        __syncthreads();
    }

    // Epilogue: +bias, GELU, store
    const int g  = lane >> 2;
    const int t2 = lane & 3;

#pragma unroll
    for (int mi = 0; mi < WC_MI; ++mi) {
#pragma unroll
        for (int ni = 0; ni < WC_NI; ++ni) {
            const int o_lo = m0 + warp_m * WC_WARP_M + mi * 16 + g;
            const int o_hi = o_lo + 8;
            const int n_lo = n0 + warp_n * WC_WARP_N + ni * 8 + t2 * 2;

            const float b0 = bias[o_lo];
            const float b1 = bias[o_hi];

            const float v0 = wenc_gelu(acc[mi][ni][0] + b0);
            const float v1 = wenc_gelu(acc[mi][ni][1] + b0);
            const float v2 = wenc_gelu(acc[mi][ni][2] + b1);
            const float v3 = wenc_gelu(acc[mi][ni][3] + b1);

            if (TMAJOR) {
                if (n_lo < T_OUT) {
                    WCStore<YT>::x1(yb + (size_t) n_lo * C_OUT + o_lo, v0);
                    WCStore<YT>::x1(yb + (size_t) n_lo * C_OUT + o_hi, v2);
                }
                if (n_lo + 1 < T_OUT) {
                    WCStore<YT>::x1(yb + (size_t) (n_lo + 1) * C_OUT + o_lo, v1);
                    WCStore<YT>::x1(yb + (size_t) (n_lo + 1) * C_OUT + o_hi, v3);
                }
                continue;
            }
            if (n_lo < T_OUT) {
                YT * p = yb + (size_t) o_lo * T_OUT + n_lo;
                if (n_lo + 1 < T_OUT) WCStore<YT>::x2(p, v0, v1);
                else                  WCStore<YT>::x1(p, v0);
            }
            if (n_lo < T_OUT) {
                YT * p = yb + (size_t) o_hi * T_OUT + n_lo;
                if (n_lo + 1 < T_OUT) WCStore<YT>::x2(p, v2, v3);
                else                  WCStore<YT>::x1(p, v2);
            }
        }
    }
}

#include "ggml-backend.h"

// Global persistent scratch buffers
static float *  g_d_mel_scratch = nullptr;
static __half * g_d_h1_scratch  = nullptr;
static float *  g_h_mel_pinned  = nullptr;
static size_t   g_pinned_bytes   = 0;

extern "C" {

// [Wispher-Custom] conv2 на W4A4 — в whisper-encoder.cu (enc_w4a4_conv.cuh)
bool whisper_cuda_conv2_w4a4_ready(const float * d_out);
bool whisper_cuda_conv2_w4a4(const void * h1, int B, void * stream);
void whisper_cuda_dump_mel(const float * d_mel, int B, void * stream);   // дамп для дообучения квантования (WENC_DUMP)

GGML_BACKEND_API bool whisper_cuda_conv1d_supported(void) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
    return (prop.major * 10 + prop.minor) >= 75;
}

GGML_BACKEND_API float * whisper_cuda_conv1d_mel_staging(size_t bytes) {
    if (g_h_mel_pinned && g_pinned_bytes >= bytes) {
        return g_h_mel_pinned;
    }
    if (g_h_mel_pinned) {
        cudaFreeHost(g_h_mel_pinned);
        g_h_mel_pinned = nullptr;
    }
    if (cudaMallocHost((void **)&g_h_mel_pinned, bytes) == cudaSuccess) {
        g_pinned_bytes = bytes;
        return g_h_mel_pinned;
    }
    return nullptr;
}

static size_t   g_mel_scratch_cap = 0;
static size_t   g_h1_scratch_cap  = 0;

// [Wispher-Custom] окна mel из device-mel: [окно b][128][3000] = mel[j][offs[b] + t] (за n_len — нули)
struct wc_mel_offs { int o[128]; };
static struct { bool on; const float * d_mel; int n_len; wc_mel_offs offs; } s_devmel = {};

__global__ void whisper_mel_window_gather_kernel(const float * __restrict__ mel, int n_len, wc_mel_offs offs, float * __restrict__ dst) {
    const int j = blockIdx.x, b = blockIdx.y, o = offs.o[b];
    const float * src = mel + (size_t)j * n_len;
    float * d = dst + ((size_t)b * 128 + j) * 3000;
    for (int t = threadIdx.x; t < 3000; t += blockDim.x) {
        const int i = o + t;
        d[t] = (i >= 0 && i < n_len) ? src[i] : 0.0f;
    }
}

GGML_BACKEND_API void whisper_cuda_conv1d_free_scratch(void) {
    if (g_d_mel_scratch) { cudaFree(g_d_mel_scratch); g_d_mel_scratch = nullptr; g_mel_scratch_cap = 0; }
    if (g_d_h1_scratch)  { cudaFree(g_d_h1_scratch);  g_d_h1_scratch  = nullptr; g_h1_scratch_cap  = 0; }
    if (g_h_mel_pinned)  { cudaFreeHost(g_h_mel_pinned); g_h_mel_pinned = nullptr; g_pinned_bytes = 0; }
}

GGML_BACKEND_API bool whisper_cuda_conv1d_fused(
        const float * h_mel,
        const void  * d_w1,
        const float * d_b1,
        const void  * d_w2,
        const float * d_b2,
        float       * d_out,
        int           n_ctx,
        int           B,
        void        * stream_in);

GGML_BACKEND_API bool whisper_cuda_conv1d_fused_dev(
        const float * d_mel,
        int           n_len,
        const int   * offs,
        const void  * d_w1,
        const float * d_b1,
        const void  * d_w2,
        const float * d_b2,
        float       * d_out,
        int           n_ctx,
        int           B,
        void        * stream_in)
{
    if (!d_mel || !offs || B <= 0 || B > 128 || n_len <= 0) return false;
    s_devmel.on = true;
    s_devmel.d_mel = d_mel;
    s_devmel.n_len = n_len;
    for (int b = 0; b < B; ++b) s_devmel.offs.o[b] = offs[b];
    const bool ok = whisper_cuda_conv1d_fused(d_mel, d_w1, d_b1, d_w2, d_b2, d_out, n_ctx, B, stream_in);
    s_devmel.on = false;
    return ok;
}

GGML_BACKEND_API bool whisper_cuda_conv1d_fused(
        const float * h_mel,
        const void  * d_w1,
        const float * d_b1,
        const void  * d_w2,
        const float * d_b2,
        float       * d_out,
        int           n_ctx,
        int           B,
        void        * stream_in)
{
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_in);
    if (n_ctx != WHISPER_CONV_NCTX) return false;
    const bool devmel = s_devmel.on;   // [Wispher-Custom] вызов из whisper_cuda_conv1d_fused_dev
    s_devmel.on = false;
    if (B <= 0 || !h_mel || !d_w1 || !d_b1 || !d_w2 || !d_b2 || !d_out) return false;

    constexpr int TIN   = 3000;
    constexpr int TOUT  = 1500;
    constexpr int C_IN  = 128;
    constexpr int C_OUT = 1280;

    const size_t req_B  = (size_t) std::max(B, 8);
    const size_t sz_mel = req_B * C_IN * TIN * sizeof(float);
    const size_t sz_h1  = req_B * C_OUT * TIN * sizeof(__half);

    if (g_mel_scratch_cap < sz_mel) {
        if (g_d_mel_scratch) cudaFree(g_d_mel_scratch);
        if (cudaMalloc((void **)&g_d_mel_scratch, sz_mel) != cudaSuccess) {
            g_d_mel_scratch = nullptr; g_mel_scratch_cap = 0; return false;
        }
        g_mel_scratch_cap = sz_mel;
    }

    if (g_h1_scratch_cap < sz_h1) {
        if (g_d_h1_scratch) cudaFree(g_d_h1_scratch);
        if (cudaMalloc((void **)&g_d_h1_scratch, sz_h1) != cudaSuccess) {
            g_d_h1_scratch = nullptr; g_h1_scratch_cap = 0; return false;
        }
        g_h1_scratch_cap = sz_h1;
    }

    const __half * w1_half = reinterpret_cast<const __half *>(d_w1);
    const __half * w2_half = reinterpret_cast<const __half *>(d_w2);

    if (devmel) {   // окна собираются из mel на GPU — без хостовой сборки и выгрузки
        whisper_mel_window_gather_kernel<<<dim3(C_IN, B), 256, 0, stream>>>(s_devmel.d_mel, s_devmel.n_len, s_devmel.offs, g_d_mel_scratch);
    } else {
        // Одиночный асинхронный DMA-трансфер всех B чанков
        cudaMemcpyAsync(g_d_mel_scratch, h_mel, (size_t) B * C_IN * TIN * sizeof(float),
                        cudaMemcpyHostToDevice, stream);
    }
    whisper_cuda_dump_mel(g_d_mel_scratch, B, stream);   // [Wispher-Custom] WENC_DUMP (без него — выход сразу)

    // Батчевый запуск обоих слоёв свёртки сразу на все B чанков через blockIdx.z
    dim3 g1((TIN  + WC_BN - 1) / WC_BN, C_OUT / WC_BM, B);  // 24 x 10 x B
    dim3 g2((TOUT + WC_BN - 1) / WC_BN, C_OUT / WC_BM, B);  // 12 x 10 x B

    if (whisper_cuda_conv2_w4a4_ready(d_out)) {   // conv1 время-мажор -> conv2 на W4A4 прямо в поток остатка энкодера
        whisper_conv1d_gelu_kernel<C_OUT, C_IN, TIN, 1, TIN, float, __half, true>
            <<<g1, WC_NTHREADS, 0, stream>>>(g_d_mel_scratch, w1_half, d_b1, g_d_h1_scratch, B);
        if (whisper_cuda_conv2_w4a4(g_d_h1_scratch, B, stream)) return (cudaGetLastError() == cudaSuccess);
        fprintf(stderr, "[Wispher-Custom] conv2 W4A4: ошибка запуска — повтор по fp16-пути\n");
    }

    whisper_conv1d_gelu_kernel<C_OUT, C_IN, TIN, 1, TIN, float, __half>
        <<<g1, WC_NTHREADS, 0, stream>>>(g_d_mel_scratch, w1_half, d_b1, g_d_h1_scratch, B);

    whisper_conv1d_gelu_kernel<C_OUT, C_OUT, TIN, 2, TOUT, __half, float>
        <<<g2, WC_NTHREADS, 0, stream>>>(g_d_h1_scratch, w2_half, d_b2, d_out, B);

    return (cudaGetLastError() == cudaSuccess);
}

} // extern "C"
