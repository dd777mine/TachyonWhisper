#include "whisper-mel.cuh"
#include "whisper/common/pinned_pipe.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <algorithm>

#define WHISPER_N_FFT_CONST 400
#define WHISPER_N_BINS_CONST 201

__constant__ float c_mel_hann[WHISPER_N_FFT_CONST];

__device__ inline float mel_get_sample_clamped(const float * __restrict__ samples, int64_t n_samples, int64_t idx) {
    if (idx < 0) {
        int64_t ref = -idx;
        return (ref < n_samples) ? samples[ref] : 0.0f;
    } else if (idx < n_samples) {
        return samples[idx];
    } else {
        return 0.0f;
    }
}

// [Wispher-Custom] Мел: DFT 400 точек через таблицу твиддл-факторов в SMEM (вместо __sincosf на каждый
// отсчёт: MUFU и неточный аргумент до ~1e6 рад). Блок = 16 кадров: каждый твиддл и каждый коэффициент
// фильтра используются для всех 16 кадров (регистровый блок 16). Фильтры читаются транспонированными
// (filtT[k*n_mel+m]) — коалесцированно. Таблица считается sincospif (точно).
#define MEL_FPB 16
#define MEL_PST 20   // шаг строки s_P (float): 16 кадров + 4, LDS.128/STS.128 без конфликтов

__global__ void whisper_mel_transpose_filters_kernel(const float * __restrict__ in, float * __restrict__ out, int n_mel, int n_fft) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_mel * n_fft) return;
    const int m = i / n_fft, k = i % n_fft;
    out[k * n_mel + m] = in[i];
}

__global__ void __launch_bounds__(256) whisper_mel_kernel(
    const float * __restrict__ d_samples,
    int64_t                    n_samples,
    const float * __restrict__ d_filtT,
    float       * __restrict__ d_mel_out,
    int                        n_len,
    int                        n_mel,
    int                        frame_size,
    int                        frame_step,
    int                        n_fft)
{
    const int tid = threadIdx.x;
    const int f0  = blockIdx.x * MEL_FPB;

    __shared__ float2 s_tw[WHISPER_N_FFT_CONST];                         // (cos, sin) угла 2*pi*i/400
    __shared__ __align__(16) float s_x[WHISPER_N_FFT_CONST * MEL_FPB];   // [j][f]
    __shared__ __align__(16) float s_P[WHISPER_N_BINS_CONST * MEL_PST];  // [k][f]
    __shared__ uint32_t s_valid;

    for (int i = tid; i < WHISPER_N_FFT_CONST; i += blockDim.x) {
        float sn, cs;
        sincospif((float)i / 200.0f, &sn, &cs);
        s_tw[i] = make_float2(cs, sn);
    }
    if (tid == 0) s_valid = 0;
    __syncthreads();
    {
        const int f = tid & (MEL_FPB - 1);
        const int fi = f0 + f;
        const int64_t fs = (int64_t)fi * frame_step - (frame_size / 2);
        const bool v = fi < n_len && fs < n_samples;
        if (tid < MEL_FPB && v) atomicOr(&s_valid, 1u << f);
        for (int j = tid >> 4; j < WHISPER_N_FFT_CONST; j += blockDim.x / MEL_FPB) {
            s_x[j * MEL_FPB + f] = v ? mel_get_sample_clamped(d_samples, n_samples, fs + j) * c_mel_hann[j] : 0.0f;
        }
    }
    __syncthreads();

    if (tid < n_fft) {
        const int k = tid;
        float re[MEL_FPB], im[MEL_FPB];
        #pragma unroll
        for (int f = 0; f < MEL_FPB; ++f) { re[f] = 0.0f; im[f] = 0.0f; }
        int idx = 0;
        #pragma unroll 2
        for (int j = 0; j < WHISPER_N_FFT_CONST; ++j) {
            const float2 t = s_tw[idx];
            const float4 * xp = reinterpret_cast<const float4 *>(&s_x[j * MEL_FPB]);
            #pragma unroll
            for (int q = 0; q < MEL_FPB / 4; ++q) {
                const float4 x = xp[q];
                re[4*q+0] = fmaf(x.x, t.x, re[4*q+0]); im[4*q+0] = fmaf(-x.x, t.y, im[4*q+0]);
                re[4*q+1] = fmaf(x.y, t.x, re[4*q+1]); im[4*q+1] = fmaf(-x.y, t.y, im[4*q+1]);
                re[4*q+2] = fmaf(x.z, t.x, re[4*q+2]); im[4*q+2] = fmaf(-x.z, t.y, im[4*q+2]);
                re[4*q+3] = fmaf(x.w, t.x, re[4*q+3]); im[4*q+3] = fmaf(-x.w, t.y, im[4*q+3]);
            }
            idx += k; if (idx >= WHISPER_N_FFT_CONST) idx -= WHISPER_N_FFT_CONST;
        }
        float4 * pp = reinterpret_cast<float4 *>(&s_P[k * MEL_PST]);
        #pragma unroll
        for (int q = 0; q < MEL_FPB / 4; ++q) {
            pp[q] = make_float4(re[4*q+0]*re[4*q+0] + im[4*q+0]*im[4*q+0], re[4*q+1]*re[4*q+1] + im[4*q+1]*im[4*q+1],
                                re[4*q+2]*re[4*q+2] + im[4*q+2]*im[4*q+2], re[4*q+3]*re[4*q+3] + im[4*q+3]*im[4*q+3]);
        }
    }
    __syncthreads();

    if (tid < n_mel) {
        const int m = tid;
        float sum[MEL_FPB];
        #pragma unroll
        for (int f = 0; f < MEL_FPB; ++f) sum[f] = 0.0f;
        #pragma unroll 2
        for (int k = 0; k < n_fft; ++k) {
            const float w = d_filtT[k * n_mel + m];
            const float4 * pp = reinterpret_cast<const float4 *>(&s_P[k * MEL_PST]);
            #pragma unroll
            for (int q = 0; q < MEL_FPB / 4; ++q) {
                const float4 P = pp[q];
                sum[4*q+0] = fmaf(P.x, w, sum[4*q+0]); sum[4*q+1] = fmaf(P.y, w, sum[4*q+1]);
                sum[4*q+2] = fmaf(P.z, w, sum[4*q+2]); sum[4*q+3] = fmaf(P.w, w, sum[4*q+3]);
            }
        }
        const uint32_t vmask = s_valid;
        #pragma unroll
        for (int f = 0; f < MEL_FPB; ++f) {
            const int fi = f0 + f;
            if (fi < n_len) d_mel_out[m * n_len + fi] = ((vmask >> f) & 1u) ? log10f(fmaxf(sum[f], 1e-10f)) : -10.0f;
        }
    }
}

#include "whisper/mel/mel_fft.cuh"   // [Wispher-Custom] БПФ 20x20 + разреженный банк фильтров

__global__ void whisper_mel_find_max_kernel(const float * __restrict__ mel, int total_elements, float * __restrict__ d_max) {
    __shared__ float s_max[256];
    const int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    float m = -1e30f;

    while (idx < total_elements) {
        m = fmaxf(m, mel[idx]);
        idx += gridDim.x * blockDim.x;
    }
    s_max[tid] = m;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_max[tid] = fmaxf(s_max[tid], s_max[tid + s]);
        __syncthreads();
    }
    if (tid == 0) {
        int * d_max_i = (int *)d_max;
        int old = *d_max_i, assumed;
        do {
            assumed = old;
            if (__int_as_float(assumed) >= s_max[0]) break;
            old = atomicCAS(d_max_i, assumed, __float_as_int(s_max[0]));
        } while (assumed != old);
    }
}

__global__ void whisper_mel_norm_kernel(float * __restrict__ mel, int total_elements, const float * __restrict__ d_max) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    const float mmax = *d_max - 8.0f;
    float val = mel[idx];
    if (val < mmax) val = mmax;
    mel[idx] = (val + 4.0f) * 0.25f;
}

// [Wispher-Custom] опыт WHISPER_MEL_JITTER=<зерно>: +-1e-6 к каждому значению (хэш индекса)
__global__ void whisper_mel_jitter_kernel(float * __restrict__ mel, int n, unsigned int seed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int h = (unsigned int)i * 2654435761u ^ seed * 0x9E3779B9u;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12;
    mel[i] += ((int)(h % 3u) - 1) * 1e-6f;
}

// [Wispher-Custom] WHISPER_MEL_PROF=1: время шагов mel (с синхронизацией очереди после каждого)
struct wmel_prof {
    bool on; cudaStream_t st; std::chrono::steady_clock::time_point t;
    explicit wmel_prof(cudaStream_t s) : on(getenv("WHISPER_MEL_PROF") != nullptr), st(s), t(std::chrono::steady_clock::now()) {}
    void operator()(const char * w) {
        if (!on) return;
        cudaStreamSynchronize(st);
        const auto n = std::chrono::steady_clock::now();
        fprintf(stderr, "[Wispher-Custom] mel-шаг %-22s %7.2f мс\n", w, std::chrono::duration<double, std::milli>(n - t).count());
        t = n;
    }
};

// Persistent GPU staging buffers
static float * s_d_samples    = nullptr;
static size_t  s_d_samples_cap = 0;

static float * s_d_filters    = nullptr;   // транспонированные [n_fft][n_mel]
static float * s_d_filters_raw = nullptr;
static size_t  s_d_filters_cap = 0;
static const float * s_last_filters_ptr = nullptr;

static float * s_d_mel_out    = nullptr;
static size_t  s_d_mel_cap     = 0;

static float * s_d_max        = nullptr;
static bool    s_hann_copied   = false;
static int2  * s_d_lohi       = nullptr;   // [Wispher-Custom] диапазоны ненулевых коэффициентов фильтров (БПФ-путь)
static int     s_lohi_cap     = 0;

// [Wispher-Custom] отсчёты уже собраны на GPU (whisper_cuda_mel_stage_gather) для compute с n_samples == s_staged_n
static int     s_staged_n      = -1;
static int   * s_d_seg         = nullptr;
static size_t  s_d_seg_cap     = 0;

// [Wispher-Custom] ранний mel (whisper_cuda_mel_precompute): s_d_mel_out уже содержит mel для этих аргументов
static std::vector<int> s_pre_seg;
static int     s_pre_n = -1, s_pre_len = -1;
static const float * s_pre_filters = nullptr;
static bool    s_pre_hit = false;   // stage_gather совпал с ранним — compute отдаёт готовый результат
static cudaStream_t s_pre_st = nullptr;
// виртуальная сборка для ближайшего compute (ранний mel): отсчёты читаются из копии аудио VAD по таблице сегментов
static const float * s_map_src = nullptr;
static int s_map_nseg = 0;

// блок = сегмент: dst[d .. d+len) = src[a .. a+len)
__global__ void whisper_mel_gather_kernel(const float * __restrict__ src, const int * __restrict__ seg, float * __restrict__ dst) {
    const int a = seg[3 * blockIdx.x], len = seg[3 * blockIdx.x + 1], d = seg[3 * blockIdx.x + 2];
    for (int i = threadIdx.x; i < len; i += blockDim.x) dst[(size_t)d + i] = src[(size_t)a + i];
}

extern "C" void whisper_cuda_mel_free_scratch(void) {
    s_staged_n = -1;
    s_pre_n = -1; s_pre_hit = false; s_pre_seg.clear();
    if (s_d_seg) { cudaFree(s_d_seg); s_d_seg = nullptr; s_d_seg_cap = 0; }
    if (s_d_samples) { cudaFree(s_d_samples); s_d_samples = nullptr; s_d_samples_cap = 0; }
    if (s_d_filters_raw) { cudaFree(s_d_filters_raw); s_d_filters_raw = nullptr; }
    if (s_d_filters) { cudaFree(s_d_filters); s_d_filters = nullptr; s_d_filters_cap = 0; s_last_filters_ptr = nullptr; }
    if (s_d_mel_out) { cudaFree(s_d_mel_out); s_d_mel_out = nullptr; s_d_mel_cap = 0; }
    if (s_d_max)     { cudaFree(s_d_max);     s_d_max = nullptr; }
    if (s_d_lohi)    { cudaFree(s_d_lohi);    s_d_lohi = nullptr; s_lohi_cap = 0; }
    s_hann_copied = false;
}

// [Wispher-Custom] заранее выделить буферы отсчётов и выхода mel под n_samples (с запасом на паддинг) — зовётся из фонового
// потока, пока грузится модель: cudaMalloc сотен МБ на WDDM стоит ~0.1–0.2 с. Только если VRAM хватает с запасом 3.5 ГБ.
extern "C" void whisper_cuda_mel_reserve(size_t n_samples) {
    const size_t n_pad = n_samples + (size_t)WHISPER_N_FFT_CONST + 16000 * 30;
    const size_t smp_b = (n_pad * sizeof(float) + 16*1024*1024 - 1) & ~(size_t)(16*1024*1024 - 1);
    const size_t mel_b = ((size_t)128 * (n_pad / 160 + 1) * sizeof(float) + 16*1024*1024 - 1) & ~(size_t)(16*1024*1024 - 1);
    // буфер отсчётов не резервируется: ранний mel читает аудио VAD напрямую (виртуальная сборка), запасной путь выделит сам
    (void)smp_b;
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess || fr < mel_b + ((size_t)3584 << 20)) return;
    if (mel_b > s_d_mel_cap) {
        if (s_d_mel_out) cudaFree(s_d_mel_out);
        s_d_mel_out = nullptr; s_d_mel_cap = 0;
        if (cudaMalloc(&s_d_mel_out, mel_b) == cudaSuccess) {
            s_d_mel_cap = mel_b;
            // прогрев: первое касание выделения на WDDM (подкачка ~45 мс на 685 МБ) — здесь, в фоне, а не в ядре mel
            cudaStream_t st = wpp_take_stream();
            if (st) { cudaMemsetAsync(s_d_mel_out, 0, mel_b, st); cudaStreamSynchronize(st); wpp_give_stream(st); }
        }
    }
}

extern "C" const float * whisper_cuda_mel_device(void) { return s_d_mel_out; }

extern "C" bool whisper_cuda_mel_download(float * dst, size_t n_floats) {
    if (!s_d_mel_out || !dst || n_floats * sizeof(float) > s_d_mel_cap) return false;
    return cudaMemcpy(dst, s_d_mel_out, n_floats * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

extern "C" bool whisper_cuda_mel_staged(int n_samples) { return s_staged_n >= 0 && s_staged_n == n_samples; }

extern "C" bool whisper_cuda_mel_stage_gather(const float * d_src, const int * seg, int n_seg, int n_out, void * stream_ptr) {
    s_staged_n = -1;
    s_pre_hit = false;
    if (s_pre_n >= 0 && s_pre_n == n_out && seg && n_seg >= 0 && s_pre_seg.size() == (size_t)n_seg * 3 &&
        (n_seg == 0 || memcmp(s_pre_seg.data(), seg, (size_t)n_seg * 3 * sizeof(int)) == 0)) {
        s_pre_hit = true;    // тот же набор сегментов — отсчёты не нужны, mel уже готов
        s_staged_n = n_out;
        return true;
    }
    s_pre_n = -1; s_pre_seg.clear();   // ранний mel не подошёл — буфер выхода будет перезаписан
    if (!d_src || !seg || n_seg < 0 || n_out <= 0) return false;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    wmel_prof pm(stream);
    const size_t req = (size_t)n_out * sizeof(float);
    if (req > s_d_samples_cap) {
        if (s_d_samples) cudaFree(s_d_samples);
        s_d_samples = nullptr; s_d_samples_cap = 0;
        const size_t cap = (req + 16*1024*1024 - 1) & ~(size_t)(16*1024*1024 - 1);
        if (cudaMalloc(&s_d_samples, cap) != cudaSuccess) return false;
        s_d_samples_cap = cap;
    }
    const size_t seg_b = (size_t)std::max(n_seg, 1) * 3 * sizeof(int);
    if (seg_b > s_d_seg_cap) {
        if (s_d_seg) cudaFree(s_d_seg);
        s_d_seg = nullptr; s_d_seg_cap = 0;
        if (cudaMalloc(&s_d_seg, seg_b) != cudaSuccess) return false;
        s_d_seg_cap = seg_b;
    }
    pm("сборка: выделения");
    if (cudaMemsetAsync(s_d_samples, 0, req, stream) != cudaSuccess) return false;
    pm("сборка: memset");
    if (n_seg > 0) {
        if (cudaMemcpyAsync(s_d_seg, seg, (size_t)n_seg * 3 * sizeof(int), cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
        pm("сборка: копия сегментов");
        whisper_mel_gather_kernel<<<n_seg, 256, 0, stream>>>(d_src, s_d_seg, s_d_samples);
        pm("сборка: ядро");
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    s_staged_n = n_out;
    return true;
}

extern "C" bool whisper_cuda_mel_compute(
    const float * samples,
    int           n_samples,
    const float * hann_window,
    const float * filters_data,
    int           n_mel,
    int           n_fft,
    int           frame_size,
    int           frame_step,
    float       * out_mel,
    int           n_len,
    void        * stream_ptr)
{
    const bool keep_dev = out_mel == nullptr;   // [Wispher-Custom] mel остаётся на GPU
    const bool staged = s_staged_n >= 0 && s_staged_n == n_samples;
    s_staged_n = -1;
    if (s_pre_hit) {
        s_pre_hit = false;
        const bool same = keep_dev && staged && s_pre_n == n_samples && s_pre_len == n_len && s_pre_filters == filters_data && s_d_mel_out;
        s_pre_n = -1; s_pre_seg.clear();
        if (same) return true;
        return false;   // отсчёты не собраны (их заменил ранний mel), а аргументы другие — вызывающий уйдёт на запасной путь
    }
    s_pre_n = -1; s_pre_seg.clear();
    if ((!samples && !staged) || n_samples <= 0 || !hann_window || !filters_data || n_len <= 0) {
        return false;
    }
    if (frame_size != WHISPER_N_FFT_CONST || n_fft != WHISPER_N_BINS_CONST) {
        fprintf(stderr, "[wmel] Unsupported frame_size=%d or n_fft=%d\n", frame_size, n_fft);
        return false;
    }

    cudaStream_t stream = (cudaStream_t)stream_ptr;
    wmel_prof pm(stream);

    // 1. Copy Hann window to constant memory once
    if (!s_hann_copied) {
        cudaError_t err = cudaMemcpyToSymbolAsync(c_mel_hann, hann_window, WHISPER_N_FFT_CONST * sizeof(float), 0, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) return false;
        s_hann_copied = true;
    }

    // 2. Ensure device memory for input samples (не нужен при виртуальной сборке)
    const size_t req_samples_bytes = (size_t)n_samples * sizeof(float);
    if (!s_map_src && req_samples_bytes > s_d_samples_cap) {
        if (s_d_samples) cudaFree(s_d_samples);
        size_t new_cap = (req_samples_bytes + 16*1024*1024 - 1) & ~(16*1024*1024 - 1);
        if (cudaMalloc(&s_d_samples, new_cap) != cudaSuccess) return false;
        s_d_samples_cap = new_cap;
    }

    cudaError_t err = cudaSuccess;
    if (!staged) {
        err = cudaMemcpyAsync(s_d_samples, samples, req_samples_bytes, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) return false;
    }

    pm("mel: окно+отсчёты");
    // 3. Ensure device memory for filters
    const size_t req_filters_bytes = (size_t)n_mel * n_fft * sizeof(float);
    if (req_filters_bytes > s_d_filters_cap) {
        if (s_d_filters) cudaFree(s_d_filters);
        if (s_d_filters_raw) cudaFree(s_d_filters_raw);
        if (cudaMalloc(&s_d_filters, req_filters_bytes) != cudaSuccess) return false;
        if (cudaMalloc(&s_d_filters_raw, req_filters_bytes) != cudaSuccess) return false;
        s_d_filters_cap = req_filters_bytes;
        s_last_filters_ptr = nullptr;
    }
    if (s_last_filters_ptr != filters_data) {
        err = cudaMemcpyAsync(s_d_filters_raw, filters_data, req_filters_bytes, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) return false;
        whisper_mel_transpose_filters_kernel<<<(n_mel * n_fft + 255) / 256, 256, 0, stream>>>(s_d_filters_raw, s_d_filters, n_mel, n_fft);
        if (n_mel > s_lohi_cap) {
            if (s_d_lohi) cudaFree(s_d_lohi);
            s_d_lohi = nullptr; s_lohi_cap = 0;
            if (cudaMalloc(&s_d_lohi, (size_t)n_mel * sizeof(int2)) != cudaSuccess) return false;
            s_lohi_cap = n_mel;
        }
        whisper_mel_filter_ranges_kernel<<<(n_mel + 127) / 128, 128, 0, stream>>>(s_d_filters_raw, n_mel, n_fft, s_d_lohi);
        s_last_filters_ptr = filters_data;
    }

    pm("mel: фильтры");
    // 4. Ensure device memory for output mel buffer
    const int total_elements = n_mel * n_len;
    const size_t req_mel_bytes = (size_t)total_elements * sizeof(float);
    if (req_mel_bytes > s_d_mel_cap) {
        if (s_d_mel_out) cudaFree(s_d_mel_out);
        size_t new_cap = (req_mel_bytes + 16*1024*1024 - 1) & ~(16*1024*1024 - 1);
        if (cudaMalloc(&s_d_mel_out, new_cap) != cudaSuccess) return false;
        s_d_mel_cap = new_cap;
    }

    // 5. Ensure device memory for reduction max
    if (!s_d_max) {
        if (cudaMalloc(&s_d_max, sizeof(float)) != cudaSuccess) return false;
    }
    pm("mel: выход/max");
    float init_max = -1e30f;
    err = cudaMemcpyAsync(s_d_max, &init_max, sizeof(float), cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return false;

    // 6. Mel: БПФ 20x20 (по умолчанию) или прямой DFT (WHISPER_MEL_DFT=1); WHISPER_MEL_CHECK=1 — сверка двух путей
    static const bool mel_dft   = getenv("WHISPER_MEL_DFT") != nullptr;
    static const bool mel_check = getenv("WHISPER_MEL_CHECK") != nullptr;
    if (mel_dft && !s_map_src) {
        whisper_mel_kernel<<<(n_len + MEL_FPB - 1) / MEL_FPB, 256, 0, stream>>>(
            s_d_samples, n_samples, s_d_filters, s_d_mel_out,
            n_len, n_mel, frame_size, frame_step, n_fft);
    } else {
        static int n_sm = 0;
        if (!n_sm) { int dev = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, dev); if (n_sm <= 0) n_sm = 40; }
        const int n_groups = (n_len + MELF_F - 1) / MELF_F;
        whisper_mel_fft_kernel<<<std::min(n_groups, n_sm * 2), MELF_T, 0, stream>>>(
            s_d_samples, s_map_src, s_map_src ? s_d_seg : nullptr, s_map_nseg, n_samples, s_d_filters_raw, s_d_lohi, s_d_mel_out, n_len, n_mel);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    pm("mel: ядро");
    if (mel_check && !mel_dft && !s_map_src) {
        float * d_ref = nullptr; unsigned int * d_md = nullptr;
        if (cudaMalloc(&d_ref, (size_t)total_elements * sizeof(float)) == cudaSuccess && cudaMalloc(&d_md, sizeof(unsigned int)) == cudaSuccess) {
            cudaMemsetAsync(d_md, 0, sizeof(unsigned int), stream);
            whisper_mel_kernel<<<(n_len + MEL_FPB - 1) / MEL_FPB, 256, 0, stream>>>(
                s_d_samples, n_samples, s_d_filters, d_ref, n_len, n_mel, frame_size, frame_step, n_fft);
            whisper_mel_maxdiff_kernel<<<160, 256, 0, stream>>>(s_d_mel_out, d_ref, (size_t)total_elements, d_md);
            // то же после обрезки на max - 8 (то, что видит энкодер, до линейного масштаба 0.25)
            float * d_mx = nullptr;
            unsigned int md2 = 0;
            if (cudaMalloc(&d_mx, sizeof(float) + sizeof(unsigned int)) == cudaSuccess) {
                const float m0 = -1e30f;
                cudaMemcpyAsync(d_mx, &m0, sizeof(float), cudaMemcpyHostToDevice, stream);
                cudaMemsetAsync(d_mx + 1, 0, sizeof(unsigned int), stream);
                whisper_mel_find_max_kernel<<<256, 256, 0, stream>>>(d_ref, total_elements, d_mx);
                whisper_mel_maxdiff_kernel<<<160, 256, 0, stream>>>(s_d_mel_out, d_ref, (size_t)total_elements, (unsigned int *)(d_mx + 1), d_mx);
                cudaMemcpyAsync(&md2, d_mx + 1, sizeof(md2), cudaMemcpyDeviceToHost, stream);
            }
            unsigned int md = 0;
            cudaMemcpyAsync(&md, d_md, sizeof(md), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            if (d_mx) cudaFree(d_mx);
            float mdf, mdf2; memcpy(&mdf, &md, sizeof(mdf)); memcpy(&mdf2, &md2, sizeof(mdf2));
            fprintf(stderr, "[Wispher-Custom] MEL_CHECK: после обрезки на max-8: max |разница| = %.3g\n", mdf2);
            fprintf(stderr, "[Wispher-Custom] MEL_CHECK: max |log10 БПФ - log10 DFT| = %.3g (до нормировки, %d кадров)\n", mdf, n_len);
            // эталон float64 на выборке кадров: СКО и max ошибки обоих путей после обрезки (то, что видит энкодер)
            {
                const int n_ref = std::min(n_len, 8192), stride = std::max(1, n_len / n_ref);
                float * d_r64 = nullptr; double * d_acc = nullptr; float * d_mx2 = nullptr;
                if (cudaMalloc(&d_r64, (size_t)n_ref * n_mel * sizeof(float)) == cudaSuccess &&
                    cudaMalloc(&d_acc, 4 * sizeof(double)) == cudaSuccess && cudaMalloc(&d_mx2, sizeof(float)) == cudaSuccess) {
                    const float m0 = -1e30f;
                    cudaMemcpyAsync(d_mx2, &m0, sizeof(float), cudaMemcpyHostToDevice, stream);
                    whisper_mel_find_max_kernel<<<256, 256, 0, stream>>>(d_ref, total_elements, d_mx2);
                    cudaMemsetAsync(d_acc, 0, 4 * sizeof(double), stream);
                    whisper_mel_ref64_kernel<<<n_ref, 256, 0, stream>>>(s_d_samples, n_samples, s_d_filters_raw, n_mel, n_len, stride, d_r64);
                    whisper_mel_err64_kernel<<<160, 256, 0, stream>>>(s_d_mel_out, d_r64, n_mel, n_len, stride, n_ref, d_mx2, d_acc);
                    whisper_mel_err64_kernel<<<160, 256, 0, stream>>>(d_ref, d_r64, n_mel, n_len, stride, n_ref, d_mx2, d_acc + 2);
                    double acc[4] = { 0, 0, 0, 0 };
                    cudaMemcpyAsync(acc, d_acc, sizeof(acc), cudaMemcpyDeviceToHost, stream);
                    cudaStreamSynchronize(stream);
                    float mx_f, mx_d; unsigned int u;
                    memcpy(&u, &acc[1], 4); memcpy(&mx_f, &u, 4); memcpy(&u, &acc[3], 4); memcpy(&mx_d, &u, 4);
                    const double nn = (double)n_ref * n_mel;
                    fprintf(stderr, "[Wispher-Custom] MEL_CHECK: против float64 (%d кадров, после обрезки): БПФ СКО %.3g max %.3g | DFT СКО %.3g max %.3g\n",
                            n_ref, sqrt(acc[0] / nn), mx_f, sqrt(acc[2] / nn), mx_d);
                }
                if (d_r64) cudaFree(d_r64);
                if (d_acc) cudaFree(d_acc);
                if (d_mx2) cudaFree(d_mx2);
            }
            // WHISPER_MEL_CHECK_REF=1 — дальше идёт mel прямого DFT (опыт: виноваты ли значения БПФ в разнице WER)
            if (getenv("WHISPER_MEL_CHECK_REF")) {
                cudaMemcpyAsync(s_d_mel_out, d_ref, (size_t)total_elements * sizeof(float), cudaMemcpyDeviceToDevice, stream);
                cudaStreamSynchronize(stream);
                fprintf(stderr, "[Wispher-Custom] MEL_CHECK: дальше используется mel DFT\n");
            }
        }
        if (d_ref) cudaFree(d_ref);
        if (d_md) cudaFree(d_md);
    }

    // 7. Find Max
    whisper_mel_find_max_kernel<<<256, 256, 0, stream>>>(s_d_mel_out, total_elements, s_d_max);
    if (cudaGetLastError() != cudaSuccess) return false;

    pm("mel: поиск max");
    // 8. Normalize
    int norm_blocks = (total_elements + 255) / 256;
    whisper_mel_norm_kernel<<<norm_blocks, 256, 0, stream>>>(s_d_mel_out, total_elements, s_d_max);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (const char * js = getenv("WHISPER_MEL_JITTER")) {
        whisper_mel_jitter_kernel<<<norm_blocks, 256, 0, stream>>>(s_d_mel_out, total_elements, (unsigned int)atoi(js));
    }

    // 9. Copy back to Host output (keep_dev — mel остаётся на устройстве, освобождаем только отсчёты)
    if (!keep_dev) {
        err = cudaMemcpyAsync(out_mel, s_d_mel_out, req_mel_bytes, cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return false;
    }

    err = cudaStreamSynchronize(stream);
    pm("mel: нормировка");
    if (keep_dev && err == cudaSuccess && s_d_samples) {
        cudaFree(s_d_samples); s_d_samples = nullptr; s_d_samples_cap = 0;
    }
    pm("mel: cudaFree отсчётов");
    return (err == cudaSuccess);
}

// [Wispher-Custom] ранний mel: на своей неблокирующей очереди (фон CLI, пока грузится модель)
extern "C" bool whisper_cuda_mel_precompute(const float * d_src, const int * seg, int n_seg, int n_out,
                                            const float * hann_window, const float * filters_data, int n_mel, int n_fft,
                                            int frame_size, int frame_step, int n_len) {
    s_pre_n = -1; s_pre_hit = false; s_pre_seg.clear();
    if (!s_pre_st && cudaStreamCreateWithFlags(&s_pre_st, cudaStreamNonBlocking) != cudaSuccess) { s_pre_st = nullptr; return false; }
    static const bool tl = getenv("WHISPER_TIMELINE") != nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    if (!d_src || !seg || n_seg <= 0 || n_out <= 0) return false;
    const size_t seg_b = (size_t)n_seg * 3 * sizeof(int);
    if (seg_b > s_d_seg_cap) {
        if (s_d_seg) cudaFree(s_d_seg);
        s_d_seg = nullptr; s_d_seg_cap = 0;
        if (cudaMalloc(&s_d_seg, seg_b) != cudaSuccess) return false;
        s_d_seg_cap = seg_b;
    }
    if (cudaMemcpyAsync(s_d_seg, seg, seg_b, cudaMemcpyHostToDevice, s_pre_st) != cudaSuccess) return false;
    if (tl) { cudaStreamSynchronize(s_pre_st); }
    const auto t1 = std::chrono::steady_clock::now();
    s_map_src = d_src; s_map_nseg = n_seg;
    s_staged_n = n_out;   // отсчёты «собраны» виртуально
    const bool ok = whisper_cuda_mel_compute(nullptr, n_out, hann_window, filters_data, n_mel, n_fft, frame_size, frame_step,
                                             nullptr, n_len, s_pre_st);
    s_map_src = nullptr; s_map_nseg = 0;
    if (!ok) return false;
    if (tl) fprintf(stderr, "[Wispher-Custom] ранний mel: сборка %.1f мс, mel %.1f мс (%d кадров)\n",
                    std::chrono::duration<double, std::milli>(t1 - t0).count(),
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count(), n_len);
    s_pre_seg.assign(seg, seg + (size_t)n_seg * 3);
    s_pre_n = n_out; s_pre_len = n_len; s_pre_filters = filters_data;
    return true;
}
