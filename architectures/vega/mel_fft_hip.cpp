// [Wispher-Custom] architectures/vega/mel_fft_hip.cpp — log-mel на Vega 8 (gfx90c) через БПФ 400 = 20x20 (Кули-Тьюки) + разреженный банк.
// Порт ggml/src/ggml-cuda/whisper/mel/mel_fft.cuh + find_max/norm на HIP.
// Сборка: hipcc -O3 --offload-arch=gfx90c mel_fft_hip.cpp -o mel_fft_hip (или #define NO_MAIN для интеграции).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>

#ifndef CK
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("HIP err %s line %d\n", hipGetErrorString(e), __LINE__); exit(1); } } while (0)
#endif

#define MELF_F    8
#define MELF_SPAN ((MELF_F - 1) * 160 + 400)
#define MELF_NB   201
#define MELF_T    (MELF_F * 20)

__constant__ float c_mel_hann[400];

__device__ __forceinline__ float mel_get_sample_clamped(const float* __restrict__ samples, int64_t n_samples, int64_t idx) {
    if (idx < 0) {
        int64_t ref = -idx;
        return (ref < n_samples) ? samples[ref] : 0.0f;
    } else if (idx < n_samples) {
        return samples[idx];
    }
    return 0.0f;
}

__device__ __forceinline__ float melf_map_sample(const float* __restrict__ src, const int* __restrict__ seg, int n_seg,
                                                 int64_t n_out, int64_t g, int j0) {
    if (g < 0) g = -g;
    if (g >= n_out) return 0.0f;
    int j = (g < seg[3 * j0 + 2]) ? 0 : j0;
    while (j + 1 < n_seg && seg[3 * (j + 1) + 2] <= g) ++j;
    const int64_t r = g - seg[3 * j + 2];
    return (r >= 0 && r < seg[3 * j + 1]) ? src[(int64_t)seg[3 * j] + r] : 0.0f;
}

__global__ void vega_mel_filter_ranges_kernel(const float* __restrict__ filt, int n_mel, int n_fft, int2* __restrict__ lohi) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= n_mel) return;
    int lo = n_fft, hi = -1;
    for (int k = 0; k < n_fft; ++k) {
        if (filt[(size_t)m * n_fft + k] != 0.0f) { lo = min(lo, k); hi = k; }
    }
    lohi[m] = make_int2(lo, hi);
}

__global__ void __launch_bounds__(MELF_T) vega_mel_fft_kernel(
    const float* __restrict__ d_samples,
    const float* __restrict__ d_src,
    const int*   __restrict__ d_seg,
    int                       n_seg,
    int64_t                   n_samples,
    const float* __restrict__ d_filt,
    const int2*  __restrict__ d_lohi,
    float*       __restrict__ d_mel_out,
    int                       n_len,
    int                       n_mel)
{
    const float C20[20] = { 1.000000000f, 0.951056516f, 0.809016994f, 0.587785252f, 0.309016994f, 0.000000000f, -0.309016994f,
                            -0.587785252f, -0.809016994f, -0.951056516f, -1.000000000f, -0.951056516f, -0.809016994f, -0.587785252f,
                            -0.309016994f, 0.000000000f, 0.309016994f, 0.587785252f, 0.809016994f, 0.951056516f };
    const float S20[20] = { 0.000000000f, 0.309016994f, 0.587785252f, 0.809016994f, 0.951056516f, 1.000000000f, 0.951056516f,
                            0.809016994f, 0.587785252f, 0.309016994f, 0.000000000f, -0.309016994f, -0.587785252f, -0.809016994f,
                            -0.951056516f, -1.000000000f, -0.951056516f, -0.809016994f, -0.587785252f, -0.309016994f };
    const int tid = threadIdx.x;

    __shared__ float  s_win[400];
    __shared__ float2 s_tw[20 * 20];
    __shared__ float  s_Yr[MELF_T * 11], s_Yi[MELF_T * 11];
    __shared__ __attribute__((aligned(16))) float s_buf[MELF_NB * MELF_F > MELF_SPAN ? MELF_NB * MELF_F : MELF_SPAN];
    __shared__ int s_j0;

    for (int i = tid; i < 400; i += blockDim.x) s_win[i] = c_mel_hann[i];
    for (int i = tid; i < 400; i += blockDim.x) {
        const int n1 = i / 20, k2 = i - n1 * 20;
        const double ang = (double)((n1 * k2) % 400) * (3.14159265358979323846 / 200.0);
        s_tw[i] = make_float2((float)cos(ang), (float)sin(ang));
    }

    const int n_groups = (n_len + MELF_F - 1) / MELF_F;
    for (int g = blockIdx.x; g < n_groups; g += gridDim.x) {
        const int f0 = g * MELF_F;
        const int64_t base = (int64_t)f0 * 160 - 200;
        __syncthreads();
        if (d_seg) {
            if (tid == 0) {
                const int64_t g0 = base > 0 ? base : 0;
                int lo = 0, hi = n_seg - 1;
                while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (d_seg[3 * mid + 2] <= g0) lo = mid; else hi = mid - 1; }
                s_j0 = lo;
            }
            __syncthreads();
            const int j0 = s_j0;
            for (int t = tid; t < MELF_SPAN; t += blockDim.x) s_buf[t] = melf_map_sample(d_src, d_seg, n_seg, n_samples, base + t, j0);
        } else {
            for (int t = tid; t < MELF_SPAN; t += blockDim.x) s_buf[t] = mel_get_sample_clamped(d_samples, n_samples, base + t);
        }
        __syncthreads();

        // Этап A: поток (f, n1) -> Y[n1][k2], k2 = 0..10
        {
            const int f = tid / 20, n1 = tid - f * 20;
            float x[20];
#pragma unroll
            for (int n2 = 0; n2 < 20; ++n2) x[n2] = s_buf[f * 160 + n1 + 20 * n2] * s_win[n1 + 20 * n2];
            float a[10], b[10];
#pragma unroll
            for (int n = 1; n < 10; ++n) { a[n] = x[n] + x[20 - n]; b[n] = x[n] - x[20 - n]; }
#pragma unroll
            for (int k2 = 0; k2 <= 10; ++k2) {
                float re = x[0] + ((k2 & 1) ? -x[10] : x[10]), im = 0.0f;
#pragma unroll
                for (int n = 1; n < 10; ++n) {
                    re = fmaf(a[n], C20[(n * k2) % 20], re);
                    im = fmaf(-b[n], S20[(n * k2) % 20], im);
                }
                s_Yr[tid * 11 + k2] = re;
                s_Yi[tid * 11 + k2] = im;
            }
        }
        __syncthreads();

        // Этап B: поток (f, k2) -> X[k2 + 20*k1]
        {
            const int f = tid / 20, k2 = tid - f * 20;
            const bool cj = k2 > 10;
            const int kk = cj ? 20 - k2 : k2;
            const float sg = cj ? -1.0f : 1.0f;
            float zr[20], zi[20];
#pragma unroll
            for (int n1 = 0; n1 < 20; ++n1) {
                const float2 w = s_tw[n1 * 20 + k2];
                const float yr = s_Yr[(f * 20 + n1) * 11 + kk], yi = sg * s_Yi[(f * 20 + n1) * 11 + kk];
                zr[n1] = fmaf(yr, w.x, yi * w.y);
                zi[n1] = fmaf(yi, w.x, -yr * w.y);
            }
#pragma unroll
            for (int k1 = 0; k1 <= 10; ++k1) {
                if (k1 == 10 && k2 != 0) break;
                float xr = 0.0f, xi = 0.0f;
#pragma unroll
                for (int n1 = 0; n1 < 20; ++n1) {
                    const float c = C20[(n1 * k1) % 20], sn = S20[(n1 * k1) % 20];
                    xr = fmaf(zr[n1], c, fmaf(zi[n1], sn, xr));
                    xi = fmaf(zi[n1], c, fmaf(-zr[n1], sn, xi));
                }
                s_buf[(k2 + 20 * k1) * MELF_F + f] = xr * xr + xi * xi;
            }
        }
        __syncthreads();

        // Разреженный банк фильтров + log10
        for (int it = tid; it < n_mel * MELF_F; it += blockDim.x) {
            const int f = it % MELF_F, m = it / MELF_F;
            const int fi = f0 + f;
            if (fi >= n_len) continue;
            const int64_t fs = (int64_t)fi * 160 - 200;
            float v = -10.0f;
            if (fs < n_samples) {
                const int2 r = d_lohi[m];
                const float* fw = d_filt + (size_t)m * MELF_NB;
                float sum = 0.0f;
                for (int k = r.x; k <= r.y; ++k) sum = fmaf(fw[k], s_buf[k * MELF_F + f], sum);
                v = log10f(fmaxf(sum, 1e-10f));
            }
            d_mel_out[(size_t)m * n_len + fi] = v;
        }
    }
}

__global__ void vega_mel_find_max_kernel(const float* __restrict__ mel, size_t total_elements, float* __restrict__ d_max) {
    __shared__ float s_max[256];
    const int tid = threadIdx.x;
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    float m = -1e30f;
    while (idx < total_elements) {
        m = fmaxf(m, mel[idx]);
        idx += (size_t)gridDim.x * blockDim.x;
    }
    s_max[tid] = m;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_max[tid] = fmaxf(s_max[tid], s_max[tid + s]);
        __syncthreads();
    }
    if (tid == 0) {
        int* d_max_i = (int*)d_max;
        int old = *d_max_i, assumed;
        do {
            assumed = old;
            if (__int_as_float(assumed) >= s_max[0]) break;
            old = atomicCAS(d_max_i, assumed, __float_as_int(s_max[0]));
        } while (assumed != old);
    }
}

__global__ void vega_mel_norm_kernel(float* __restrict__ mel, size_t total_elements, const float* __restrict__ d_max) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;
    const float mmax = *d_max - 8.0f;
    float val = mel[idx];
    if (val < mmax) val = mmax;
    mel[idx] = (val + 4.0f) * 0.25f;
}

#ifndef NO_MAIN
int main() {
    CK(hipSetDeviceFlags(hipDeviceScheduleBlockingSync));
    const int n_mel = 128, n_fft = 201, n_sec = 120;
    const int64_t n_samples = (int64_t)n_sec * 16000;
    const int n_len = n_sec * 100;   // 12000 кадров (120 с)

    std::vector<float> hann(400), samples(n_samples), filt((size_t)n_mel * n_fft, 0.0f);
    for (int j = 0; j < 400; j++) hann[j] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * j / 400.0f));
    uint32_t rng = 42;
    for (int64_t i = 0; i < n_samples; i++) {
        rng = rng * 1664525u + 1013904223u;
        float noise = ((rng >> 8) & 0xFFFF) / 32768.0f - 1.0f;
        samples[i] = 0.25f * sinf(0.05f * (float)i) + 0.1f * cosf(0.19f * (float)i) + 0.05f * noise;
    }
    // Треугольные мел-фильтры (разреженные полосы, как в whisper.cpp)
    for (int m = 0; m < n_mel; m++) {
        int c = 2 + (m * 190) / n_mel, hw = 2 + m / 16;
        for (int k = std::max(0, c - hw); k <= std::min(200, c + hw); k++) {
            filt[(size_t)m * n_fft + k] = (float)(hw + 1 - abs(k - c)) / (float)(hw + 1);
        }
    }

    CK(hipMemcpyToSymbol(HIP_SYMBOL(c_mel_hann), hann.data(), 400 * sizeof(float)));
    float *d_samples, *d_filt, *d_mel, *d_max;
    int2* d_lohi;
    CK(hipMalloc(&d_samples, samples.size() * sizeof(float)));
    CK(hipMalloc(&d_filt, filt.size() * sizeof(float)));
    CK(hipMalloc(&d_lohi, n_mel * sizeof(int2)));
    CK(hipMalloc(&d_mel, (size_t)n_mel * n_len * sizeof(float)));
    CK(hipMalloc(&d_max, sizeof(float)));
    CK(hipMemcpy(d_samples, samples.data(), samples.size() * sizeof(float), hipMemcpyHostToDevice));
    CK(hipMemcpy(d_filt, filt.data(), filt.size() * sizeof(float), hipMemcpyHostToDevice));
    vega_mel_filter_ranges_kernel<<<(n_mel + 127) / 128, 128>>>(d_filt, n_mel, n_fft, d_lohi);

    auto run_gpu = [&]() {
        float init_max = -1e30f;
        CK(hipMemcpy(d_max, &init_max, sizeof(float), hipMemcpyHostToDevice));
        const int n_groups = (n_len + MELF_F - 1) / MELF_F;
        vega_mel_fft_kernel<<<std::min(n_groups, 16), MELF_T>>>(d_samples, nullptr, nullptr, 0, n_samples, d_filt, d_lohi, d_mel, n_len, n_mel);
        vega_mel_find_max_kernel<<<128, 256>>>(d_mel, (size_t)n_mel * n_len, d_max);
        vega_mel_norm_kernel<<<(n_mel * n_len + 255) / 256, 256>>>(d_mel, (size_t)n_mel * n_len, d_max);
    };
    run_gpu();
    CK(hipDeviceSynchronize());

    std::vector<float> h_mel((size_t)n_mel * n_len);
    CK(hipMemcpy(h_mel.data(), d_mel, h_mel.size() * sizeof(float), hipMemcpyDeviceToHost));

    // Эталон CPU float64 (прямой DFT по выборке кадров fi = 0, 17, 133, ..., 11999 и глобальный max от GPU)
    float h_max = -1e30f; CK(hipMemcpy(&h_max, d_max, sizeof(float), hipMemcpyDeviceToHost));
    double max_abs = 0.0, rms_e = 0.0, rms_r = 0.0;
    const int check_frames[] = {0, 1, 17, 133, 512, 1499, 3000, 7777, 11998, 11999};
    for (int fi : check_frames) {
        const int64_t fs = (int64_t)fi * 160 - 200;
        double x[400], P[MELF_NB];
        for (int j = 0; j < 400; j++) {
            int64_t idx = fs + j;
            double s = (idx < 0) ? ((-idx < n_samples) ? samples[-idx] : 0.0) : ((idx < n_samples) ? samples[idx] : 0.0);
            x[j] = s * (double)hann[j];
        }
        for (int k = 0; k < MELF_NB; k++) {
            double re = 0.0, im = 0.0;
            for (int j = 0; j < 400; j++) {
                double a = -2.0 * M_PI * (double)((j * k) % 400) / 400.0;
                re += x[j] * cos(a); im += x[j] * sin(a);
            }
            P[k] = re * re + im * im;
        }
        for (int m = 0; m < n_mel; m++) {
            double sum = 0.0;
            for (int k = 0; k < MELF_NB; k++) sum += (double)filt[(size_t)m * MELF_NB + k] * P[k];
            double ref = log10(std::max(sum, 1e-10));
            if (ref < h_max - 8.0) ref = h_max - 8.0;
            ref = (ref + 4.0) * 0.25;
            double g = h_mel[(size_t)m * n_len + fi];
            double d = fabs(g - ref);
            max_abs = std::max(max_abs, d);
            rms_e += d * d; rms_r += ref * ref;
        }
    }
    printf("[Wispher-Custom] T6 Mel FFT 20x20 (%dс аудио, %d кадров): max |diff| = %.3e, rel_RMS = %.3e\n",
           n_sec, n_len, max_abs, sqrt(rms_e / (rms_r + 1e-30)));

    // Бенчмарк (>= 0.3 с: 20 прогонов по 120 с = 2400 с аудио на повтор, медиана из 3)
    const int REPS_INNER = 100;
    std::vector<double> ts;
    for (int rep = 0; rep < 3; rep++) {
        hipEvent_t t0, t1; CK(hipEventCreate(&t0)); CK(hipEventCreate(&t1));
        CK(hipEventRecord(t0));
        for (int r = 0; r < REPS_INNER; r++) run_gpu();
        CK(hipEventRecord(t1)); CK(hipEventSynchronize(t1));
        float ms; CK(hipEventElapsedTime(&ms, t0, t1));
        ts.push_back(ms);
        CK(hipEventDestroy(t0)); CK(hipEventDestroy(t1));
    }
    std::sort(ts.begin(), ts.end());
    double ms_120s = ts[1] / REPS_INNER;
    printf("[Wispher-Custom] T6 Mel скорость (120 с аудио): %.2f мс (%.0fx RT, блок %d с = %.1f мс)\n",
           ms_120s, (120.0 * 1000.0) / ms_120s, n_sec * REPS_INNER, ts[1]);
    return 0;
}
#endif
