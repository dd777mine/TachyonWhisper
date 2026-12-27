#pragma once
// [Wispher-Custom] whisper/mel/mel_fft.cuh — log-mel через БПФ 400 = 20 x 20 (Кули–Тьюки) вместо прямого DFT.
// Включается ТОЛЬКО из whisper-mel.cu (после c_mel_hann и mel_get_sample_clamped).
//
// Кадр f: x[n] = s[f*160 - 200 + n] * hann[n], n = 0..399. Нужны X[k], k = 0..200, W = exp(-2*pi*i/400).
//   n = n1 + 20*n2,  k = k2 + 20*k1.
//   Этап A: Y[n1][k2] = sum_n2 x[n1 + 20*n2] * W^(20*n2*k2)   (вход вещественный: k2 = 0..10, Y[n1][20-k2] = conj(Y[n1][k2]))
//   Этап B: X[k] = sum_n1 Y[n1][k mod 20] * W^(n1*k)          (поворот W^(n1*k2) и W20^(n1*k1) слиты в один множитель)
// ~25 тыс. FMA на кадр против ~186 тыс. у прямого DFT + плотного банка фильтров; всё в fp32, таблица W — sincospif.
// Банк мел-фильтров разреженный (треугольники): для полосы m суммируются только k из [lo[m], hi[m]].
#define MELF_F    8                         // кадров на блок
#define MELF_SPAN ((MELF_F - 1) * 160 + 400) // отсчётов окна блока
#define MELF_NB   201

// диапазоны ненулевых коэффициентов фильтров: lohi[m] = (lo, hi), hi < lo — полоса пустая
__global__ void whisper_mel_filter_ranges_kernel(const float * __restrict__ filt, int n_mel, int n_fft, int2 * __restrict__ lohi) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= n_mel) return;
    int lo = n_fft, hi = -1;
    for (int k = 0; k < n_fft; ++k) {
        if (filt[(size_t)m * n_fft + k] != 0.0f) { lo = min(lo, k); hi = k; }
    }
    lohi[m] = make_int2(lo, hi);
}

// Виртуальная сборка (ранний mel): отсчёт g отфильтрованного аудио = src[a_j + g - d_j] для сегмента j (seg — тройки
// (a, len, d), d возрастает), в промежутках — 0. Отражение в начале и нули за концом — как mel_get_sample_clamped.
__device__ __forceinline__ float melf_map_sample(const float * __restrict__ src, const int * __restrict__ seg, int n_seg,
                                                 int64_t n_out, int64_t g, int j0) {
    if (g < 0) g = -g;
    if (g >= n_out) return 0.0f;
    int j = (g < seg[3 * j0 + 2]) ? 0 : j0;
    while (j + 1 < n_seg && seg[3 * (j + 1) + 2] <= g) ++j;
    const int64_t r = g - seg[3 * j + 2];
    return (r >= 0 && r < seg[3 * j + 1]) ? src[(int64_t)seg[3 * j] + r] : 0.0f;
}

#define MELF_T (MELF_F * 20)   // потоков в блоке: этап A — (кадр, n1), этап B — (кадр, k2)

// Блок постоянный (цикл по группам из MELF_F кадров): окно и поворот W400^k2 грузятся один раз. Этапы A и B — в регистрах
// с поворотами W20 как константами компиляции (полная развёртка); smem — только отсчёты, Y и P (без таблиц в цикле:
// у первой версии таблица поворотов в smem давала 0.78 млрд конфликтов банков и упор в mio_throttle).
__global__ void __launch_bounds__(MELF_T) whisper_mel_fft_kernel(
    const float * __restrict__ d_samples,  // линейные отсчёты (если d_seg == nullptr)
    const float * __restrict__ d_src,      // исходное аудио для виртуальной сборки
    const int   * __restrict__ d_seg,
    int                        n_seg,
    int64_t                    n_samples,
    const float * __restrict__ d_filt,     // [n_mel][201] (исходная раскладка)
    const int2  * __restrict__ d_lohi,
    float       * __restrict__ d_mel_out,
    int                        n_len,
    int                        n_mel)
{
    const float C20[20] = { 1.000000000f, 0.951056516f, 0.809016994f, 0.587785252f, 0.309016994f, 0.000000000f, -0.309016994f,
                            -0.587785252f, -0.809016994f, -0.951056516f, -1.000000000f, -0.951056516f, -0.809016994f, -0.587785252f,
                            -0.309016994f, 0.000000000f, 0.309016994f, 0.587785252f, 0.809016994f, 0.951056516f };
    const float S20[20] = { 0.000000000f, 0.309016994f, 0.587785252f, 0.809016994f, 0.951056516f, 1.000000000f, 0.951056516f,
                            0.809016994f, 0.587785252f, 0.309016994f, 0.000000000f, -0.309016994f, -0.587785252f, -0.809016994f,
                            -0.951056516f, -1.000000000f, -0.951056516f, -0.809016994f, -0.587785252f, -0.309016994f };
    const int tid = threadIdx.x;

    __shared__ float  s_win[400];
    __shared__ float2 s_tw[20 * 20];                       // W400^(n1*k2): (cos, sin), [n1][k2] — точные (sincospif)
    __shared__ float  s_Yr[MELF_T * 11], s_Yi[MELF_T * 11]; // [(f*20 + n1)*11 + k2], нечётный шаг — без конфликтов
    __shared__ __align__(16) float s_buf[MELF_NB * MELF_F > MELF_SPAN ? MELF_NB * MELF_F : MELF_SPAN];   // отсчёты, затем P[k][f]
    __shared__ int s_j0;

    for (int i = tid; i < 400; i += blockDim.x) s_win[i] = c_mel_hann[i];
    // поворот этапа B — таблицей, а не рекуррентным умножением: ошибка рекурренты когерентна (одна и та же во всех кадрах)
    // и рисовала в тихих полосах слабый устойчивый узор — WER весь файл 49.3 -> 51.3%, хотя max |разницы| с DFT 5e-4
    for (int i = tid; i < 400; i += blockDim.x) {
        const int n1 = i / 20, k2 = i - n1 * 20;
        float sn, cs; sincospif((float)((n1 * k2) % 400) / 200.0f, &sn, &cs);
        s_tw[i] = make_float2(cs, sn);
    }

    const int n_groups = (n_len + MELF_F - 1) / MELF_F;
    for (int g = blockIdx.x; g < n_groups; g += gridDim.x) {
        const int f0 = g * MELF_F;
        const int64_t base = (int64_t)f0 * 160 - 200;
        __syncthreads();   // прошлая группа дочитала s_buf
        if (d_seg) {
            if (tid == 0) {   // последний сегмент с d <= max(base, 0)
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

        // этап A: поток (f, n1) -> Y[n1][k2], k2 = 0..10 (симметрия вещественного входа: пары n2 и 20 - n2)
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

        // этап B: поток (f, k2) -> X[k2 + 20*k1], k1 = 0..9 (и 10 при k2 = 0); P = |X|^2 в s_buf[k*F + f]
        {
            const int f = tid / 20, k2 = tid - f * 20;
            const bool cj = k2 > 10;
            const int kk = cj ? 20 - k2 : k2;
            const float sg = cj ? -1.0f : 1.0f;
            float zr[20], zi[20];
            #pragma unroll
            for (int n1 = 0; n1 < 20; ++n1) {   // W^(n1*k2) = tc - i*ts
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

        // банк фильтров (разреженный) + log10
        for (int it = tid; it < n_mel * MELF_F; it += blockDim.x) {
            const int f = it % MELF_F, m = it / MELF_F;
            const int fi = f0 + f;
            if (fi >= n_len) continue;
            const int64_t fs = (int64_t)fi * 160 - 200;
            float v = -10.0f;
            if (fs < n_samples) {
                const int2 r = d_lohi[m];
                const float * fw = d_filt + (size_t)m * MELF_NB;
                float sum = 0.0f;
                for (int k = r.x; k <= r.y; ++k) sum = fmaf(fw[k], s_buf[k * MELF_F + f], sum);
                v = log10f(fmaxf(sum, 1e-10f));
            }
            d_mel_out[(size_t)m * n_len + fi] = v;
        }
    }
}

// эталон float64 (WHISPER_MEL_CHECK=1): кадры fi = b * stride, блок = кадр; out[b][m] = log10 мел-энергии
__global__ void __launch_bounds__(256) whisper_mel_ref64_kernel(const float * __restrict__ samples, int64_t n_samples,
                                                                const float * __restrict__ filt, int n_mel, int n_len, int stride,
                                                                float * __restrict__ out) {
    __shared__ double s_x[400];
    __shared__ double s_P[MELF_NB];
    const int fi = blockIdx.x * stride;
    const int64_t fs = (int64_t)fi * 160 - 200;
    const bool v = fi < n_len && fs < n_samples;
    for (int j = threadIdx.x; j < 400; j += blockDim.x)
        s_x[j] = v ? (double)mel_get_sample_clamped(samples, n_samples, fs + j) * (double)c_mel_hann[j] : 0.0;
    __syncthreads();
    for (int k = threadIdx.x; k < MELF_NB; k += blockDim.x) {
        double re = 0.0, im = 0.0;
        for (int j = 0; j < 400; ++j) {
            const double a = (double)((j * k) % 400) / 200.0;
            re += s_x[j] * cospi(a); im -= s_x[j] * sinpi(a);
        }
        s_P[k] = re * re + im * im;
    }
    __syncthreads();
    for (int m = threadIdx.x; m < n_mel; m += blockDim.x) {
        double s = 0.0;
        for (int k = 0; k < MELF_NB; ++k) s += (double)filt[(size_t)m * MELF_NB + k] * s_P[k];
        out[(size_t)blockIdx.x * n_mel + m] = v ? (float)log10(fmax(s, 1e-10)) : -10.0f;
    }
}
// ошибки пути (mel[m][fi], обрезка снизу на *lo - 8) против эталона на выборке кадров: acc[0] — сумма квадратов, acc[1] — max (биты)
__global__ void whisper_mel_err64_kernel(const float * __restrict__ mel, const float * __restrict__ ref, int n_mel, int n_len, int stride,
                                         int n_ref, const float * __restrict__ lo_ptr, double * __restrict__ acc) {
    const float lo = *lo_ptr - 8.0f;
    double sq = 0.0; float mx = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_ref * n_mel; i += gridDim.x * blockDim.x) {
        const int b = i / n_mel, m = i - b * n_mel;
        const float d = fmaxf(mel[(size_t)m * n_len + (size_t)b * stride], lo) - fmaxf(ref[i], lo);
        sq += (double)d * d; mx = fmaxf(mx, fabsf(d));
    }
    atomicAdd(&acc[0], sq);
    atomicMax((unsigned int *)&acc[1], __float_as_uint(mx));
}

// сверка с прямым DFT (WHISPER_MEL_CHECK=1): max |a - b| (биты float >= 0 монотонны)
// lo_ptr != nullptr: сравнение после обрезки снизу на (*lo_ptr - 8), как в нормировке
__global__ void whisper_mel_maxdiff_kernel(const float * __restrict__ a, const float * __restrict__ b, size_t n, unsigned int * out,
                                           const float * lo_ptr = nullptr) {
    const float lo = lo_ptr ? *lo_ptr - 8.0f : -1e30f;
    float m = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        m = fmaxf(m, fabsf(fmaxf(a[i], lo) - fmaxf(b[i], lo)));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) atomicMax(out, __float_as_uint(m));
}
