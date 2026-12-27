// [Wispher-Custom] Silero VAD v5 на GPU.
// CPU-путь whisper.cpp гоняет граф ggml на каждое окно 512 отсчётов (~0.5 мс/окно -> 181 с на 3.3 ч аудио).
// Здесь:
//   1) wvad_feat_kernel: STFT + 4 свёртки энкодера + входные гейты LSTM (W_ih x + b_ih + b_hh) для всех окон
//      сразу (окна независимы), 4 окна на CTA — веса читаются один раз на 4 окна.
//   2) wvad_lstm_kernel: рекуррентная часть. Аудио режется на сегменты, каждый CTA ведёт свой сегмент;
//      перед сегментом — прогрев WVAD_WU окон с нулевого состояния (LSTM быстро забывает начальное
//      состояние), выход прогрева отбрасывается. Первый сегмент стартует с нуля точно как в CPU-пути.
// Аудио обрабатывается блоками (ограничение памяти), блоки перекрываются на прогрев.
// Семантика повторяет граф whisper_vad_build_graph: отражающий паддинг 64/64 внутри окна, входы свёрток
// округляются до fp16 (im2col ggml в тип весов F16), веса свёрток F16, веса LSTM F32 (W_hh хранится в fp16
// в регистрах — погрешность проверяется WHISPER_VAD_CHECK).
#include "whisper-vad.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <chrono>
#include "whisper/common/pinned_pipe.cuh"
#include "whisper/common/h2d_gate.cuh"
#include <atomic>
#include <thread>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <algorithm>

#define WVAD_W     512          // окно (отсчётов)
#define WVAD_CH    4            // окон на CTA в wvad_feat_kernel
#define WVAD_NF    4            // кадров STFT на окно: (512+128-256)/128+1
#define WVAD_NB    129          // частотных бинов
#define WVAD_H     128          // скрытое состояние LSTM
#define WVAD_G     512          // 4 гейта * 128
#define WVAD_WU    128          // окон прогрева LSTM (4 с)
#define WVAD_BLK   65536        // окон в блоке (~35 мин аудио)

static __device__ __forceinline__ float wvad_h(float x) { return __half2float(__float2half_rn(x)); }

// Веса на устройстве, транспонированные под коалесцированное чтение «поток = выходной канал».
struct wvad_dev_w {
    uint4 * stft;  // фрагменты A mma m16n8k16: [18 тайлов M][16 шагов K][32 нити] (re-тайлы 0..8, im 9..17; строки 129..143 — нули)
    float * w0;    // [129 ci][3 k][128 co]
    float * w1;    // [128][3][64]
    float * w2;    // [64][3][64]
    float * w3;    // [64][128] — только центральный отсчёт ядра (вход длины 1, паддинг 1)
    float * b0; float * b1; float * b2; float * b3;
    float * wih;   // [128 ci][512 r]
    float * bg;    // [512] b_ih + b_hh
    float * whh;   // [512 r][128 c] (исходная раскладка ggml)
    float * wf;    // [128]
    float   bf;
};

// шаг K16 = две mma m16n8k8 (m16n8k16 для f16 на sm_75 нет): {a.x, a.y} x b0 — k 0..7, {a.z, a.w} x b1 — k 8..15
static __device__ __forceinline__ void wvad_mma16816(float (&c)[4], const uint4 & a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(b0));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.z), "r"(a.w), "r"(b1));
}

// ---------------- 1) признаки + входные гейты ----------------
// smem: xf[16 кадров][264] fp16 (кадр = 256 отсчётов окна с паддингом; шаг 132 слова — фрагменты B без конфликтов банков)
//       | S[258][16] (модуль STFT в строках 0..128) | E0[128][16] | E1[64][8] | E2[64][4] | X[4][128]
// STFT — mma m16n8k16 (fp16 x fp16 -> fp32, как im2col F16 x F16 в ggml): M = 18 тайлов (re/im по 144 строки), N = 16 кадров,
// K = 256; варп ведёт пару тайлов re i / im i+9 — у нити оба аккумулятора одного бина, модуль считается в регистрах.
#define WVAD_XFS 264
__global__ void __launch_bounds__(256) wvad_feat_kernel(
        const float * __restrict__ samples, long long n_samples, long long c0, int n_ch,
        wvad_dev_w w, __half * __restrict__ G)
{
    __shared__ __align__(16) __half xf[WVAD_CH * WVAD_NF][WVAD_XFS];
    __shared__ float S[258][WVAD_CH * WVAD_NF];
    __shared__ float E0[128][WVAD_CH * WVAD_NF];
    __shared__ float E1[64][WVAD_CH * 2];
    __shared__ float E2[64][WVAD_CH];
    __shared__ float X[WVAD_CH][WVAD_H];

    const int t = threadIdx.x;
    const int lc0 = blockIdx.x * WVAD_CH;            // первое локальное окно CTA

    // кадры q = c*4 + f: 256 отсчётов окна c с позиции f*128 паддированного окна (отражение 64/64, хвост — нули), fp16
    for (int i = t; i < WVAD_CH * WVAD_NF * 256; i += 256) {
        const int q = i >> 8, k = i & 255, c = q >> 2, f = q & 3;
        int j = f * 128 + k - 64;
        if (j < 0) j = -j; else if (j > 511) j = 1022 - j;
        const long long s = (c0 + lc0 + c) * (long long)WVAD_W + j;
        const float v = (lc0 + c < n_ch && s < n_samples) ? samples[s] : 0.f;
        xf[q][k] = __float2half_rn(v);
    }
    __syncthreads();

    // STFT на mma: варп w — пары тайлов i = w (и i = 8 у варпа 0); модуль -> S[бин][кадр], округление до fp16 (вход свёртки)
    {
        const int warp = t >> 5, lane = t & 31, r = lane >> 2, kc = (lane & 3) * 2;
        for (int i = warp; i < 9; i += 8) {
            float cr[2][4] = {}, cm[2][4] = {};
            #pragma unroll 4
            for (int ks = 0; ks < 16; ++ks) {
                const uint4 are = __ldg(w.stft + ((size_t)i * 16 + ks) * 32 + lane);
                const uint4 aim = __ldg(w.stft + ((size_t)(i + 9) * 16 + ks) * 32 + lane);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const __half * xb = &xf[nt * 8 + r][ks * 16 + kc];
                    const uint32_t b0 = *(const uint32_t *)xb, b1 = *(const uint32_t *)(xb + 8);
                    wvad_mma16816(cr[nt], are, b0, b1);
                    wvad_mma16816(cm[nt], aim, b0, b1);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt)
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int bin = i * 16 + r + (e >> 1) * 8, q = nt * 8 + kc + (e & 1);
                    if (bin < WVAD_NB) S[bin][q] = wvad_h(sqrtf(cr[nt][e] * cr[nt][e] + cm[nt][e] * cm[nt][e]));
                }
        }
    }
    __syncthreads();

    // conv0: 129 -> 128, k3 s1 p1, длина 4. Поток: co = t&127, окна (t>>7)*2 .. +1
    {
        const int co = t & 127, cb = (t >> 7) * 2;
        float acc[8];
        #pragma unroll
        for (int q = 0; q < 8; ++q) acc[q] = 0.f;
        for (int ci = 0; ci < WVAD_NB; ++ci) {
            float xv[2][6];
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                xv[c][0] = 0.f; xv[c][5] = 0.f;
                #pragma unroll
                for (int f = 0; f < 4; ++f) xv[c][f + 1] = S[ci][(cb + c) * 4 + f];
            }
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                const float wv = w.w0[(ci * 3 + k) * 128 + co];
                #pragma unroll
                for (int c = 0; c < 2; ++c)
                    #pragma unroll
                    for (int f = 0; f < 4; ++f) acc[c * 4 + f] = fmaf(wv, xv[c][f + k], acc[c * 4 + f]);
            }
        }
        const float b = w.b0[co];
        #pragma unroll
        for (int c = 0; c < 2; ++c)
            #pragma unroll
            for (int f = 0; f < 4; ++f) E0[co][(cb + c) * 4 + f] = wvad_h(fmaxf(acc[c * 4 + f] + b, 0.f));
    }
    __syncthreads();

    // conv1: 128 -> 64, k3 s2 p1, длина 4 -> 2 (позиции входа 2p-1..2p+1). Поток: co = t&63, окно t>>6
    {
        const int co = t & 63, c = t >> 6;
        float a0 = 0.f, a1 = 0.f;
        for (int ci = 0; ci < 128; ++ci) {
            const float x0 = E0[ci][c * 4 + 0], x1 = E0[ci][c * 4 + 1], x2 = E0[ci][c * 4 + 2], x3 = E0[ci][c * 4 + 3];
            const float k0 = w.w1[(ci * 3 + 0) * 64 + co], k1 = w.w1[(ci * 3 + 1) * 64 + co], k2 = w.w1[(ci * 3 + 2) * 64 + co];
            a0 = fmaf(k1, x0, fmaf(k2, x1, a0));                 // p=0: входы -1(0), 0, 1
            a1 = fmaf(k0, x1, fmaf(k1, x2, fmaf(k2, x3, a1)));   // p=1: входы 1, 2, 3
        }
        const float b = w.b1[co];
        E1[co][c * 2 + 0] = wvad_h(fmaxf(a0 + b, 0.f));
        E1[co][c * 2 + 1] = wvad_h(fmaxf(a1 + b, 0.f));
    }
    __syncthreads();

    // conv2: 64 -> 64, k3 s2 p1, длина 2 -> 1 (входы -1(0), 0, 1)
    {
        const int co = t & 63, c = t >> 6;
        float a = 0.f;
        for (int ci = 0; ci < 64; ++ci)
            a = fmaf(w.w2[(ci * 3 + 1) * 64 + co], E1[ci][c * 2 + 0], fmaf(w.w2[(ci * 3 + 2) * 64 + co], E1[ci][c * 2 + 1], a));
        E2[co][c] = wvad_h(fmaxf(a + w.b2[co], 0.f));
    }
    __syncthreads();

    // conv3: 64 -> 128, k3 s1 p1 на длине 1 — работает только центральный отсчёт
    for (int i = t; i < 128 * WVAD_CH; i += 256) {
        const int co = i & 127, c = i >> 7;
        float a = 0.f;
        for (int ci = 0; ci < 64; ++ci) a = fmaf(w.w3[ci * 128 + co], E2[ci][c], a);
        X[c][co] = fmaxf(a + w.b3[co], 0.f);             // вход LSTM — F32 (mul_mat с F32-весами)
    }
    __syncthreads();

    // входные гейты: G[c][r] = W_ih[r] . X[c] + b_ih[r] + b_hh[r]
    {
        float acc[2][WVAD_CH];
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int c = 0; c < WVAD_CH; ++c) acc[h][c] = 0.f;
        for (int ci = 0; ci < WVAD_H; ++ci) {
            const float wa = w.wih[ci * WVAD_G + t], wb = w.wih[ci * WVAD_G + t + 256];
            #pragma unroll
            for (int c = 0; c < WVAD_CH; ++c) {
                acc[0][c] = fmaf(wa, X[c][ci], acc[0][c]);
                acc[1][c] = fmaf(wb, X[c][ci], acc[1][c]);
            }
        }
        #pragma unroll
        for (int c = 0; c < WVAD_CH; ++c) {
            if (lc0 + c >= n_ch) break;
            G[(size_t)(lc0 + c) * WVAD_G + t]       = __float2half_rn(acc[0][c] + w.bg[t]);
            G[(size_t)(lc0 + c) * WVAD_G + t + 256] = __float2half_rn(acc[1][c] + w.bg[t + 256]);
        }
    }
}

// ---------------- 2) LSTM по сегментам ----------------
// CTA = 512 потоков, поток r держит строку r матрицы W_hh в fp16 (64 регистра half2).
// Сегмент s выдаёт вероятности для локальных окон [o0, o1); счёт начинается с max(0, o0 - WU).
static __device__ __forceinline__ float wvad_sigm(float x) { return 1.f / (1.f + __expf(-x)); }

__global__ void __launch_bounds__(512, 1) wvad_lstm_kernel(
        const __half * __restrict__ G, int n_loc, int out0, int seg_len,
        const float * __restrict__ whh, const float * __restrict__ wf, float bf,
        float * __restrict__ probs)
{
    __shared__ __align__(16) float hs[WVAD_H];
    __shared__ float pre[WVAD_G];
    __shared__ float red[4];
    const int r = threadIdx.x;
    const int o0 = out0 + blockIdx.x * seg_len;
    if (o0 >= n_loc) return;
    const int o1 = min(o0 + seg_len, n_loc);
    const int s0 = max(0, o0 - WVAD_WU);

    __half2 wr[WVAD_H / 2];
    #pragma unroll
    for (int i = 0; i < WVAD_H / 2; ++i) wr[i] = __floats2half2_rn(whh[r * WVAD_H + 2 * i], whh[r * WVAD_H + 2 * i + 1]);
    float c_st = 0.f;                                    // состояние ячейки (потоки 0..127)
    const float wfr = (r < WVAD_H) ? wvad_h(wf[r]) : 0.f;
    if (r < WVAD_H) hs[r] = 0.f;
    __syncthreads();

    float g_next = __half2float(G[(size_t)s0 * WVAD_G + r]);
    for (int t = s0; t < o1; ++t) {
        const float g = g_next;
        if (t + 1 < o1) g_next = __half2float(G[(size_t)(t + 1) * WVAD_G + r]);
        float a0 = g, a1 = 0.f;
        #pragma unroll
        for (int i = 0; i < WVAD_H / 4; ++i) {
            const float4 h4 = reinterpret_cast<const float4 *>(hs)[i];
            const float2 w01 = __half22float2(wr[2 * i]), w23 = __half22float2(wr[2 * i + 1]);
            a0 = fmaf(w01.x, h4.x, a0); a1 = fmaf(w01.y, h4.y, a1);
            a0 = fmaf(w23.x, h4.z, a0); a1 = fmaf(w23.y, h4.w, a1);
        }
        pre[r] = a0 + a1;
        __syncthreads();
        float hv = 0.f;
        if (r < WVAD_H) {
            const float ig = wvad_sigm(pre[r]), fg = wvad_sigm(pre[r + 128]);
            const float gg = tanhf(pre[r + 256]), og = wvad_sigm(pre[r + 384]);
            c_st = fg * c_st + ig * gg;
            hv = og * tanhf(c_st);
            hs[r] = hv;
            // выход: sigmoid(wf . relu(h) + bf), вход свёртки округляется до fp16
            float p = wfr * wvad_h(fmaxf(hv, 0.f));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
            if ((r & 31) == 0) red[r >> 5] = p;
        }
        __syncthreads();
        if (r == 0 && t >= o0) probs[t - out0] = wvad_sigm(red[0] + red[1] + red[2] + red[3] + bf);
    }
}

// ---------------- хост ----------------
static wvad_dev_w s_w = {};
static const void * s_w_key = nullptr;
static float  * s_d_smp = nullptr;
static __half * s_d_G   = nullptr;
static float  * s_d_prb = nullptr;   // вероятности всех окон (на устройстве, одна выгрузка в конце)
static size_t   s_prb_cap = 0;
// [Wispher-Custom] всё аудио на GPU (если VRAM хватает с запасом 3.5 ГБ): VAD читает блоки прямо из него, а VAD-фильтр
// и mel потом собирают отфильтрованное аудио без второй выгрузки с хоста (whisper_cuda_mel_stage_gather)
static float  * s_d_full = nullptr;
static size_t   s_full_cap = 0;
static const float * s_full_key = nullptr;
static int      s_full_n = 0;
// [Wispher-Custom] PCM16: два буфера по WVAD_I16_CH отсчётов int16 на устройстве (копия куска i+1 идёт, пока переводится кусок i)
#define WVAD_I16_CH (4 << 20)
static short * s_d_i16 = nullptr;
// кольцо кусков int16 на устройстве: копии (своя очередь конвейера) не ждут перевода во float, перевод ждёт только свою копию
#define WVAD_RING 8
static cudaEvent_t s_ev_cpy[WVAD_RING] = {}, s_ev_conv[WVAD_RING] = {};
// [Wispher-Custom] шлагбаум H2D: 1 — VAD копирует аудио на GPU
static std::atomic<int> s_h2d_busy{0};

__global__ void wvad_i16_to_f32_kernel(const short * __restrict__ in, float * __restrict__ out, int n) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const short4 v = *(const short4 *)(in + i);
        *(float4 *)(out + i) = make_float4(v.x * 0.000030517578125f, v.y * 0.000030517578125f,
                                           v.z * 0.000030517578125f, v.w * 0.000030517578125f);
    } else {
        for (int j = i; j < n; ++j) out[j] = in[j] * 0.000030517578125f;
    }
}

// [Wispher-Custom] две очереди: копия блока i+1 (s_vcp) идёт, пока считается блок i (s_vcs); два буфера отсчётов
static cudaStream_t s_vcs = nullptr, s_vcp = nullptr;
static cudaEvent_t  s_vev_cp[2] = {}, s_vev_done[2] = {};

static float * wvad_up(const std::vector<float> & v) {
    float * d = nullptr;
    if (cudaMalloc(&d, v.size() * sizeof(float)) != cudaSuccess) return nullptr;
    cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
    return d;
}

static bool wvad_upload(const whisper_cuda_vad_weights & w) {
    if (s_w_key == (const void *)w.stft) return true;
    std::vector<float> v;
    {   // A[m][k]: строки m тайла mt — бин (mt % 9)*16 + m; re (mt < 9) — канал бина, im — канал 129 + бин; бин >= 129 — нули
        std::vector<uint32_t> a((size_t)18 * 16 * 32 * 4);
        auto wv = [&](int mt, int m, int k) -> uint16_t {
            const int bin = (mt % 9) * 16 + m;
            if (bin >= WVAD_NB) return 0;
            const int ch = mt < 9 ? bin : WVAD_NB + bin;
            const __half h = __float2half_rn(w.stft[ch * 256 + k]);
            uint16_t u; memcpy(&u, &h, 2);
            return u;
        };
        auto pk = [&](int mt, int m, int k) { return (uint32_t)wv(mt, m, k) | ((uint32_t)wv(mt, m, k + 1) << 16); };
        for (int mt = 0; mt < 18; ++mt) for (int ks = 0; ks < 16; ++ks) for (int l = 0; l < 32; ++l) {
            const int r = l >> 2, k = ks * 16 + (l & 3) * 2;
            uint32_t * o = &a[(((size_t)mt * 16 + ks) * 32 + l) * 4];
            o[0] = pk(mt, r, k); o[1] = pk(mt, r + 8, k); o[2] = pk(mt, r, k + 8); o[3] = pk(mt, r + 8, k + 8);
        }
        uint4 * d = nullptr;
        if (cudaMalloc(&d, a.size() * 4) == cudaSuccess) cudaMemcpy(d, a.data(), a.size() * 4, cudaMemcpyHostToDevice);
        s_w.stft = d;
    }
    auto conv = [&](const float * src, int ci_n, int co_n) {
        std::vector<float> o((size_t)ci_n * 3 * co_n);
        for (int co = 0; co < co_n; ++co) for (int ci = 0; ci < ci_n; ++ci) for (int k = 0; k < 3; ++k)
            o[(ci * 3 + k) * co_n + co] = src[(co * ci_n + ci) * 3 + k];
        return wvad_up(o);
    };
    s_w.w0 = conv(w.w0, 129, 128);
    s_w.w1 = conv(w.w1, 128, 64);
    s_w.w2 = conv(w.w2, 64, 64);
    v.assign(64 * 128, 0.f);
    for (int co = 0; co < 128; ++co) for (int ci = 0; ci < 64; ++ci) v[ci * 128 + co] = w.w3[(co * 64 + ci) * 3 + 1];
    s_w.w3 = wvad_up(v);
    s_w.b0 = wvad_up(std::vector<float>(w.b0, w.b0 + 128));
    s_w.b1 = wvad_up(std::vector<float>(w.b1, w.b1 + 64));
    s_w.b2 = wvad_up(std::vector<float>(w.b2, w.b2 + 64));
    s_w.b3 = wvad_up(std::vector<float>(w.b3, w.b3 + 128));
    v.resize(128 * 512);
    for (int r = 0; r < 512; ++r) for (int ci = 0; ci < 128; ++ci) v[ci * 512 + r] = w.wih[r * 128 + ci];
    s_w.wih = wvad_up(v);
    v.resize(512);
    for (int r = 0; r < 512; ++r) v[r] = w.bih[r] + w.bhh[r];
    s_w.bg  = wvad_up(v);
    s_w.whh = wvad_up(std::vector<float>(w.whh, w.whh + 512 * 128));
    s_w.wf  = wvad_up(std::vector<float>(w.wf, w.wf + 128));
    s_w.bf  = w.bf;
    s_w_key = w.stft;
    return s_w.stft && s_w.w0 && s_w.w1 && s_w.w2 && s_w.w3 && s_w.wih && s_w.bg && s_w.whh && s_w.wf;
}

extern "C" void whisper_cuda_vad_free(void) {
    if (s_w.stft) cudaFree(s_w.stft);
    float * ptrs[] = { s_w.w0, s_w.w1, s_w.w2, s_w.w3, s_w.b0, s_w.b1, s_w.b2, s_w.b3, s_w.wih, s_w.bg, s_w.whh, s_w.wf, s_d_smp, s_d_prb };
    for (float * p : ptrs) if (p) cudaFree(p);
    if (s_d_G) cudaFree(s_d_G);
    s_w = {}; s_w_key = nullptr; s_d_smp = nullptr; s_d_G = nullptr; s_d_prb = nullptr; s_prb_cap = 0;
}

// samples (float, хост) или pcm (int16, хост; только с копией всего аудио на GPU)
static bool wvad_probs_impl(const float * samples, const short * pcm, int n_samples, const whisper_cuda_vad_weights * w,
                            float * probs, int n_chunks, void * stream_ptr) {
    if ((!samples && !pcm) || !w || !probs || n_samples <= 0 || n_chunks <= 0) return false;
    cudaStream_t st = (cudaStream_t)stream_ptr;
    // шлагбаум H2D поднят до конца постановки копий (любой выход из функции его опускает)
    struct h2d_guard { h2d_guard() { s_h2d_busy.store(1, std::memory_order_release); } void off() { s_h2d_busy.store(0, std::memory_order_release); } ~h2d_guard() { off(); } } h2d;
    static const bool tl = getenv("WHISPER_TIMELINE") != nullptr;
    const auto tl0 = std::chrono::steady_clock::now();
    double tl_ms[4] = {};   // веса, выделения, постановка блоков, ожидание
    auto tl_mark = [&](int i) {
        static auto prev = tl0;
        if (i == 0) prev = tl0;
        const auto now = std::chrono::steady_clock::now();
        tl_ms[i] = std::chrono::duration<double, std::milli>(now - prev).count();
        prev = now;
    };
    if (!wvad_upload(*w)) { fprintf(stderr, "[Wispher-Custom] VAD: не удалось загрузить веса на GPU\n"); return false; }
    tl_mark(0);
    const int max_loc = WVAD_BLK + WVAD_WU;
    const size_t smp_half = (size_t)max_loc * WVAD_W;
    if (!s_d_G   && cudaMalloc(&s_d_G,   (size_t)max_loc * WVAD_G * sizeof(__half)) != cudaSuccess) return false;
    if ((size_t)n_chunks > s_prb_cap) {
        if (s_d_prb) cudaFree(s_d_prb);
        s_d_prb = nullptr; s_prb_cap = 0;
        if (cudaMalloc(&s_d_prb, (size_t)n_chunks * sizeof(float)) != cudaSuccess) return false;
        s_prb_cap = (size_t)n_chunks;
    }
    if (!s_vcs) {
        if (cudaStreamCreateWithFlags(&s_vcs, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&s_vcp, cudaStreamNonBlocking) != cudaSuccess) return false;
        for (int i = 0; i < 2; ++i) {
            cudaEventCreateWithFlags(&s_vev_cp[i], cudaEventDisableTiming);
            cudaEventCreateWithFlags(&s_vev_done[i], cudaEventDisableTiming);
        }
    }
    // своя неблокирующая очередь: не сериализуется с синхронными копиями загрузчика модели (legacy-очередь)
    if (!st) st = s_vcs;

    int dev = 0, n_sm = 40;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, dev);

    s_full_key = nullptr; s_full_n = 0;
    bool full = false;
    {
        const size_t need = (size_t)n_samples * sizeof(float);
        size_t fr = 0, tot = 0;
        if (s_full_cap >= need) full = true;
        else if (cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr > need + ((size_t)3584 << 20)) {
            if (s_d_full) cudaFree(s_d_full);
            s_d_full = nullptr; s_full_cap = 0;
            if (cudaMalloc(&s_d_full, need) == cudaSuccess) { s_full_cap = need; full = true; }
        }
    }
    // буферы блоков (2 x 269 МБ) — только без копии всего аудио на GPU
    if (!full && !s_d_smp && cudaMalloc(&s_d_smp, 2 * smp_half * sizeof(float)) != cudaSuccess) return false;
    if (pcm && !full) {   // PCM16 — только через копию на GPU
        fprintf(stderr, "[Wispher-Custom] VAD PCM16: нет запаса VRAM под копию аудио (%.0f МБ) — float-путь\n", n_samples * 4.0 / 1048576.0);
        return false;
    }
    if (pcm && !s_d_i16 && cudaMalloc(&s_d_i16, WVAD_RING * (size_t)WVAD_I16_CH * sizeof(short)) != cudaSuccess) return false;
    if (!s_ev_cpy[0]) {
        for (int i = 0; i < WVAD_RING; ++i) {
            cudaEventCreateWithFlags(&s_ev_cpy[i], cudaEventDisableTiming);
            cudaEventCreateWithFlags(&s_ev_conv[i], cudaEventDisableTiming);
        }
    }
    int i16_ci = 0;   // номер куска PCM16 (слот кольца i16_ci % WVAD_RING)
    // копии аудио через два pinned-буфера в своей очереди: в очереди перевода они стояли бы за ядрами VAD (ожидание 208 мс)
    wpp_pipe pp;
    const bool use_pp = full && pp.begin(pcm ? (size_t)WVAD_I16_CH * sizeof(short) : ((size_t)8 << 20));
    long long copied = 0;   // full: отсчёты [0, copied) уже поставлены в очередь копирования
    // диагностика (WHISPER_TIMELINE): длительность копий на стороне GPU — первая и последняя копия в очереди pp.st
    cudaEvent_t tq0 = nullptr, tq1 = nullptr, tq_first = nullptr;
    if (tl && use_pp) {
        cudaEventCreate(&tq0); cudaEventCreate(&tq1); cudaEventCreate(&tq_first);
        cudaEventRecord(tq0, pp.st);
    }
    bool tq_first_done = false;
    tl_mark(1);

    int k = 0;
    for (long long b0 = 0; b0 < n_chunks; b0 += WVAD_BLK, k ^= 1) {
        const long long b1  = std::min<long long>(b0 + WVAD_BLK, n_chunks);
        const long long c0  = std::max<long long>(0, b0 - WVAD_WU);    // первое окно признаков (с прогревом)
        const int n_loc = (int)(b1 - c0), out0 = (int)(b0 - c0);
        // отсчёты блока на устройство (хвост за n_samples — нули в ядре); буфер k свободен после признаков блока i-2
        const long long s_beg = c0 * WVAD_W, s_end = std::min<long long>(b1 * WVAD_W, n_samples);
        float * buf = full ? s_d_full + s_beg : s_d_smp + k * smp_half;
        if (full && pcm) {
            // куски по WVAD_I16_CH (границы кратны куску — выход выровнен): копия int16 -> перевод во float в s_d_full
            while (copied < s_end) {
                const int len = (int)std::min<long long>(WVAD_I16_CH, n_samples - copied);
                const int j = i16_ci % WVAD_RING;
                short * db = s_d_i16 + (size_t)j * WVAD_I16_CH;
                if (use_pp) {
                    cudaStreamWaitEvent(pp.st, s_ev_conv[j], 0);   // слот свободен после перевода куска i-RING
                    if (!pp.host_to_dev(pcm + copied, db, (size_t)len * sizeof(short))) return false;
                    if (tq_first && !tq_first_done) { cudaEventRecord(tq_first, pp.st); tq_first_done = true; }
                    cudaEventRecord(s_ev_cpy[j], pp.st);
                    cudaStreamWaitEvent(s_vcp, s_ev_cpy[j], 0);
                } else {
                    cudaStreamWaitEvent(s_vcp, s_ev_conv[j], 0);
                    if (cudaMemcpyAsync(db, pcm + copied, (size_t)len * sizeof(short), cudaMemcpyHostToDevice, s_vcp) != cudaSuccess) return false;
                }
                wvad_i16_to_f32_kernel<<<(len / 4 + 255) / 256 + 1, 256, 0, s_vcp>>>(db, s_d_full + copied, len);
                cudaEventRecord(s_ev_conv[j], s_vcp);
                copied += len; ++i16_ci;
            }
        } else if (full) {
            if (s_end > copied) {
                const size_t nb = (size_t)(s_end - copied) * sizeof(float);
                if (use_pp) {
                    if (!pp.host_to_dev(samples + copied, s_d_full + copied, nb)) return false;
                    cudaEventRecord(s_ev_cpy[0], pp.st);
                    cudaStreamWaitEvent(s_vcp, s_ev_cpy[0], 0);
                } else if (cudaMemcpyAsync(s_d_full + copied, samples + copied, nb, cudaMemcpyHostToDevice, s_vcp) != cudaSuccess) return false;
            }
            copied = std::max(copied, s_end);
        } else {
            cudaStreamWaitEvent(s_vcp, s_vev_done[k], 0);
            if (cudaMemcpyAsync(buf, samples + s_beg, (size_t)(s_end - s_beg) * sizeof(float), cudaMemcpyHostToDevice, s_vcp) != cudaSuccess) return false;
        }
        cudaEventRecord(s_vev_cp[k], s_vcp);
        cudaStreamWaitEvent(st, s_vev_cp[k], 0);
        wvad_feat_kernel<<<(n_loc + WVAD_CH - 1) / WVAD_CH, 256, 0, st>>>(buf, n_samples - s_beg, 0, n_loc, s_w, s_d_G);
        cudaEventRecord(s_vev_done[k], st);
        // сегменты: ~2 CTA-волны на SM не нужны (1 CTA/SM) — берём n_sm сегментов, но не короче 4*WU
        const int n_out = (int)(b1 - b0);
        int n_seg = std::max(1, std::min(n_sm, n_out / (4 * WVAD_WU)));
        const int seg_len = (n_out + n_seg - 1) / n_seg;
        n_seg = (n_out + seg_len - 1) / seg_len;
        wvad_lstm_kernel<<<n_seg, 512, 0, st>>>(s_d_G, n_loc, out0, seg_len, s_w.whh, s_w.wf, s_w.bf, s_d_prb + b0);
    }
    if (use_pp && tl) fprintf(stderr, "[Wispher-Custom] VAD копии: ожидание буфера %.1f мс, заполнение %.1f мс\n", pp.t_wait_ms, pp.t_fill_ms);
    if (use_pp) pp.sync();   // все копии аудио на GPU завершены — шина свободна для блобов
    if (tq1) {
        cudaEventRecord(tq1, pp.st); cudaEventSynchronize(tq1);
        float g_all = 0.f, g_first = 0.f;
        cudaEventElapsedTime(&g_all, tq0, tq1); cudaEventElapsedTime(&g_first, tq0, tq_first);
        const auto wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        fprintf(stderr, "[Wispher-Custom] VAD копии на GPU: всё %.1f мс (%.2f ГБ/с), первая %.2f мс; с начала VAD %.1f мс\n",
                g_all, copied * 2.0 / 1e6 / g_all, g_first, wall);
        cudaEventDestroy(tq0); cudaEventDestroy(tq1); cudaEventDestroy(tq_first);
    }
    h2d.off();
    if (cudaMemcpyAsync(probs, s_d_prb, (size_t)n_chunks * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
    tl_mark(2);
    const cudaError_t e = cudaStreamSynchronize(st);
    tl_mark(3);
    if (tl) fprintf(stderr, "[Wispher-Custom] VAD этапы: веса %.1f, выделения %.1f, постановка блоков (копии) %.1f, ожидание GPU %.1f мс\n",
                    tl_ms[0], tl_ms[1], tl_ms[2], tl_ms[3]);
    if (e != cudaSuccess) { fprintf(stderr, "[Wispher-Custom] VAD: ошибка CUDA %s\n", cudaGetErrorString(e)); return false; }
    if (full) { s_full_key = samples; s_full_n = n_samples; }   // PCM16: ключ nullptr до whisper_cuda_vad_rekey
    // кольцо int16 (64 МБ) освобождается вместе с копией аудио (whisper_cuda_vad_release_samples): cudaFree здесь
    // неявно синхронизирует устройство и задерживал поток VAD на критическом пути
    return true;
}

extern "C" bool whisper_cuda_vad_probs(const float * samples, int n_samples, const whisper_cuda_vad_weights * w,
                                       float * probs, int n_chunks, void * stream_ptr) {
    return samples && wvad_probs_impl(samples, nullptr, n_samples, w, probs, n_chunks, stream_ptr);
}

extern "C" bool whisper_cuda_vad_probs_pcm16(const short * pcm, int n_samples, const whisper_cuda_vad_weights * w,
                                             float * probs, int n_chunks) {
    return pcm && wvad_probs_impl(nullptr, pcm, n_samples, w, probs, n_chunks, nullptr);
}

extern "C" void whisper_cuda_vad_rekey(const float * key, int n_samples) {
    if (s_d_full && !s_full_key && s_full_n == n_samples && n_samples > 0) s_full_key = key;
}

extern "C" void whisper_cuda_h2d_gate_wait(int max_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    while (s_h2d_busy.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(max_ms)) {
        std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
}

extern "C" const float * whisper_cuda_vad_device_samples_n(int n_samples) {
    return (s_d_full && n_samples > 0 && n_samples == s_full_n) ? s_d_full : nullptr;
}

extern "C" const float * whisper_cuda_vad_device_samples(const float * key, int n_samples) {
    return (key && key == s_full_key && n_samples == s_full_n) ? s_d_full : nullptr;
}

extern "C" void whisper_cuda_vad_release_samples(void) {
    if (s_d_i16) { cudaFree(s_d_i16); s_d_i16 = nullptr; }
    if (s_d_full) cudaFree(s_d_full);
    s_d_full = nullptr; s_full_cap = 0; s_full_key = nullptr; s_full_n = 0;
}
