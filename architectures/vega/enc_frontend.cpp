// [Wispher-Custom] architectures/vega/enc_frontend.cpp — фронтенд и финал энкодера Whisper на Vega 8 (gfx90c):
//   1) conv1_gelu: mel [nwin][128][3000] fp32 * W1 [1280][384] fp16 + b1 -> h1 [nwin][3000][1280] fp16 (tanh-GELU)
//   2) conv2_im2col_fwht_pack: h1 [nwin][3000][1280] -> im2col (s=2, k=3, pad=1) + H256 -> A[nwin*192][1920][8] для W4C1 GEMM
//   3) gelu_add_pe: dX [nwin*M][1280] fp16 = tanh-GELU(dX) + pe[m_loc][k] (хвост M>=1500 зануляется)
//   4) ln_post_f32: dX [nwin*M][1280] fp16 -> LayerNorm(w, b) -> out [nwin*1500][1280] fp32
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>

#ifndef CK
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("HIP err %s line %d\n", hipGetErrorString(e), __LINE__); exit(1); } } while (0)
#endif

__device__ __forceinline__ float gelu_f(float x) {
    const float c = 0.7978845608028654f;
    return 0.5f * x * (1.f + tanhf(c * (x + 0.044715f * x * x * x)));
}

__device__ __forceinline__ float wsum_f(float v) {
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o);
    return v;
}

// Сетка: (1280/64=20, (3000+63)/64=47, nwin), блок: 256 нитей (16x16: ty=t>>4, tx=t&15 -> 4 времени x 4 канала = 2 half2 на нить).
__global__ void __launch_bounds__(256) conv1_gelu(const float* __restrict__ mel, const __half* __restrict__ W1,
                                                  const float* __restrict__ b1, __half* __restrict__ out) {
    __shared__ __half Ms[128][68];
    __shared__ __half Ws[32][68];
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const int n0 = blockIdx.x * 64, t0 = blockIdx.y * 64, win = blockIdx.z;
    const float* mbase = mel + (size_t)win * 128 * 3000;

    // Загрузка окна mel: 128 каналов x 66 шагов времени [t0-1 .. t0+64]
    for (int idx = t; idx < 128 * 66; idx += 256) {
        const int c = idx / 66, tl = idx % 66;
        const int tg = t0 + tl - 1;
        Ms[c][tl] = (tg >= 0 && tg < 3000) ? __float2half(mbase[(size_t)c * 3000 + tg]) : __float2half(0.f);
    }

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;

    for (int tap = 0; tap < 3; tap++) {
        __half2 ah[4][2];
#pragma unroll
        for (int i = 0; i < 4; i++) ah[i][0] = ah[i][1] = __float2half2_rn(0.f);
        for (int cb = 0; cb < 4; cb++) {
            __syncthreads();
            const int nn = t >> 2, kk = (t & 3) * 8;
            const uint4 wv = *(const uint4*)&W1[(size_t)(n0 + nn) * 384 + tap * 128 + cb * 32 + kk];
            const __half* wh = reinterpret_cast<const __half*>(&wv);
#pragma unroll
            for (int u = 0; u < 8; u++) Ws[kk + u][nn] = wh[u];
            __syncthreads();
            const __half2* Wp = reinterpret_cast<const __half2*>(&Ws[0][tx * 4]);
#pragma unroll 4
            for (int k = 0; k < 32; k++) {
                const __half2 w0 = Wp[k * 34 + 0];
                const __half2 w1 = Wp[k * 34 + 1];
                const __half* mp = &Ms[cb * 32 + k][ty * 4 + tap];
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const __half2 mv = __half2half2(mp[i]);
                    ah[i][0] = __hfma2(mv, w0, ah[i][0]);
                    ah[i][1] = __hfma2(mv, w1, ah[i][1]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            acc[i][0] += __low2float(ah[i][0]);
            acc[i][1] += __high2float(ah[i][0]);
            acc[i][2] += __low2float(ah[i][1]);
            acc[i][3] += __high2float(ah[i][1]);
        }
    }

    float bv[4];
#pragma unroll
    for (int j = 0; j < 4; j++) bv[j] = b1[n0 + tx * 4 + j];
    __half* obase = out + (size_t)win * 3000 * 1280;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int tg = t0 + ty * 4 + i;
        if (tg < 3000) {
#pragma unroll
            for (int j = 0; j < 4; j++)
                obase[(size_t)tg * 1280 + n0 + tx * 4 + j] = __float2half(gelu_f(acc[i][j] + bv[j]));
        }
    }
}

// im2col (stride 2, k=3, pad=1) над h1 [nwin][3000][1280] + блочный H256 + запись в раскладку A[nwin*M/8][1920][8] (M=Mwin).
// Сетка: nwin * (Mwin / 8), блок: 512 нитей (8 wave64 -> 8 строк выхода m).
__global__ void __launch_bounds__(512) conv2_im2col_fwht_pack(const __half* __restrict__ h1, uint32_t* __restrict__ A, int Mwin, int L_act = 1500) {
    const int wid = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int m = blockIdx.x * 8 + wid;
    const int win = m / Mwin, mloc = m % Mwin;
    const __half* hbase = h1 + (size_t)win * 3000 * 1280;

    for (int tap = 0; tap < 3; tap++) {
        const int tin = 2 * mloc + tap - 1;
        const bool ok = (mloc < L_act) && (tin >= 0) && (tin < 3000);
        const __half* row = ok ? (hbase + (size_t)tin * 1280) : nullptr;
        float x[5][4];
#pragma unroll
        for (int b = 0; b < 5; b++)
#pragma unroll
            for (int j = 0; j < 4; j++)
                x[b][j] = ok ? (__half2float(row[b * 256 + lane + 64 * j]) * 0.0625f) : 0.f;

#pragma unroll
        for (int b = 0; b < 5; b++) {
            float* r = x[b];
            { float a = r[0], c = r[1], d = r[2], e = r[3]; r[0] = a + c; r[1] = a - c; r[2] = d + e; r[3] = d - e; }
            { float a = r[0], c = r[2], d = r[1], e = r[3]; r[0] = a + c; r[2] = a - c; r[1] = d + e; r[3] = d - e; }
#pragma unroll
            for (int o = 1; o < 64; o <<= 1) {
                const bool up = (lane & o) != 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float p = __shfl_xor(r[j], o);
                    r[j] = up ? (p - r[j]) : (r[j] + p);
                }
            }
        }
#pragma unroll
        for (int b = 0; b < 5; b++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float pr = __shfl_xor(x[b][j], 1);
                if ((lane & 1) == 0) {
                    const int k = tap * 1280 + b * 256 + lane + 64 * j;
                    __half2 h2v = __floats2half2_rn(x[b][j], pr);
                    uint32_t u; memcpy(&u, &h2v, 4);
                    A[((size_t)(m >> 3) * 1920 + (k >> 1)) * 8 + (m & 7)] = u;
                }
            }
    }
}

// GELU(tanh) + позиционное эмбеддинг pe[1500][1280]; строки mloc >= L_act обнуляются.
__global__ void __launch_bounds__(256) gelu_add_pe(__half* __restrict__ X, const float* __restrict__ pe, int Mwin, int nwin, int L_act = 1500) {
    const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    const size_t tot = (size_t)nwin * Mwin * 1280;
    if (idx >= tot) return;
    const int c = (int)(idx % 1280), m = (int)(idx / 1280), mloc = m % Mwin;
    X[idx] = (mloc < L_act) ? __float2half(gelu_f(__half2float(X[idx])) + pe[(size_t)mloc * 1280 + c]) : __float2half(0.f);
}

// Финальный LayerNorm с gamma/beta: X [nwin*Mwin][1280] fp16 -> out [nwin*L_act][1280] fp32.
// Сетка: (nwin*L_act + 7)/8, блок: 512 нитей (8 wave64 -> 8 строк по 1280).
__global__ void __launch_bounds__(512) ln_post_f32(const __half* __restrict__ X, const float* __restrict__ w,
                                                   const float* __restrict__ b, float* __restrict__ out, int Mwin, int nwin, int L_act = 1500) {
    const int wid = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int r = blockIdx.x * 8 + wid;
    if (r >= nwin * L_act) return;
    const int win = r / L_act, mloc = r % L_act;
    const __half* xr = X + ((size_t)win * Mwin + mloc) * 1280;
    float v[20], s = 0.f;
#pragma unroll
    for (int i = 0; i < 20; i++) { v[i] = __half2float(xr[i * 64 + lane]); s += v[i]; }
    const float mean = wsum_f(s) * (1.0f / 1280.0f);
    float var = 0.f;
#pragma unroll
    for (int i = 0; i < 20; i++) { v[i] -= mean; var += v[i] * v[i]; }
    const float inv = rsqrtf(wsum_f(var) * (1.0f / 1280.0f) + 1e-5f);
    float* dst = out + (size_t)r * 1280;
#pragma unroll
    for (int i = 0; i < 20; i++) {
        const int c = i * 64 + lane;
        dst[c] = v[i] * inv * w[c] + b[c];
    }
}
