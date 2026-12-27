// [Wispher-Custom] architectures/vega/enc_ln_fwht.cpp — LN (только нормализация, γ/β свёрнуты в веса) + блочный Адамар H256 + запись A в раскладку
// GEMM Vega: A[M/8][K/2][8] dword = half2(k чёт, k нечёт). Блок = 8 wave (512 нитей) = 8 соседних строк (m0..m0+7), wave64: lane держит
// по 4 элемента блока H256 (индекс = lane + 64*j), butterfly: шаги 64,128 — в регистрах, шаги 1..32 — __shfl_xor.
// Сборка: hipcc -O3 --offload-arch=gfx90c enc_ln_fwht.cpp -o enc_ln_fwht   (самотест против эталона на CPU в double)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("HIP err %s line %d\n", hipGetErrorString(e), __LINE__); exit(1); } } while (0)
#define KD 1280                       // ширина модели
#define NB 5                          // блоков H256 на строку

__device__ __forceinline__ float wsum(float v) { for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o); return v; }

// X: fp16 [M][KD] (остаточный поток), A: [M/8][KD/2][8] dword. M кратно 8.
template <bool LN>
__global__ void __launch_bounds__(512) ln_fwht_pack(const __half* __restrict__ X, uint32_t* __restrict__ A, int M, float eps) {
    __shared__ uint32_t sA[5280];                                        // [640][8] + паддинг +1 dword на каждые 4 kp против конфликтов банков
    const int wid = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int m = blockIdx.x * 8 + wid;
    const bool active = (m < M);
    float x[NB][4]; float s = 0.f;
    if (active) {
        const __half* xr = X + (size_t)m * KD;
#pragma unroll
        for (int b = 0; b < NB; b++)
#pragma unroll
            for (int j = 0; j < 4; j++) { x[b][j] = __half2float(xr[b * 256 + lane + 64 * j]); s += x[b][j]; }
        float inv = 0.0625f;                                             // 1/sqrt(256) Адамара
        if (LN) {
            const float mean = wsum(s) * (1.0f / KD);
            float v = 0.f;
#pragma unroll
            for (int b = 0; b < NB; b++)
#pragma unroll
                for (int j = 0; j < 4; j++) { x[b][j] -= mean; v += x[b][j] * x[b][j]; }
            inv *= rsqrtf(wsum(v) * (1.0f / KD) + eps);                   // + нормализация LN
        }
#pragma unroll
        for (int b = 0; b < NB; b++) {
            float* r = x[b];
#pragma unroll
            for (int j = 0; j < 4; j++) r[j] *= inv;
            { float a = r[0], c = r[1], d = r[2], e = r[3]; r[0] = a + c; r[1] = a - c; r[2] = d + e; r[3] = d - e; }   // шаг 64 (бит 6)
            { float a = r[0], c = r[2], d = r[1], e = r[3]; r[0] = a + c; r[2] = a - c; r[1] = d + e; r[3] = d - e; }   // шаг 128 (бит 7)
#pragma unroll
            for (int o = 1; o < 64; o <<= 1) {                                                                           // шаги 1..32 между lane
                const bool up = (lane & o) != 0;
#pragma unroll
                for (int j = 0; j < 4; j++) { const float p = __shfl_xor(r[j], o); r[j] = up ? (p - r[j]) : (r[j] + p); }
            }
        }
        // укладка в LDS без конфликтов банков перед коалесцированной записью в глобальную память
#pragma unroll
        for (int b = 0; b < NB; b++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float pr = __shfl_xor(x[b][j], 1);
                if ((lane & 1) == 0) {
                    const int kp = b * 128 + (lane >> 1) + 32 * j;
                    __half2 h = __floats2half2_rn(x[b][j], pr);
                    uint32_t u; memcpy(&u, &h, 4);
                    sA[kp * 8 + (kp >> 2) + wid] = u;
                }
            }
    }
    __syncthreads();
    uint32_t* Ablk = A + (size_t)blockIdx.x * 5120;
#pragma unroll
    for (int i = threadIdx.x; i < 5120; i += 512) {
        const int kp = i >> 3, w = i & 7;
        if (blockIdx.x * 8 + w < M) Ablk[i] = sA[kp * 8 + (kp >> 2) + w];
    }
}

// GELU (tanh) + запись A для FC2: K' = 6144 = [4096 обычных | 1024 хвост (hi-проход) | 1024 хвост (lo-проход)], хвост — два раза одни и те же каналы.
// Y: fp16 [M][5120] (после bias FC1), A: [M/8][3072][8] dword.
__device__ __forceinline__ float gelu_t(float x) { const float c = 0.7978845608028654f; return 0.5f * x * (1.f + tanhf(c * (x + 0.044715f * x * x * x))); }
__global__ void __launch_bounds__(256) gelu_pack(const __half* __restrict__ Y, uint32_t* __restrict__ A, int M) {
    const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;               // индекс (m, kp): kp быстрый
    const int kp = idx % 3072, m = idx / 3072;
    if (m >= M) return;
    int k = 2 * kp;                                                          // колонка K'
    int src = k < 4096 ? k : (k < 5120 ? k : k - 1024);                      // колонка Y; хвост lo повторяет 4096..5119
    const __half2 y = *(const __half2*)&Y[(size_t)m * 5120 + src];
    __half2 g = __floats2half2_rn(gelu_t(__low2float(y)), gelu_t(__high2float(y)));
    uint32_t u; memcpy(&u, &g, 4);
    A[((size_t)(m >> 3) * 3072 + kp) * 8 + (m & 7)] = u;
}

#ifdef LN_SELFTEST
int main() {
    const int M = 1536;
    std::vector<__half> hX((size_t)M * KD); uint32_t rs = 7;
    for (auto& v : hX) { rs = rs * 1664525u + 1013904223u; float f = ((rs >> 8) & 0xFFFF) / 32768.0f - 1.0f; v = __float2half(f * 3.0f + 0.5f); }
    __half* dX; uint32_t* dA; CK(hipMalloc(&dX, hX.size() * 2)); CK(hipMalloc(&dA, (size_t)M * KD * 2)); CK(hipMemcpy(dX, hX.data(), hX.size() * 2, hipMemcpyHostToDevice));
    for (int w = 0; w < 3; w++) ln_fwht_pack<true><<<M / 8, 512>>>(dX, dA, M, 1e-5f);
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1)); CK(hipEventRecord(e0));
    for (int r = 0; r < 20; r++) ln_fwht_pack<true><<<M / 8, 512>>>(dX, dA, M, 1e-5f);
    CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1)); float ms; CK(hipEventElapsedTime(&ms, e0, e1)); ms /= 20;
    std::vector<uint32_t> hA((size_t)M * KD / 2); CK(hipMemcpy(hA.data(), dA, hA.size() * 4, hipMemcpyDeviceToHost));
    double e2 = 0, r2 = 0;
    for (int m = 0; m < M; m += 37) {
        double mean = 0, var = 0; for (int k = 0; k < KD; k++) mean += __half2float(hX[(size_t)m * KD + k]); mean /= KD;
        for (int k = 0; k < KD; k++) { double d = __half2float(hX[(size_t)m * KD + k]) - mean; var += d * d; } var /= KD;
        std::vector<double> y(KD); for (int k = 0; k < KD; k++) y[k] = (__half2float(hX[(size_t)m * KD + k]) - mean) / sqrt(var + 1e-5);
        for (int b = 0; b < NB; b++) for (int i = 0; i < 256; i++) {
            double acc = 0; for (int j = 0; j < 256; j++) acc += y[b * 256 + j] * ((__builtin_popcount(i & j) & 1) ? -1.0 : 1.0); acc /= 16.0;
            const int k = b * 256 + i; uint32_t u = hA[((size_t)(m >> 3) * (KD / 2) + (k >> 1)) * 8 + (m & 7)];
            __half2 h; memcpy(&h, &u, 4); const double got = (k & 1) ? __high2float(h) : __low2float(h);
            e2 += (got - acc) * (got - acc); r2 += acc * acc; } }
    printf("[Wispher-Custom] LN+FWHT256+упаковка: M=%d, отн. ошибка RMS = %.3e, %.3f мс (%.1f ГБ/с чтение+запись)\n", M, sqrt(e2 / r2), ms, (double)M * KD * 4 / (ms * 1e-3) / 1e9);
    return 0;
}
#endif
