#pragma once
// [Wispher-Custom] whisper/encoder/enc_calib.cuh — калибровка для GPTQ (scripts/ops/make_w4a4.py --gptq): на первом вызове
// энкодера для входа каждого GEMM слоя (QKV, Out, FC1 — INT8-путь; FC2 — вход после GELU; conv2 — im2col выхода conv1,
// путь W4A4) считаются H = XᵀX (fp32, cuBLAS) и Σx по строкам (с прореживанием до WENC_CALIB_ROWS строк) и пишутся в файл.
// Включение: WENC_CALIB=<файл>. Запись: i32 слой (conv2: -1), i32 узел (0 QKV, 1 Out, 2 FC1, 3 FC2, 4 conv2), i32 K, i32 строк,
//            f32 sum[K], f32 H[K*K]. Вход — как его видит GEMM INT8-пути (LN с γ/β, порядок каналов исходный).
// Включается ТОЛЬКО из whisper-encoder.cu (после enc_defs.cuh).

#include <cublas_v2.h>

static int      s_calib_state = -1;   // -1 — не проверено, 0 — выкл./готово, 1 — идёт (первый вызов энкодера)
static FILE   * s_calib_f = nullptr;
static half   * s_calib_X = nullptr;
static float  * s_calib_H = nullptr, * s_calib_sum = nullptr;
static size_t   s_calib_cap_x = 0, s_calib_cap_h = 0;
static cublasHandle_t s_calib_blas = nullptr;

static inline bool wenc_calib_on() {
    if (s_calib_state < 0) {
        const char * p = getenv("WENC_CALIB");
        s_calib_state = 0;
        if (p && *p) {
            s_calib_f = fopen(p, "wb");
            if (s_calib_f) { s_calib_state = 1; fprintf(stderr, "[Wispher-Custom] калибровка GPTQ -> %s\n", p); }
            else fprintf(stderr, "[Wispher-Custom] калибровка: не открыть %s\n", p);
        }
    }
    return s_calib_state == 1;
}

static inline void wenc_calib_done() {   // конец первого вызова энкодера
    if (s_calib_state == 1) {
        fclose(s_calib_f); s_calib_f = nullptr; s_calib_state = 0;
        fprintf(stderr, "[Wispher-Custom] калибровка GPTQ записана\n");
    }
}

// строка i -> строка M (шаг stride) тайловой INT8-раскладки Af (масштаб строки arow или группы 128 gin) -> X[i][K] half
__global__ static void wenc_calib_deq_kernel(const uint32_t * __restrict__ Af, const float * __restrict__ arow, const __half * __restrict__ gin,
                                             int K, int stride, half * __restrict__ X) {
    const int i = blockIdx.x, row = i * stride, mt = row >> 3, r8 = row & 7;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const uint32_t word = Af[((size_t)mt * (K / 16) + k / 16) * 32 + r8 * 4 + (k % 16) / 4];
        const int qv = (int8_t)(word >> (8 * (k & 3)));
        const float s = gin ? __half2float(gin[(size_t)row * (K / 128) + k / 128]) : arow[row];
        X[(size_t)i * K + k] = __float2half((float)qv * s);
    }
}

// conv2 (ядро 3, шаг 2, отступ 1): выход t окна w — строки 2t-1, 2t, 2t+1 выхода conv1 [окно][3000][1280]; K = [отвод 3][1280]
__global__ static void wenc_calib_im2col_kernel(const half * __restrict__ h1, int stride, half * __restrict__ X) {
    const int i = blockIdx.x, row = i * stride, w = row / 1500, t = row % 1500;
    for (int k = threadIdx.x; k < 3840; k += blockDim.x) {
        const int tap = k / 1280, ch = k % 1280, src = 2 * t - 1 + tap;
        X[(size_t)i * 3840 + k] = (src >= 0 && src < 3000) ? h1[((size_t)w * 3000 + src) * 1280 + ch] : __float2half(0.f);
    }
}

__global__ static void wenc_calib_colsum_kernel(const half * __restrict__ X, int Ms, int K, float * __restrict__ sum) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    float a = 0.f;
    for (int i = 0; i < Ms; ++i) a += __half2float(X[(size_t)i * K + k]);
    sum[k] = a;
}

static inline int wenc_calib_rows_cap() {
    static const int c = getenv("WENC_CALIB_ROWS") ? atoi(getenv("WENC_CALIB_ROWS")) : 24576;
    return c;
}

// X уже собран (Ms строк): H = XᵀX, Σx -> файл
static bool s_calib_emitted[33][5] = {};   // каждый узел — один раз (первый пакет), какой бы путь ни вызвал
static void wenc_calib_emit(int il, int node, int K, int Ms, cudaStream_t st) {
    if (!s_calib_blas) { cublasCreate(&s_calib_blas); }
    cublasSetStream(s_calib_blas, st);
    const float one = 1.f, zero = 0.f;
    // столбцовая раскладка: X[Ms][K] = A[K][Ms], H = A·Aᵀ
    cublasGemmEx(s_calib_blas, CUBLAS_OP_N, CUBLAS_OP_T, K, K, Ms, &one, s_calib_X, CUDA_R_16F, K, s_calib_X, CUDA_R_16F, K,
                 &zero, s_calib_H, CUDA_R_32F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    wenc_calib_colsum_kernel<<<(K + 255) / 256, 256, 0, st>>>(s_calib_X, Ms, K, s_calib_sum);
    std::vector<float> h((size_t)K * K), sm(K);
    cudaStreamSynchronize(st);
    cudaMemcpy(h.data(), s_calib_H, h.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(sm.data(), s_calib_sum, sm.size() * 4, cudaMemcpyDeviceToHost);
    const int32_t hd[4] = { il, node, K, Ms };
    fwrite(hd, 4, 4, s_calib_f); fwrite(sm.data(), 4, K, s_calib_f); fwrite(h.data(), 4, h.size(), s_calib_f);
    fflush(s_calib_f);
}

static bool wenc_calib_alloc(int Ms, int K) {
    const size_t nx = (size_t)Ms * K, nh = (size_t)K * K;
    if (nx > s_calib_cap_x) { if (s_calib_X) cudaFree(s_calib_X); if (cudaMalloc(&s_calib_X, nx * 2) != cudaSuccess) return false; s_calib_cap_x = nx; }
    if (nh > s_calib_cap_h) {
        if (s_calib_H) cudaFree(s_calib_H);
        if (s_calib_sum) cudaFree(s_calib_sum);
        if (cudaMalloc(&s_calib_H, nh * 4) != cudaSuccess || cudaMalloc(&s_calib_sum, (size_t)K * 4) != cudaSuccess) return false;
        s_calib_cap_h = nh;
    }
    return true;
}

// вход GEMM слоя il (узел node) в тайловой INT8-раскладке
static void wenc_calib_act(int il, int node, const uint32_t * Af, const float * arow, const __half * gin, int M, int K, cudaStream_t st) {
    if (!wenc_calib_on() || il < 0 || il >= 32 || s_calib_emitted[il][node]) return;
    s_calib_emitted[il][node] = true;
    const int cap = wenc_calib_rows_cap(), stride = (M + cap - 1) / cap, Ms = (M + stride - 1) / stride;
    if (!wenc_calib_alloc(Ms, K)) { fprintf(stderr, "[Wispher-Custom] калибровка: нет VRAM\n"); return; }
    wenc_calib_deq_kernel<<<Ms, 256, 0, st>>>(Af, arow, gin, K, stride, s_calib_X);
    wenc_calib_emit(il, node, K, Ms, st);
}

// вход conv2: выход conv1 время-мажор, B окон
static void wenc_calib_conv2(const half * h1, int B, cudaStream_t st) {
    if (!wenc_calib_on() || s_calib_emitted[32][4]) return;
    s_calib_emitted[32][4] = true;
    const int M = B * 1500, K = 3840, cap = wenc_calib_rows_cap(), stride = (M + cap - 1) / cap, Ms = (M + stride - 1) / stride;
    if (!wenc_calib_alloc(Ms, K)) { fprintf(stderr, "[Wispher-Custom] калибровка: нет VRAM\n"); return; }
    wenc_calib_im2col_kernel<<<Ms, 256, 0, st>>>(h1, stride, s_calib_X);
    wenc_calib_emit(-1, 4, K, Ms, st);
}
