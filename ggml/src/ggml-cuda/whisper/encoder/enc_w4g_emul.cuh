#pragma once
// [Wispher-Custom] whisper/encoder/enc_w4g_emul.cuh — ЭМУЛЯЦИЯ точности W4A4 в целевом формате (QuaRot/Atom-подобном) поверх INT8-пути.
// Веса: блоб W4G1 (scripts/ops/make_w4g.py) — W·H (блочный Адамар по K) в INT4 с fp16-масштабом на группу G; в рантайме
//       деквант -> H (обратный поворот, H симметрична и ортонормирована) -> INT8 на строку -> тайлы B8 строчного GEMM.
// Активации: x -> H (тот же блок) -> INT4 на группу G (amax*alpha/qmax) -> деквант -> H -> INT8 на строку.
// Итог эквивалентен Q4g(x·H) · Q4g(W·H)ᵀ с точностью до INT8-реквантования. Скорость не меняется (лишние проходы).
// Ручки: WENC_W4G_FILE — путь к блобу (WENC_W4G_FILE2 + WENC_W4G_KINDS2 — часть видов из второго блоба); WENC_W4G — маска узлов для весов, WENC_A4G — для активаций
//        (1 QKV, 2 Out, 4 FC1, 8 FC2); WENC_A4G_ALPHA — клиппинг активаций (1.0); WENC_A4G_G — группа активаций (128);
//        WENC_A4G_BITS — разрядность активаций (4; 8 = проверка тракта без потерь).
// Включается ТОЛЬКО из whisper-encoder.cu (после enc_h4_emul.cuh: использует wh4_fwht, wh4_block_amax).

#include <cstdio>
#include <vector>
#include <algorithm>

static inline int wenc_w4g_mask() { static const int m = getenv("WENC_W4G") ? atoi(getenv("WENC_W4G")) : 0; return m; }
static inline int wenc_a4g_mask() { static const int m = getenv("WENC_A4G") ? atoi(getenv("WENC_A4G")) : 0; return m; }
static inline float wenc_a4g_alpha() { static const float a = getenv("WENC_A4G_ALPHA") ? (float)atof(getenv("WENC_A4G_ALPHA")) : 1.0f; return a; }
static inline int wenc_a4g_g()    { static const int g = getenv("WENC_A4G_G") ? atoi(getenv("WENC_A4G_G")) : 128; return g; }
static inline int wenc_a4g_pow2() { static const int p = getenv("WENC_A4G_POW2") ? atoi(getenv("WENC_A4G_POW2")) : 0; return p; } // 1 — 2^-e, U>1 — целый множитель u/U к масштабу строки
static inline int wenc_a4g_bits() { static const int b = getenv("WENC_A4G_BITS") ? atoi(getenv("WENC_A4G_BITS")) : 4; return b; }

struct wenc_w4g_t { const uint8_t * q = nullptr; const __half * s = nullptr; int N = 0, K = 0, hb = 0, G = 0; };
static wenc_w4g_t s_w4g[32][6];

// Чтение одного блоба W4G1 в VRAM; берутся только тензоры видов из kmask (бит = вид: 0 q,1 k,2 v,3 out,4 fc1,5 fc2).
static bool wenc_w4g_load_file(const char * path, int kmask) {
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[Wispher-Custom] W4G: не открыть %s\n", path); return false; }
    char magic[4]; uint32_t nt = 0, G = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "W4G1", 4) != 0 || fread(&nt, 4, 1, f) != 1 || fread(&G, 4, 1, f) != 1) { fclose(f); return false; }
    std::vector<uint8_t> all;
    struct ent { uint32_t layer, kind, N, K, hb; size_t off_q, off_s; };
    std::vector<ent> ents;
    for (uint32_t i = 0; i < nt; ++i) {
        ent e; uint32_t h[5];
        if (fread(h, 4, 5, f) != 5) { fclose(f); return false; }
        e.layer = h[0]; e.kind = h[1]; e.N = h[2]; e.K = h[3]; e.hb = h[4];
        const size_t nq = (size_t)e.N * e.K / 2, ns = (size_t)e.N * (e.K / G) * 2;
        if (e.kind < 6 && !((kmask >> e.kind) & 1)) { fseek(f, (long)(nq + ns), SEEK_CUR); continue; }   // вид не нужен
        e.off_q = all.size(); all.resize(all.size() + nq);
        if (fread(all.data() + e.off_q, 1, nq, f) != nq) { fclose(f); return false; }
        e.off_s = all.size(); all.resize(all.size() + ns);
        if (fread(all.data() + e.off_s, 1, ns, f) != ns) { fclose(f); return false; }
        ents.push_back(e);
    }
    fclose(f);
    uint8_t * d = nullptr;
    if (cudaMalloc(&d, all.size()) != cudaSuccess) { fprintf(stderr, "[Wispher-Custom] W4G: нет VRAM (%zu МБ)\n", all.size() >> 20); return false; }
    cudaMemcpy(d, all.data(), all.size(), cudaMemcpyHostToDevice);
    for (const auto & e : ents) {
        if (e.layer >= 32 || e.kind >= 6) continue;
        s_w4g[e.layer][e.kind] = { d + e.off_q, (const __half *)(d + e.off_s), (int)e.N, (int)e.K, (int)e.hb, (int)G };
    }
    fprintf(stderr, "[Wispher-Custom] W4G: %s — %zu тензоров (маска видов 0x%x), G=%u, %zu МБ VRAM\n", path, ents.size(), kmask, G, all.size() >> 20);
    return true;
}

// Загрузка (один раз). WENC_W4G_FILE — основной блоб; WENC_W4G_FILE2 + WENC_W4G_KINDS2 (маска видов) — виды из второго
// блоба со своей группой G (например, FC2 с G=32 при остальных G=64). Возвращает false, если основного файла нет.
static bool wenc_w4g_load() {
    static int state = -1;
    if (state >= 0) return state == 1;
    state = 0;
    const char * path = getenv("WENC_W4G_FILE");
    if (!path) { fprintf(stderr, "[Wispher-Custom] WENC_W4G/WENC_A4G без WENC_W4G_FILE\n"); return false; }
    const char * path2 = getenv("WENC_W4G_FILE2");
    const int k2 = (path2 && getenv("WENC_W4G_KINDS2")) ? atoi(getenv("WENC_W4G_KINDS2")) : 0;
    if (!wenc_w4g_load_file(path, 0x3F & ~k2)) return false;
    if (k2 && !wenc_w4g_load_file(path2, k2)) return false;
    state = 1;
    return true;
}

// Веса: строка n блоба -> деквант -> H -> INT8 на строку -> B8 (тайлы [n/128][k/64][128][64]) строки n_off+n
__global__ static void wenc_w4g_w_kernel(const uint8_t * __restrict__ q, const __half * __restrict__ sc,
                                         uint8_t * __restrict__ B8, float * __restrict__ snb, int N, int K, int G, int hb, int n_off) {
    extern __shared__ float wg_v[];
    const int nl = blockIdx.x;
    if (nl >= N) return;
    const int n = n_off + nl;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const uint8_t b = q[(size_t)nl * (K / 2) + k / 2];
        const int e = (k & 1) ? ((int)(b >> 4) ^ 8) - 8 : ((int)(b & 0xF) ^ 8) - 8;   // знаковые 4 бита
        wg_v[k] = (float)e * __half2float(sc[(size_t)nl * (K / G) + k / G]);
    }
    __syncthreads();
    wh4_fwht(wg_v, K, hb);
    float m = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) m = fmaxf(m, fabsf(wg_v[k]));
    const float amax = wh4_block_amax(m);
    const float inv = amax > 0.f ? 127.0f / amax : 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const size_t idx = ((size_t)(n / 128) * (K / 64) + k / 64) * (128 * 64) + (size_t)(n % 128) * 64 + (k % 64);
        B8[idx] = (uint8_t)(int8_t)max(-127, min(127, __float2int_rn(wg_v[k] * inv)));
    }
    if (threadIdx.x == 0) snb[n] = amax > 0.f ? amax / 127.0f : 1.0f;
}

// Активации (фрагменты m8n8k16 в Af): вход — масштаб строки arow или групповой gin (половинки, группа 128);
// выход — INT8 на строку в Af + arow (и, если gout, тот же масштаб во все группы gout).
__global__ static void wenc_w4g_a_kernel(uint32_t * __restrict__ Af, float * __restrict__ arow, const __half * __restrict__ gin,
                                         __half * __restrict__ gout, int M, int K, int hb, int G, float alpha, float qmax, int pow2,
                                         const uint8_t * __restrict__ omask, int ohb) {
    extern __shared__ float wg_v[];
    float * wg_o = wg_v + K;   // выбросные значения (режим ohb > 1: поворот остальных каналов)
    const int row = blockIdx.x;
    if (row >= M) return;
    const int mt = row >> 3, r8 = row & 7;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const uint32_t word = Af[((size_t)mt * (K / 16) + k / 16) * 32 + r8 * 4 + (k % 16) / 4];
        const int qv = (int8_t)(word >> (8 * (k & 3)));
        const float s = gin ? __half2float(gin[(size_t)row * (K / 128) + k / 128]) : arow[row];
        wg_v[k] = (float)qv * s;
    }
    __syncthreads();
    if (omask && ohb > 1) {
        // выбросы откладываем, остальные каналы поворачиваем блоком ohb (выбросы = 0 внутри поворота)
        for (int k = threadIdx.x; k < K; k += blockDim.x) { const bool o = omask[k]; wg_o[k] = o ? wg_v[k] : 0.f; if (o) wg_v[k] = 0.f; }
        __syncthreads();
        hb = ohb; omask = nullptr;
    }
    const bool restore = (ohb > 1 && hb == ohb);
    wh4_fwht(wg_v, K, hb);
    // максимум строки после поворота (для pow2-режима)
    float rmax = 0.f;
    if (pow2) { float mm = 0.f; for (int k = threadIdx.x; k < K; k += blockDim.x) if (!omask || !omask[k]) mm = fmaxf(mm, fabsf(wg_v[k])); rmax = wh4_block_amax(mm); }
    // INT4 (или qmax) на группу G: варп на группу
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int g = wid; g < K / G; g += nw) {
        float m = 0.f;
        for (int e = lane; e < G; e += 32) if (!omask || !omask[g * G + e]) m = fmaxf(m, fabsf(wg_v[g * G + e]));   // выбросные каналы — вне группы
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float a = m * alpha;
        if (pow2 > 1) {
            // масштаб группы = масштаб строки * u/U, u — целое 1..U (pow2 = U): в ядре — целочисленный множитель частичной суммы
            const float r = rmax * alpha;
            if (r > 0.f) a = r * fminf((float)pow2, fmaxf(1.f, ceilf(a * (float)pow2 / r))) / (float)pow2;
        } else if (pow2) {
            // масштаб группы = масштаб строки * 2^-e (e = 0..7): в ядре — сдвиг INT32-частичной суммы
            const float r = rmax * alpha;
            int e = 0;
            while (e < 7 && a > 0.f && a * (float)(1 << (e + 1)) <= r) ++e;
            a = r / (float)(1 << e);
        }
        const float s = a > 0.f ? a / qmax : 1.0f, inv = a > 0.f ? qmax / a : 0.f;
        for (int e = lane; e < G; e += 32) {
            if (omask && omask[g * G + e]) continue;   // выбросный канал остаётся INT8
            const float x = wg_v[g * G + e];
            wg_v[g * G + e] = fmaxf(-qmax - 1.f, fminf(qmax, rintf(x * inv))) * s;
        }
    }
    __syncthreads();
    wh4_fwht(wg_v, K, hb);
    if (restore) { for (int k = threadIdx.x; k < K; k += blockDim.x) wg_v[k] += wg_o[k]; __syncthreads(); }
    float m = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) m = fmaxf(m, fabsf(wg_v[k]));
    const float amax = wh4_block_amax(m);
    const float inv = amax > 0.f ? 127.0f / amax : 0.f;
    for (int kc = threadIdx.x; kc < K / 4; kc += blockDim.x) {
        const int k = kc * 4;
        uint32_t o = 0;
        #pragma unroll
        for (int b = 0; b < 4; ++b) o |= (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(wg_v[k + b] * inv))) << (8 * b);
        Af[((size_t)mt * (K / 16) + k / 16) * 32 + r8 * 4 + (k % 16) / 4] = o;
    }
    const float ns = amax > 0.f ? amax / 127.0f : 1.0f;
    if (threadIdx.x == 0) arow[row] = ns;
    if (gout) for (int g = threadIdx.x; g < K / 128; g += blockDim.x) gout[(size_t)row * (K / 128) + g] = __float2half(ns);
}

static inline int wenc_w4g_hb(int K) { int hb = 1; while (K % (hb * 2) == 0 && hb * 2 <= 1024) hb *= 2; return hb; }

// Подменить тайлы B8/snb весами блоба: kinds — подряд идущие матрицы (QKV = {0,1,2})
static inline void wenc_w4g_weights(int il, const int * kinds, int nk, uint8_t * B8, float * snb, cudaStream_t st) {
    if (!wenc_w4g_load()) return;
    int n_off = 0;
    for (int i = 0; i < nk; ++i) {
        const wenc_w4g_t & t = s_w4g[il][kinds[i]];
        if (!t.q) return;
        if (t.K * sizeof(float) > 48 * 1024) cudaFuncSetAttribute(wenc_w4g_w_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, t.K * (int)sizeof(float));
        wenc_w4g_w_kernel<<<t.N, 256, t.K * sizeof(float), st>>>(t.q, t.s, B8, snb, t.N, t.K, t.G, t.hb, n_off);
        n_off += t.N;
    }
    // отладка: WENC_W4G_DUMP=<слой> — сброс B8 и snb этого слоя в scratch/w4g_dump_<kind>.bin
    static const int s_dump = getenv("WENC_W4G_DUMP") ? atoi(getenv("WENC_W4G_DUMP")) : -1;
    if (il == s_dump) {
        const size_t nb = (size_t)n_off * s_w4g[il][kinds[0]].K;
        std::vector<uint8_t> hb8(nb); std::vector<float> hs(n_off);
        cudaStreamSynchronize(st);
        cudaMemcpy(hb8.data(), B8, nb, cudaMemcpyDeviceToHost);
        cudaMemcpy(hs.data(), snb, n_off * sizeof(float), cudaMemcpyDeviceToHost);
        char fn[256]; snprintf(fn, sizeof(fn), "scratch/w4g_dump_%d.bin", kinds[0]);
        if (FILE * f = fopen(fn, "wb")) { fwrite(hb8.data(), 1, nb, f); fwrite(hs.data(), 4, n_off, f); fclose(f); }
    }
}

// q4 = false: только перевод группового масштаба в строчный (INT8, qmax 127) — для FC2 с W4G-весами без A4G
// блок Адамара активаций узла = блок весов узла из блоба (если загружен), иначе по умолчанию
static inline int wenc_w4g_node_hb(int il, int kind, int K) {
    if (getenv("WENC_W4G_FILE") && wenc_w4g_load() && s_w4g[il][kind].q) return s_w4g[il][kind].hb;
    return wenc_w4g_hb(K);
}
static inline void wenc_w4g_act(uint32_t * Af, float * arow, const __half * gin, __half * gout, int M, int K, bool q4, cudaStream_t st, int hb = 0,
                                int G = 0, int pow2 = -1, const uint8_t * omask = nullptr, int ohb = 0) {
    const float qmax = q4 ? (float)((1 << (wenc_a4g_bits() - 1)) - 1) : 127.0f;
    const size_t shm = (size_t)K * sizeof(float) * (ohb > 1 ? 2 : 1);
    if (shm > 48 * 1024) cudaFuncSetAttribute(wenc_w4g_a_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm);
    wenc_w4g_a_kernel<<<M, 256, shm, st>>>(Af, arow, gin, gout, M, K, hb ? hb : wenc_w4g_hb(K), G ? G : wenc_a4g_g(), wenc_a4g_alpha(), qmax,
                                                         q4 ? (pow2 >= 0 ? pow2 : wenc_a4g_pow2()) : 0, q4 ? omask : nullptr, (q4 && omask) ? ohb : 0);
}

// ---- FC2: выбросные каналы входа (выход GELU) остаются INT8, остальные — INT4 (Atom-подобно) ----
// WENC_FC2_OUTL=k — число выбросных каналов на слой (0 — выкл.); WENC_FC2_G / WENC_FC2_POW2 — группа и 2^e для FC2 (POW2=U>1 — целый множитель u/U).
// Калибровка: по первому вызову слоя (первый пакет окон) — k каналов с наибольшим max|x|; дальше маска статична.
static inline int wenc_fc2_outl() { static const int k = getenv("WENC_FC2_OUTL") ? atoi(getenv("WENC_FC2_OUTL")) : 0; return k; }
static inline int wenc_fc2_g()    { static const int g = getenv("WENC_FC2_G") ? atoi(getenv("WENC_FC2_G")) : 0; return g; }
static inline int wenc_fc2_rot()  { static const int r = getenv("WENC_FC2_ROT") ? atoi(getenv("WENC_FC2_ROT")) : 0; return r; }
static inline int wenc_fc2_pow2() { static const int p = getenv("WENC_FC2_POW2") ? atoi(getenv("WENC_FC2_POW2")) : -1; return p; }

__global__ static void wenc_w4g_chmax_kernel(const uint32_t * __restrict__ Af, const __half * __restrict__ gin, int M, int K, float * __restrict__ cmax) {
    const int k = blockIdx.y * blockDim.x + threadIdx.x;
    if (k >= K) return;
    const int r0 = blockIdx.x * 64, r1 = min(M, r0 + 64);
    float m = 0.f;
    for (int row = r0; row < r1; ++row) {
        const uint32_t word = Af[((size_t)(row >> 3) * (K / 16) + k / 16) * 32 + (row & 7) * 4 + (k % 16) / 4];
        const int qv = (int8_t)(word >> (8 * (k & 3)));
        m = fmaxf(m, fabsf((float)qv * __half2float(gin[(size_t)row * (K / 128) + k / 128])));
    }
    atomicMax((int *)&cmax[k], __float_as_int(m));   // m >= 0: порядок int совпадает с float
}

static const uint8_t * wenc_fc2_omask(int il, const uint32_t * Af, const __half * gin, int M, int K, cudaStream_t st) {
    static uint8_t * s_om[32] = {};
    const int kout = wenc_fc2_outl();
    if (kout <= 0 || il < 0 || il >= 32) return nullptr;
    if (s_om[il]) return s_om[il];
    float * d_cmax = nullptr;
    cudaMalloc(&d_cmax, K * sizeof(float));
    cudaMemsetAsync(d_cmax, 0, K * sizeof(float), st);
    wenc_w4g_chmax_kernel<<<dim3((M + 63) / 64, (K + 255) / 256), 256, 0, st>>>(Af, gin, M, K, d_cmax);
    std::vector<float> h(K);
    cudaMemcpyAsync(h.data(), d_cmax, K * sizeof(float), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    cudaFree(d_cmax);
    std::vector<int> idx(K);
    for (int i = 0; i < K; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + std::min(kout, K), idx.end(), [&](int a, int b) { return h[a] > h[b]; });
    std::vector<uint8_t> mask(K, 0);
    for (int i = 0; i < std::min(kout, K); ++i) mask[idx[i]] = 1;
    float med = 0.f; { std::vector<float> t = h; std::nth_element(t.begin(), t.begin() + K / 2, t.end()); med = t[K / 2]; }
    if (il == 0 || il == 16 || il == 31)
        fprintf(stderr, "[Wispher-Custom] FC2 слой %d: выбросов %d, max %.2f, k-й %.2f, медиана %.3f\n", il, kout, h[idx[0]], h[idx[std::min(kout, K) - 1]], med);
    // WENC_FC2_OMASK_DUMP=<файл> — дописать строку «слой idx...» (выбросные каналы по убыванию max|x|) для офлайн-конвертера W4A4
    if (const char * dp = getenv("WENC_FC2_OMASK_DUMP")) {
        if (FILE * fo = fopen(dp, il == 0 ? "w" : "a")) {
            fprintf(fo, "%d", il);
            for (int i = 0; i < std::min(kout, K); ++i) fprintf(fo, " %d", idx[i]);
            fprintf(fo, "\n");
            fclose(fo);
        }
    }
    cudaMalloc(&s_om[il], K);
    cudaMemcpy(s_om[il], mask.data(), K, cudaMemcpyHostToDevice);
    return s_om[il];
}
