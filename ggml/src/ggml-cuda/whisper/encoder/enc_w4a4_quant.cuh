#pragma once
// [Wispher-Custom] whisper/encoder/enc_w4a4_quant.cuh — квантование активаций для боевого W4A4-GEMM (enc_w4a4_gemm.cuh).
// Включается ТОЛЬКО из whisper-encoder.cu (единая единица трансляции).
//
// Раскладка A «группа-мажор»: [слот][Mp][64 Б]; в слоте INT4 (группа 128) слова по 4 Б транспонированы 4x4
// (исходное слово w = kk*4 + c -> позиция c*4 + kk), слот INT8 — 64 значения подряд. Строки m >= M пишутся нулями.
//
// 1) wenc_w4a_quant_k1280<LN>: (LN) + поворот Адамара блоком 256 (порядок Сильвестра, 1/16) + INT4 с масштабом группы 64
//    = arow[m]·mg, mg — целый множитель группы (байт): по умолчанию mg = ceil(16·max_g/max_row) (1..16), arow = max_row/(7·16)
//    (масштаб почти точный, накопление в GEMM остаётся целым: acc += c·(u·mg)); WENC_AMUL=0 — прежний 2^sh: mg = 2^(7-e),
//    e — наибольшее e <= 7 с max_g·2^e <= max_row, arow = max_row/(7·128). Эмуляция: scripts/ops/qat/fakequant.py quant_act.
//    Сдвиги: [K/128][Mp/32][c 4][q 4][j 2][h 2] байт (m = q*8 + 2c + j, k64 = 2*слот + h) — под схему 3b ядра.
//    Варп = строка; нить держит 5 блоков по 8 значений (k = b*256 + lane*8 + t): биты t — в регистрах, биты lane — shfl.
// 2) wenc_w4a_quant_fc2: вход FC2 (выход GELU в порядке [4864 обычных | 256 выбросов]): обычные — INT4 группа 128,
//    масштаб fp16 = max/7; выбросы — INT8 слотами по 64 канала, масштаб fp16 = max/127. Масштабы: [KT][Mp/32][c 4][q 4][j 2] fp16.
//    Хвост K8 (256..1024, кратно 256) — из блоба.

#define WENC_W4A_WTM 32   // высота тайла варпа ядра (упаковка масштабов активаций)

// 8 значений -> s4 (младший полубайт — значение 0). Требование: |v·inv| <= 7.5 (так строятся все масштабы: max/7 и pow2-группы
// с a >= max группы) — тогда округление одной FFMA с магией 1.5·2^23 + 8: младший байт = q + 8 (1..15), без F2I и клампа;
// байты собираются PRMT (чётные значения — x, нечётные — y), полубайт q + 8 -> дополнительный код: xor 8.
__device__ __forceinline__ uint32_t w4a_pack8(const float (&v)[8], float inv) {
    uint32_t b[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) b[t] = __float_as_uint(fmaf(v[t], inv, 12582920.f));
    uint32_t x = __byte_perm(b[0], b[2], 0x0040), y = __byte_perm(b[1], b[3], 0x0040);
    x = __byte_perm(x, b[4], 0x3410); y = __byte_perm(y, b[5], 0x3410);
    x = __byte_perm(x, b[6], 0x4210); y = __byte_perm(y, b[7], 0x4210);
    return (x | (y << 4)) ^ 0x88888888u;
}
__device__ __forceinline__ size_t w4a_word_off(int slot, int Mp, int m, int lane) {   // слово нити в слоте INT4
    const int w = lane & 15, pos = (w & 3) * 4 + (w >> 2);
    return ((size_t)slot * Mp + m) * 64 + pos * 4;
}
__device__ __forceinline__ size_t w4a_sa_idx(int g, int Mp, int m) {   // индекс элемента масштаба (без h) в упаковке ядра
    const int ml = m % WENC_W4A_WTM, q = ml >> 3, c = (ml & 7) >> 1, j = ml & 1;
    return ((size_t)g * (Mp / WENC_W4A_WTM) + m / WENC_W4A_WTM) * 32 + c * 8 + q * 2 + j;
}

static inline size_t w4a_sa_idx_h(int g, int Mp, int m) {   // то же на хосте (отладочные сверки)
    const int ml = m % WENC_W4A_WTM, q = ml >> 3, c = (ml & 7) >> 1, j = ml & 1;
    return ((size_t)g * (Mp / WENC_W4A_WTM) + m / WENC_W4A_WTM) * 32 + c * 8 + q * 2 + j;
}

__device__ __forceinline__ __half2 w4a_h2c(uint32_t bits) { return *reinterpret_cast<const __half2 *>(&bits); }

// переключатель half2-пути (A/B): WENC_QUANT_H2=0 — float-версия
__device__ int w4a_quant_h2_flag = 1;
__device__ __forceinline__ bool w4a_quant_h2_on() { return w4a_quant_h2_flag != 0; }
// масштаб группы K1280: целый множитель 1..16 (по умолчанию) или 2^sh (WENC_AMUL=0)
__device__ int w4a_amul_flag = 1;
static int s_w4a_amul = 1;
static inline void w4a_quant_h2_init() {
    static bool done = false;
    if (done) return;
    done = true;
    const char * e = getenv("WENC_QUANT_H2");
    if (e && atoi(e) == 0) { const int z = 0; cudaMemcpyToSymbol(w4a_quant_h2_flag, &z, sizeof z); }
    const char * am = getenv("WENC_AMUL");
    if (am && atoi(am) == 0) { s_w4a_amul = 0; cudaMemcpyToSymbol(w4a_amul_flag, &s_w4a_amul, sizeof s_w4a_amul); }
    fprintf(stderr, "[Wispher-Custom] масштаб групп активаций W4A4: %s\n", s_w4a_amul ? "целый множитель 1..16" : "2^sh (WENC_AMUL=0)");
}
// a — масштаб группы ·7 (|v| <= a), mb — байт множителя для GEMM; arow строки — w4a_arow
__device__ __forceinline__ void w4a_gscale(float g, float rmax, float & a, uint8_t & mb) {
    if (rmax <= 0.f) { a = 0.f; mb = 0; return; }
    if (w4a_amul_flag) {
        const int mg = min(16, max(1, (int)ceilf(g * 16.f / rmax)));
        a = rmax * (float)mg * 0.0625f; mb = (uint8_t)mg;
    } else {
        int e = 0;
        while (e < 7 && g > 0.f && g * (float)(2 << e) <= rmax) ++e;
        a = rmax / (float)(1 << e); mb = (uint8_t)(1 << (7 - e));
    }
}
__device__ __forceinline__ float w4a_arow(float rmax) { return rmax * (w4a_amul_flag ? 1.f / (7.f * 16.f) : 1.f / (7.f * 128.f)); }

// half2-путь квантования K 1280 (вход half, без γ/β в ядре): упор float-версии — MIO (5 стадий shfl x 8 значений на блок:
// 217 SHFL на нить), поэтому Адамар-256 идёт в half2 (SHFL и бабочки — по 2 значения), без перевода во float (кроме
// статистик LN); масштаб 1/16 — до поворота (нормы сохраняются: переполнения fp16 нет при |x| < 4096), квантование —
// HFMA2 с магией 1536 + 8 (младший байт полуслова = q + 8), упаковка 4 PRMT. Раскладка выхода — как у float-версии.
template<bool LN>
__device__ __forceinline__ void w4a_quant_h2_row(const half * __restrict__ X, float eps, int M, int Mp, int m, int lane,
                                                 uint8_t * __restrict__ A, uint8_t * __restrict__ sap, float * __restrict__ arow) {
    constexpr int K = 1280, NB = 5;
    __half2 h[NB][4];
    const __half2 z2 = w4a_h2c(0u);
    if (m < M) {
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const uint4 u = *reinterpret_cast<const uint4 *>(X + (size_t)m * K + b * 256 + lane * 8);
            h[b][0] = w4a_h2c(u.x); h[b][1] = w4a_h2c(u.y); h[b][2] = w4a_h2c(u.z); h[b][3] = w4a_h2c(u.w);
        }
    } else {
        #pragma unroll
        for (int b = 0; b < NB; ++b) { h[b][0] = z2; h[b][1] = z2; h[b][2] = z2; h[b][3] = z2; }
    }
    __half2 sc2 = w4a_h2c(0x2C002C00u);   // 1/16
    if (LN && m < M) {
        float s = 0.f;
        #pragma unroll
        for (int b = 0; b < NB; ++b)
            #pragma unroll
            for (int k = 0; k < 4; ++k) { const float2 f = __half22float2(h[b][k]); s += f.x + f.y; }
        #pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float mu = s / (float)K;
        float s2 = 0.f;
        #pragma unroll
        for (int b = 0; b < NB; ++b)
            #pragma unroll
            for (int k = 0; k < 4; ++k) { const float2 f = __half22float2(h[b][k]); const float d0 = f.x - mu, d1 = f.y - mu; s2 += d0 * d0 + d1 * d1; }
        #pragma unroll
        for (int o = 16; o; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
        const __half2 mu2 = __float2half2_rn(mu);
        sc2 = __float2half2_rn(rsqrtf(s2 / (float)K + eps) * 0.0625f);   // нормировка и 1/16 поворота одним множителем
        #pragma unroll
        for (int b = 0; b < NB; ++b)
            #pragma unroll
            for (int k = 0; k < 4; ++k) h[b][k] = __hmul2(__hsub2(h[b][k], mu2), sc2);
    } else {
        #pragma unroll
        for (int b = 0; b < NB; ++b)
            #pragma unroll
            for (int k = 0; k < 4; ++k) h[b][k] = __hmul2(h[b][k], sc2);
    }
    // поворот: индекс в блоке i = lane*8 + 2k + половина; бит 0 — внутри half2, биты 1..2 — между h[k], биты 3..7 — shfl
    const __half2 pm = w4a_h2c(0xBC003C00u);   // (1, -1)
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) h[b][k] = __hfma2(h[b][k], pm, __lowhigh2highlow(h[b][k]));   // (a, b) -> (a + b, a - b)
        #pragma unroll
        for (int hb = 1; hb < 4; hb <<= 1)
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                if (!(k & hb)) { const __half2 x = h[b][k], y = h[b][k | hb]; h[b][k] = __hadd2(x, y); h[b][k | hb] = __hsub2(x, y); }
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const __half2 sg = w4a_h2c((lane & o) ? 0xBC00BC00u : 0x3C003C00u);   // старшая нить: p - v, младшая: v + p
            #pragma unroll
            for (int k = 0; k < 4; ++k) h[b][k] = __hfma2(h[b][k], sg, __shfl_xor_sync(0xffffffffu, h[b][k], o));
        }
    }
    float gm[NB], rmax = 0.f;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        float a = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) { const float2 f = __half22float2(h[b][k]); a = fmaxf(a, fmaxf(fabsf(f.x), fabsf(f.y))); }
        #pragma unroll
        for (int o = 1; o < 8; o <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));   // группа 64 = 8 нитей
        gm[b] = a; rmax = fmaxf(rmax, a);
    }
    #pragma unroll
    for (int o = 8; o < 32; o <<= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, o));
    const __half2 mg = w4a_h2c(0x66086608u);   // 1544 = 1536 + 8: ulp 1, младший байт = q + 8
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        float a; uint8_t mb;
        w4a_gscale(gm[b], rmax, a, mb);
        const float inv = a > 0.f ? 7.f / a : 0.f;
        const __half2 inv2 = __float2half2_rn(inv);
        uint32_t w[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) { const __half2 q = __hfma2(h[b][k], inv2, mg); w[k] = *reinterpret_cast<const uint32_t *>(&q); }
        const uint32_t t01 = __byte_perm(w[0], w[1], 0x6240), t23 = __byte_perm(w[2], w[3], 0x6240);   // [v0 v2 v1 v3], [v4 v6 v5 v7]
        const uint32_t x = __byte_perm(t01, t23, 0x5410), y = __byte_perm(t01, t23, 0x7632);           // чётные / нечётные
        const int slot = b * 2 + (lane >> 4);
        *(uint32_t *)(A + w4a_word_off(slot, Mp, m, lane)) = (x | (y << 4)) ^ 0x88888888u;
        if ((lane & 7) == 0) sap[w4a_sa_idx(slot, Mp, m) * 2 + ((lane >> 3) & 1)] = mb;
    }
    if (lane == 0) arow[m] = w4a_arow(rmax);
}

// TX: half (поток остатка) или float (выход энкодера -> cross-K|V). KK — длина строки (кратна 256).
// CONV: im2col conv2 (k 3, шаг 2, паддинг 1): строка m = окно·1500 + t, блок b читает отвод j = b/5 — строку 2t-1+j выхода conv1
// (X — [окно][3000][1280] half, время-мажор), каналы (b%5)·256..; строка -1 — нули. KK = 3840.
template<bool LN, typename TX = half, int KK = 1280, bool CONV = false>
__global__ __launch_bounds__(256) static void wenc_w4a_quant_k1280(
        const TX * __restrict__ X, const void * __restrict__ gamma_, const void * __restrict__ beta_, int ln_f16, float eps,
        int M, int Mp, uint8_t * __restrict__ A, uint8_t * __restrict__ sap, float * __restrict__ arow) {
    constexpr int K = KK, NB = K / 256;
    static_assert(!CONV || (KK == 3840 && sizeof(TX) == 2 && !LN), "conv2 im2col: K 3840, half, без LN");
    const int lane = threadIdx.x, m = blockIdx.x * 8 + threadIdx.y;
    if (m >= Mp) return;
    if constexpr (sizeof(TX) == 2 && !CONV && KK == 1280) {
        if (!(LN && gamma_) && w4a_quant_h2_on()) { w4a_quant_h2_row<LN>((const half *)X, eps, M, Mp, m, lane, A, sap, arow); return; }
    }
    float v[NB][8];
    if (m < M) {
        const TX * xr = X + (size_t)m * K;
        const int cw = m / 1500, ct = m - cw * 1500;   // CONV: окно и кадр выхода
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            if constexpr (CONV) {
                const int sr = 2 * ct - 1 + b / 5;
                if (sr < 0) {
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) v[b][t] = 0.f;
                    continue;
                }
                const uint4 u = *reinterpret_cast<const uint4 *>(X + ((size_t)cw * 3000 + sr) * 1280 + (b % 5) * 256 + lane * 8);
                const __half2 * h2 = reinterpret_cast<const __half2 *>(&u);
                #pragma unroll
                for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(h2[e]); v[b][2 * e] = f.x; v[b][2 * e + 1] = f.y; }
            } else if constexpr (sizeof(TX) == 2) {
                const uint4 u = *reinterpret_cast<const uint4 *>(xr + b * 256 + lane * 8);
                const __half2 * h2 = reinterpret_cast<const __half2 *>(&u);
                #pragma unroll
                for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(h2[e]); v[b][2 * e] = f.x; v[b][2 * e + 1] = f.y; }
            } else {
                const float4 * p4 = reinterpret_cast<const float4 *>(xr + b * 256 + lane * 8);
                const float4 a0 = p4[0], a1 = p4[1];
                v[b][0] = a0.x; v[b][1] = a0.y; v[b][2] = a0.z; v[b][3] = a0.w; v[b][4] = a1.x; v[b][5] = a1.y; v[b][6] = a1.z; v[b][7] = a1.w;
            }
        }
    } else {
        #pragma unroll
        for (int b = 0; b < NB; ++b)
            #pragma unroll
            for (int t = 0; t < 8; ++t) v[b][t] = 0.f;
    }
    if (LN && m < M && gamma_) {
        float s = 0.f;
        #pragma unroll
        for (int b = 0; b < NB; ++b)
            #pragma unroll
            for (int t = 0; t < 8; ++t) s += v[b][t];
        #pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float mu = s / (float)K;
        float s2 = 0.f;
        #pragma unroll
        for (int b = 0; b < NB; ++b)
            #pragma unroll
            for (int t = 0; t < 8; ++t) { const float d = v[b][t] - mu; s2 += d * d; }
        #pragma unroll
        for (int o = 16; o; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
        const float rvar = rsqrtf(s2 / (float)K + eps);
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int k0 = b * 256 + lane * 8;
            float gv[8], bv[8];
            if (ln_f16) {
                const uint4 tg = *reinterpret_cast<const uint4 *>((const half *)gamma_ + k0), tb = *reinterpret_cast<const uint4 *>((const half *)beta_ + k0);
                const __half2 * pg = reinterpret_cast<const __half2 *>(&tg), * pb = reinterpret_cast<const __half2 *>(&tb);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 fg = __half22float2(pg[e]), fb = __half22float2(pb[e]);
                    gv[2 * e] = fg.x; gv[2 * e + 1] = fg.y; bv[2 * e] = fb.x; bv[2 * e + 1] = fb.y;
                }
            } else {
                const float4 * pg = reinterpret_cast<const float4 *>((const float *)gamma_ + k0), * pb = reinterpret_cast<const float4 *>((const float *)beta_ + k0);
                const float4 g0 = pg[0], g1 = pg[1], b0 = pb[0], b1 = pb[1];
                gv[0] = g0.x; gv[1] = g0.y; gv[2] = g0.z; gv[3] = g0.w; gv[4] = g1.x; gv[5] = g1.y; gv[6] = g1.z; gv[7] = g1.w;
                bv[0] = b0.x; bv[1] = b0.y; bv[2] = b0.z; bv[3] = b0.w; bv[4] = b1.x; bv[5] = b1.y; bv[6] = b1.z; bv[7] = b1.w;
            }
            #pragma unroll
            for (int t = 0; t < 8; ++t) v[b][t] = (v[b][t] - mu) * rvar * gv[t] + bv[t];
        }
    }
    if (LN && m < M && !gamma_) {   // [Wispher-Custom] γ/β вшиты в веса GEMM (флаг блоба бит 1): только нормализация
        float s = 0.f;
        #pragma unroll
        for (int b = 0; b < NB; ++b)
            #pragma unroll
            for (int t = 0; t < 8; ++t) s += v[b][t];
        #pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float mu = s / (float)K;
        float s2 = 0.f;
        #pragma unroll
        for (int b = 0; b < NB; ++b)
            #pragma unroll
            for (int t = 0; t < 8; ++t) { const float d = v[b][t] - mu; s2 += d * d; }
        #pragma unroll
        for (int o = 16; o; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
        const float rvar = rsqrtf(s2 / (float)K + eps);
        #pragma unroll
        for (int b = 0; b < NB; ++b)
            #pragma unroll
            for (int t = 0; t < 8; ++t) v[b][t] = (v[b][t] - mu) * rvar;
    }
    // поворот Адамара блоком 256: индекс в блоке i = lane*8 + t
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        #pragma unroll
        for (int h = 1; h < 8; h <<= 1)
            #pragma unroll
            for (int t = 0; t < 8; ++t)
                if (!(t & h)) { const float x = v[b][t], y = v[b][t | h]; v[b][t] = x + y; v[b][t | h] = x - y; }
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const bool hi = (lane & o) != 0;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float p = __shfl_xor_sync(0xffffffffu, v[b][t], o);
                v[b][t] = hi ? p - v[b][t] : v[b][t] + p;
            }
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) v[b][t] *= 0.0625f;
    }
    float gm[NB], rmax = 0.f;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        float a = 0.f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) a = fmaxf(a, fabsf(v[b][t]));
        #pragma unroll
        for (int o = 1; o < 8; o <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));   // группа 64 = 8 нитей
        gm[b] = a; rmax = fmaxf(rmax, a);
    }
    #pragma unroll
    for (int o = 8; o < 32; o <<= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, o));
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        float a; uint8_t mb;
        w4a_gscale(gm[b], rmax, a, mb);
        const float inv = a > 0.f ? 7.f / a : 0.f;
        const int slot = b * 2 + (lane >> 4);
        *(uint32_t *)(A + w4a_word_off(slot, Mp, m, lane)) = w4a_pack8(v[b], inv);
        if ((lane & 7) == 0) sap[w4a_sa_idx(slot, Mp, m) * 2 + ((lane >> 3) & 1)] = mb;
    }
    if (lane == 0) arow[m] = w4a_arow(rmax);
}

__global__ __launch_bounds__(256) static void wenc_w4a_quant_fc2(const half * __restrict__ X, int M, int Mp,
                                                                 uint8_t * __restrict__ A, __half * __restrict__ sap, int K8) {
    constexpr int K = 5120;
    const int NC = (K - K8) / 256, KT4 = (K - K8) / 128;   // хвост K8 кратен 256
    const int lane = threadIdx.x, m = blockIdx.x * 8 + threadIdx.y;
    if (m >= Mp) return;
    const bool live = m < M;
    const half * xr = X + (size_t)m * K;
    #pragma unroll 2
    for (int it = 0; it < K / 256; ++it) {
        float v[8];
        if (live) {
            const uint4 u = *reinterpret_cast<const uint4 *>(xr + it * 256 + lane * 8);
            const __half2 * h2 = reinterpret_cast<const __half2 *>(&u);
            #pragma unroll
            for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(h2[e]); v[2 * e] = f.x; v[2 * e + 1] = f.y; }
        } else {
            #pragma unroll
            for (int t = 0; t < 8; ++t) v[t] = 0.f;
        }
        float a = 0.f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) a = fmaxf(a, fabsf(v[t]));
        if (it < NC) {   // две группы INT4 по 128 (16 нитей)
            #pragma unroll
            for (int o = 1; o < 16; o <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            const __half sh = __float2half_rn(a / 7.f);
            const float s = __half2float(sh), inv = s > 0.f ? 1.f / s : 0.f;
            const int slot = it * 2 + (lane >> 4);
            *(uint32_t *)(A + w4a_word_off(slot, Mp, m, lane)) = w4a_pack8(v, inv);
            if ((lane & 15) == 0) sap[w4a_sa_idx(slot, Mp, m)] = sh;
        } else {         // выбросы: по 4 слота INT8 по 64 канала (8 нитей) на шаг
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            const __half sh = __float2half_rn(a / 127.f);
            const float s = __half2float(sh), inv = s > 0.f ? 1.f / s : 0.f;
            const int slot = KT4 + (it - NC) * 4 + (lane >> 3);
            uint32_t w[2] = { 0, 0 };
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int q = max(-127, min(127, __float2int_rn(v[t] * inv)));
                w[t >> 2] |= (uint32_t)(q & 0xFF) << (8 * (t & 3));
            }
            *(uint2 *)(A + ((size_t)slot * Mp + m) * 64 + (lane & 7) * 8) = make_uint2(w[0], w[1]);
            if ((lane & 7) == 0) sap[w4a_sa_idx(slot, Mp, m)] = sh;
        }
    }
}
