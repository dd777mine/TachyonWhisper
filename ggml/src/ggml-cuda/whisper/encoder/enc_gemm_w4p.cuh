#pragma once
// [Wispher-Custom] whisper/encoder/enc_gemm_w4p.cuh — INT8 GEMM (m8n8k16) по весам «прогрессивной W4» (W4P).
//
// Формат весов W4P (один тензор N x K, лежит в слоте, который занимал Q4_K; бывшая память Q4_K, лишних копий нет):
//   [0..16)                  заголовок: magic 'W4P1', N, K, reserved
//   [16 .. 16+N*K/2)         Wq: группы по 32 веса = 16 байт (4 слова); слово: байт i = e_i | (e_{i+4} << 4)
//   [.. + N*K/32)            Wm: мета-байт группы = ((u-1) << 4) | z          (u = 1..16, z = 0..15)
//   [.. + 4*N)               sn: float-масштаб строки
// Деквантизация: отдельное ядро перед каждым GEMM пишет INT8 = (q - z) * u (|значение| <= 127) в транзитный scratch
// (W ≈ sn[n] * INT8); основной цикл копирует готовый INT8-тайл B (и A) через регистры в SMEM — без накладной ALU.
// Активации — как у INT8-пути: Af в «фрагментной» раскладке mma, масштаб Ascale[row][K/128] (half) на группу 128 по K.
// INT32 копится на 128 значений K, затем один раз переводится во float (facc += Ascale * acc); sn и bias — в эпилоге.
// Требует: whisper/common/ptx_sm75.cuh, whisper/common/math.cuh, enum режимов эпилога (WENC_MODE_*).

#include <type_traits>
#include "whisper/common/ptx_sm75.cuh"
#include "whisper/common/math.cuh"

#define WENC_W4P_MAGIC   0x31503457u   // 'W','4','P','1'
#define WENC_W4P_HDR     16

#ifndef W4P_STAGGER
#define W4P_STAGGER 1                          // 1 = фазовый сдвиг варпов (см. цикл), 0 = все варпы в ногу
#endif
#define W4P_NSTG      3                        // ступеней SMEM (3: варпы могут расходиться на итерацию без полного барьера)
#define W4P_BM        128
#define W4P_BN        128
#define W4P_BK        64
#define W4P_NWM       4                       // варпов по M
#ifndef W4P_NWN
#define W4P_NWN       2                       // варпов по N (2: 8 варпов, тайл варпа 32x64; 4: 16 варпов, 32x32)
#endif
#define W4P_NTHREADS  (W4P_NWM * W4P_NWN * 32)   // 256 или 512
#define W4P_NW        (W4P_NWM * W4P_NWN)
#define W4P_A_CH      (512 / W4P_NTHREADS)       // чанков A (по 16 Б) на поток за итерацию
#define W4P_B_CH      (512 / W4P_NTHREADS)       // чанков B (по 16 Б) на поток за итерацию
#define W4P_QP        (W4P_BM / (8 * W4P_NW))    // проходов квантования эпилога GELU_QUANT (по 8 строк на варп)
#define W4P_MT        (W4P_BM / W4P_NWM / 8)  // 4  (warp-тайл 32 x 64)
#define W4P_NT        (W4P_BN / W4P_NWN / 8)  // 8
#define W4P_SK        (W4P_BK + 16)           // шаг строки B в SMEM (байт): без конфликтов банков в ldmatrix

union wenc_w4p_smem {
    struct {
        uint32_t As[W4P_NSTG][W4P_BK / 16][W4P_BM / 8][32];   // фрагменты A: [ступень][k16][mt][lane]   24 КиБ
        uint8_t  Bs[W4P_NSTG][W4P_BN][W4P_SK];                // INT8 веса: [ступень][n][k]    30 КиБ
    } k;
    half s_gelu[W4P_BM][W4P_BN];                       // 32 КиБ, алиас на SMEM главного цикла (эпилог GELU_QUANT)
};

// --- деквантизация группы: 4 байта q (0..15) -> 4 байта INT8 (q - z) * u ---
// SWAR: q*u <= 240 влезает в байт без переноса между байтами (один IMAD на слово), затем побайтовое вычитание z*u
// (приём Hacker's Delight: ((x|H) - (y&~H)) ^ ((x^~y)&H)); y и ~y считаются один раз на группу.
struct w4p_zu { uint32_t yl, ny; int u; };
__device__ __forceinline__ w4p_zu w4p_make_zu(int meta) {
    const int z = meta & 15, u = (meta >> 4) + 1;
    const uint32_t y = (uint32_t)(z * u) * 0x01010101u;
    return { y & 0x7F7F7F7Fu, ~y, u };
}
__device__ __forceinline__ uint32_t w4p_expand4(uint32_t q4, const w4p_zu & g) {
    const uint32_t x = q4 * (uint32_t)g.u;
    return ((x | 0x80808080u) - g.yl) ^ ((x ^ g.ny) & 0x80808080u);
}

__device__ __forceinline__ void w4p_expand_group(const uint4 & q, int meta, uint4 & o0, uint4 & o1) {
    const w4p_zu g = w4p_make_zu(meta);
    const uint32_t w[4] = { q.x, q.y, q.z, q.w };
    uint32_t lo[4], hi[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        lo[i] = w4p_expand4( w[i]       & 0x0F0F0F0Fu, g);   // элементы 8i   .. 8i+3
        hi[i] = w4p_expand4((w[i] >> 4) & 0x0F0F0F0Fu, g);   // элементы 8i+4 .. 8i+7
    }
    o0 = make_uint4(lo[0], hi[0], lo[1], hi[1]);                // элементы 0..15
    o1 = make_uint4(lo[2], hi[2], lo[3], hi[3]);                // элементы 16..31
}

// Раздельные именованные барьеры: «тайл t готов» = bar.arrive (после записи тайла в SMEM) + bar.sync (перед чтением).
// Каждый из 256 потоков делает оба действия (512 прибытий). Варп, закончивший свою запись, не ждёт остальных до чтения тайла.
__device__ __forceinline__ void w4p_bar_arrive(int id) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "n"(2 * W4P_NTHREADS) : "memory"); }
__device__ __forceinline__ void w4p_bar_wait(int id)   { asm volatile("bar.sync %0, %1;"   :: "r"(id), "n"(2 * W4P_NTHREADS) : "memory"); }

template<int MODE>
__global__ __launch_bounds__(W4P_NTHREADS, 1)
static void wenc_gemm_w4p_kernel(
        const uint32_t * __restrict__ Af,        // [M/8][K/16][32] фрагменты
        const __half   * __restrict__ Ascale,    // [M][K/128]
        const uint8_t  * __restrict__ W,         // полезная нагрузка W4P (нужна только для sn)
        const uint8_t  * __restrict__ B8,        // веса INT8 в тайловой раскладке (см. wenc_w4p_dequant_kernel)
        const float    * __restrict__ bias,
        __half         * __restrict__ C,
        const __half   * __restrict__ R,
        int M, int N, int K, int ldC, int ldR,
        uint32_t       * __restrict__ Af_out   = nullptr,
        int16_t        * __restrict__ Asum_out = nullptr,
        __half         * __restrict__ Ascale_out = nullptr)
{
    extern __shared__ __align__(16) unsigned char w4p_smem_raw[];
    wenc_w4p_smem & smem = *reinterpret_cast<wenc_w4p_smem *>(w4p_smem_raw);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp % W4P_NWM, wn = warp / W4P_NWM;
    const int l4 = lane & 3, l8 = lane >> 2;

    const int npm = (M + W4P_BM - 1) / W4P_BM;
    const int npn = (N + W4P_BN - 1) / W4P_BN;
    constexpr int SWIZZLE_G = 8;
    const int gsz0  = SWIZZLE_G * npn;
    const int fm    = (blockIdx.x / gsz0) * SWIZZLE_G;
    const int gsz   = min(npm - fm, SWIZZLE_G);
    const int rem   = blockIdx.x % gsz0;
    const int pid_m = fm + (rem % gsz);
    const int pid_n = rem / gsz;
    if (pid_m >= npm || pid_n >= npn) return;
    const int m0 = pid_m * W4P_BM, n0 = pid_n * W4P_BN;

    const uint8_t * Wq = W + WENC_W4P_HDR;
    const uint8_t * Wm = Wq + (size_t)N * K / 2;
    const float   * sn = reinterpret_cast<const float *>(Wm + (size_t)N * K / 32);

    // ---- загрузка тайла в регистры / запись в SMEM ----
    uint4 ra[W4P_A_CH]; uint4 rb[W4P_B_CH];
    const int n_mt = (M + 7) >> 3;
    const uint8_t * Btile = B8 + (size_t)pid_n * (K / W4P_BK) * (W4P_BN * W4P_BK);   // тайлы B подряд по k: [it][128 строк][64 байта]
    auto load_regs = [&](int k0) {
        #pragma unroll
        for (int i = 0; i < W4P_A_CH; ++i) {
            const int ch = tid + i * W4P_NTHREADS;            // 0..511
            const int blk = ch >> 3, part = ch & 7;           // блок = 128 байт фрагмента (одна mt x k16)
            const int mt = blk >> 2, kc = blk & 3;
            const size_t g_mt = (size_t)(m0 >> 3) + mt;
            ra[i] = (g_mt < (size_t)n_mt)
                  ? *reinterpret_cast<const uint4 *>(Af + ((g_mt * (K / 16) + (k0 >> 4) + kc) * 32 + part * 4))
                  : make_uint4(0, 0, 0, 0);
        }
        const uint8_t * bt = Btile + (size_t)(k0 / W4P_BK) * (W4P_BN * W4P_BK);
        #pragma unroll
        for (int i = 0; i < W4P_B_CH; ++i)
            rb[i] = __ldg(reinterpret_cast<const uint4 *>(bt) + tid + i * W4P_NTHREADS);   // 16 Б: строка ch>>2, смещение (ch&3)*16
    };
    auto store_smem = [&](int buf) {
        #pragma unroll
        for (int i = 0; i < W4P_A_CH; ++i) {
            const int ch = tid + i * W4P_NTHREADS;
            const int blk = ch >> 3, part = ch & 7;
            *reinterpret_cast<uint4 *>(&smem.k.As[buf][blk & 3][blk >> 2][part * 4]) = ra[i];
        }
        #pragma unroll
        for (int i = 0; i < W4P_B_CH; ++i) {
            const int ch = tid + i * W4P_NTHREADS;
            *reinterpret_cast<uint4 *>(&smem.k.Bs[buf][ch >> 2][(ch & 3) * 16]) = rb[i];
        }
    };

    int   acc [W4P_MT][W4P_NT][2];
    float facc[W4P_MT][W4P_NT][2];
    #pragma unroll
    for (int i = 0; i < W4P_MT; ++i)
        #pragma unroll
        for (int j = 0; j < W4P_NT; ++j) { acc[i][j][0] = acc[i][j][1] = 0; facc[i][j][0] = facc[i][j][1] = 0.f; }

    __half a_h[W4P_MT];                                        // масштабы A текущей группы K=128 (half; во float — только при свёртке)
    auto load_ascale = [&](int g) {
        #pragma unroll
        for (int i = 0; i < W4P_MT; ++i) {
            const int row = m0 + wm * (W4P_BM / W4P_NWM) + i * 8 + l8;
            a_h[i] = (row < M) ? Ascale[(size_t)row * (K / 128) + g] : __float2half(0.f);   // загрузка не ждётся до свёртки
        }
    };

    const int nit = K / W4P_BK;
    const int lrow = lane & 7, lmat = lane >> 3;
    load_regs(0);
    store_smem(0);
    w4p_bar_arrive(1);                                         // тайл 0 готов (барьер 1 + t % 3)
    if (nit > 1) load_regs(W4P_BK);                            // конвейер глубиной 2: регистры держат тайл it+1
    load_ascale(0);

    // Фазовый сдвиг варпов. В подсистеме SM (один планировщик) живут 2 варпа: warp>>2 = 0 и 1. «Накладные» работы
    // (деквантизация + запись тайла it+1 в SMEM, загрузка it+2, свёртка INT32 -> float) на планировщике не пересекаются
    // с mma чужого варпа, ЕСЛИ варпы не идут в ногу: барьер на каждой итерации заставлял оба варпа одновременно делать
    // накладные работы (тензорный конвейер простаивал), затем одновременно mma. Варп типа 0: mma -> накладные;
    // типа 1: накладные -> mma. Конфликтов нет: mma читает буфер buf, накладные пишут buf^1.
    const bool phase = (W4P_STAGGER != 0) && ((warp >> 2) & 1);

    // fresh=true: первая итерация группы K=128 — первый mma каждого тайла берёт C=0 (без обнуления acc отдельными CS2R)
    auto do_mma = [&](int buf, auto fresh_t) {
        constexpr bool fresh = decltype(fresh_t)::value;
        #pragma unroll
        for (int kk = 0; kk < W4P_BK / 16; ++kk) {
            uint32_t af[W4P_MT], bf[W4P_NT];
            #pragma unroll
            for (int i = 0; i < W4P_MT; ++i) af[i] = smem.k.As[buf][kk][wm * W4P_MT + i][lane];
            #pragma unroll
            for (int j = 0; j < W4P_NT; j += 4) {
                const int row = wn * (W4P_BN / W4P_NWN) + (j + lmat) * 8 + lrow;
                uint32_t r4[4];
                wenc_ldmatrix_x4(r4, wenc_sptr(&smem.k.Bs[buf][row][kk * 16]));
                bf[j] = r4[0]; bf[j + 1] = r4[1]; bf[j + 2] = r4[2]; bf[j + 3] = r4[3];
            }
            #pragma unroll
            for (int i = 0; i < W4P_MT; ++i)
                #pragma unroll
                for (int j = 0; j < W4P_NT; ++j)
                    if constexpr (fresh) { if (kk == 0) wenc_mma_s8(acc[i][j][0], acc[i][j][1], af[i], bf[j], 0, 0);
                                           else         wenc_mma_s8(acc[i][j][0], acc[i][j][1], af[i], bf[j], acc[i][j][0], acc[i][j][1]); }
                    else wenc_mma_s8(acc[i][j][0], acc[i][j][1], af[i], bf[j], acc[i][j][0], acc[i][j][1]);
        }
    };
    auto do_fold = [&](int it) {                               // конец группы из 128 значений K (нечётная итерация)
        float a_s[W4P_MT];
        #pragma unroll
        for (int i = 0; i < W4P_MT; ++i) a_s[i] = __half2float(a_h[i]);
        #pragma unroll
        for (int i = 0; i < W4P_MT; ++i)
            #pragma unroll
            for (int j = 0; j < W4P_NT; ++j) {
                // INT32 -> float без I2F (I2F идёт по медленному XU-конвейеру 16/такт/SM): 0x4B400000 + x = 12582912 + x
                facc[i][j][0] = fmaf(a_s[i], __int_as_float(acc[i][j][0] + 0x4B400000) - 12582912.0f, facc[i][j][0]);
                facc[i][j][1] = fmaf(a_s[i], __int_as_float(acc[i][j][1] + 0x4B400000) - 12582912.0f, facc[i][j][1]);
            }
        if (it + 1 < nit) load_ascale((it + 1) >> 1);
    };
    auto do_ovh = [&](int it, int buf) {                       // тайл it+1 -> SMEM (деквантизация), загрузка it+2 в регистры
        if (it + 1 < nit) {
            store_smem(buf == W4P_NSTG - 1 ? 0 : buf + 1);
            w4p_bar_arrive(1 + (it + 1) % W4P_NSTG);           // тайл it+1 записан этим потоком
        }
        if (it + 2 < nit) load_regs((it + 2) * W4P_BK);
    };

    int buf = 0;
    for (int it = 0; it < nit; ++it) {
        w4p_bar_wait(1 + it % W4P_NSTG);                       // тайл it готов всеми потоками; запись it+1 в (it+1)%3 безопасна:
                                                               // все уже прошли чтение тайла it-2 (прибытия на барьер it делались после mma it-2)
        if (!phase) { if (it & 1) { do_mma(buf, std::false_type{}); do_fold(it); } else do_mma(buf, std::true_type{}); do_ovh(it, buf); }
        else        { do_ovh(it, buf); if (it & 1) { do_mma(buf, std::false_type{}); do_fold(it); } else do_mma(buf, std::true_type{}); }
        buf = (buf == W4P_NSTG - 1) ? 0 : buf + 1;
    }

    if constexpr (MODE == WENC_MODE_GELU_QUANT_INT8) {
        __syncthreads();                                       // s_gelu алиасит SMEM цикла: дождаться всех варпов

        // Шаг 1: sn, bias, GELU -> s_gelu (half)
        #pragma unroll
        for (int j = 0; j < W4P_NT; ++j) {
            const int c_in = wn * (W4P_BN / W4P_NWN) + j * 8 + l4 * 2;
            const int ncol = n0 + c_in;
            const float sc0 = (ncol     < N) ? sn[ncol]     : 0.f, sc1 = (ncol + 1 < N) ? sn[ncol + 1] : 0.f;
            const float bv0 = (bias && ncol < N) ? bias[ncol] : 0.f, bv1 = (bias && ncol + 1 < N) ? bias[ncol + 1] : 0.f;
            #pragma unroll
            for (int i = 0; i < W4P_MT; ++i) {
                const int r_in = wm * (W4P_BM / W4P_NWM) + i * 8 + l8;
                const int row  = m0 + r_in;
                const float v0 = wenc_gelu(fmaf(facc[i][j][0], sc0, bv0));
                const float v1 = wenc_gelu(fmaf(facc[i][j][1], sc1, bv1));
                if (row < M && ncol     < N) smem.s_gelu[r_in][c_in]     = __float2half(v0);
                if (row < M && ncol + 1 < N) smem.s_gelu[r_in][c_in + 1] = __float2half(v1);
            }
        }
        __syncthreads();

        // Шаг 2-3: квантование по группам 128 (весь тайл BN=128 = одна группа) -> INT8 -> Af_out/Ascale_out/Asum_out
        const int grp = pid_n;
        const int sub_blk = lane & 3;
        #pragma unroll
        for (int rp = 0; rp < W4P_QP; ++rp) {
            const int r_in = rp * (8 * W4P_NW) + warp * 8 + (lane >> 2);
            const int row  = m0 + r_in;
            float vals[32];
            float local_max = 0.f;
            if (row < M) {
                #pragma unroll
                for (int e = 0; e < 32; ++e) {
                    const float v = __half2float(smem.s_gelu[r_in][sub_blk * 32 + e]);
                    vals[e] = v;
                    local_max = fmaxf(local_max, fabsf(v));
                }
            }
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
            const float inv_s = (local_max > 0.f) ? (127.0f / local_max) : 0.f;
            const float scale = (local_max > 0.f) ? (local_max / 127.0f) : 1.0f;
            int8_t (*s_q_row)[W4P_BN * 2] = reinterpret_cast<int8_t (*)[W4P_BN * 2]>(&smem.s_gelu[0][0]);
            if (row < M) {
                int sum32 = 0;
                #pragma unroll
                for (int e = 0; e < 32; ++e) {
                    const int q_val = __float2int_rn(vals[e] * inv_s);
                    const int8_t q = (int8_t)max(-127, min(127, q_val));
                    s_q_row[r_in][sub_blk * 32 + e] = q;
                    sum32 += (int)q;
                }
                if (Asum_out) Asum_out[(size_t)row * (N / 32) + grp * 4 + sub_blk] = (int16_t)sum32;
                if (sub_blk == 0) Ascale_out[(size_t)row * (N / 128) + grp] = __float2half(scale);
            }
            __syncwarp();
            const int mt = (m0 >> 3) + rp * W4P_NW + warp;
            const int r_tile = lane >> 2;
            if (m0 + (rp * W4P_NW + warp) * 8 + r_tile < M) {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const uint32_t w = *reinterpret_cast<const uint32_t *>(&s_q_row[rp * (8 * W4P_NW) + warp * 8 + r_tile][u * 16 + l4 * 4]);
                    Af_out[((size_t)mt * (N / 16) + grp * 8 + u) * 32 + lane] = w;
                }
            }
            __syncwarp();
        }
    } else {
        // Эпилог: пары N-тайлов (j, j+1). Обмен между соседями квартета (l4 ^ 1): чётный поток пишет 8 Б тайла j, нечётный — 8 Б
        // тайла j+1 -> на строку 32 Б подряд (целый сектор) вместо двух полусекторов по 16 Б, вдвое меньше инструкций записи.
        // N кратно 128 (ncol < N всегда), поэтому проверки границ N не нужны.
        const bool odd = l4 & 1;
        #pragma unroll
        for (int j = 0; j < W4P_NT; j += 2) {
            const int ncol0 = n0 + wn * (W4P_BN / W4P_NWN) + j * 8 + l4 * 2;
            const int ncol1 = ncol0 + 8;
            const float2 sc_a = *reinterpret_cast<const float2 *>(&sn[ncol0]), sc_b = *reinterpret_cast<const float2 *>(&sn[ncol1]);
            const float2 bv_a = bias ? *reinterpret_cast<const float2 *>(&bias[ncol0]) : make_float2(0.f, 0.f);
            const float2 bv_b = bias ? *reinterpret_cast<const float2 *>(&bias[ncol1]) : make_float2(0.f, 0.f);
            #pragma unroll
            for (int i = 0; i < W4P_MT; ++i) {
                const int row = m0 + wm * (W4P_BM / W4P_NWM) + i * 8 + l8;
                float v0 = fmaf(facc[i][j][0],     sc_a.x, bv_a.x), v1 = fmaf(facc[i][j][1],     sc_a.y, bv_a.y);
                float w0 = fmaf(facc[i][j + 1][0], sc_b.x, bv_b.x), w1 = fmaf(facc[i][j + 1][1], sc_b.y, bv_b.y);
                if (MODE == WENC_MODE_GELU || MODE == WENC_MODE_GELU_RESID) { v0 = wenc_gelu(v0); v1 = wenc_gelu(v1); w0 = wenc_gelu(w0); w1 = wenc_gelu(w1); }
                const bool ok = row < M;
                if ((MODE == WENC_MODE_RESID || MODE == WENC_MODE_GELU_RESID) && R && ok) {
                    const __half2 ra = *reinterpret_cast<const __half2 *>(&R[(size_t)row * ldR + ncol0]);
                    const __half2 rb2 = *reinterpret_cast<const __half2 *>(&R[(size_t)row * ldR + ncol1]);
                    v0 += __half2float(__low2half(ra)); v1 += __half2float(__high2half(ra));
                    w0 += __half2float(__low2half(rb2)); w1 += __half2float(__high2half(rb2));
                }
                const __half2 hj = __floats2half2_rn(v0, v1), hj1 = __floats2half2_rn(w0, w1);
                uint32_t uj = *reinterpret_cast<const uint32_t *>(&hj), uj1 = *reinterpret_cast<const uint32_t *>(&hj1);
                // чётный: свой тайл j + тайл j партнёра; нечётный: тайл j+1 партнёра + свой тайл j+1
                const uint32_t send = odd ? uj : uj1;                       // чётному нужен uj нечётного, нечётному — uj1 чётного
                const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 1);
                if (ok) {
                    if (!odd) *reinterpret_cast<uint2 *>(&C[(size_t)row * ldC + ncol0])       = make_uint2(uj, recv);                     // тайл j: пары (l4, l4+1)
                    else      *reinterpret_cast<uint2 *>(&C[(size_t)row * ldC + ncol1 - 2])   = make_uint2(recv, uj1);                    // тайл j+1: (l4-1, l4)
                }
            }
        }
    }
}

// Деквантизация W4P -> INT8 (q - z) * u в тайловую раскладку Bt[n/128][k/64][n%128][k%64] (по 8 КиБ на тайл BN x BK).
// Транзитный scratch (<= N*K байт, переиспользуется всеми матрицами слоя в порядке потока) — постоянных INT8-копий нет.
__global__ __launch_bounds__(256)
static void wenc_w4p_dequant_kernel(const uint8_t * __restrict__ W, uint8_t * __restrict__ B8, int N, int K) {
    const size_t gi = (size_t)blockIdx.x * 256 + threadIdx.x;      // группа 32 весов: gi = n * (K/32) + kg
    if (gi >= (size_t)N * (K / 32)) return;
    const uint8_t * Wq = W + WENC_W4P_HDR;
    const uint8_t * Wm = Wq + (size_t)N * K / 2;
    const uint4 q = __ldg(reinterpret_cast<const uint4 *>(Wq) + gi);
    uint4 o0, o1;
    w4p_expand_group(q, Wm[gi], o0, o1);
    const int n = (int)(gi / (K / 32)), k = (int)(gi % (K / 32)) * 32;
    uint4 * dst = reinterpret_cast<uint4 *>(B8 + ((size_t)(n / W4P_BN) * (K / W4P_BK) + k / W4P_BK) * (W4P_BN * W4P_BK)
                                            + (size_t)(n % W4P_BN) * W4P_BK + (k % W4P_BK));
    dst[0] = o0; dst[1] = o1;
}

// C[M,N] (шаг строки ldC) = epilogue( sn * (Af*Ascale x W4P) + bias ). N, K кратны 128. B8_scratch: >= N*K байт.
template<int MODE>
static inline cudaError_t wenc_gemm_w4p_launch(
    const uint32_t * Af, const __half * Ascale, const void * W4P_payload, uint8_t * B8_scratch,
    const float * bias, const half * residual, half * C, int M, int N, int K, int ldC, cudaStream_t stream,
    uint32_t * Af_out = nullptr, int16_t * Asum_out = nullptr, __half * Ascale_out = nullptr)
{
    if (M <= 0 || N <= 0 || K <= 0) return cudaSuccess;
    wenc_w4p_dequant_kernel<<<(unsigned)(((size_t)N * (K / 32) + 255) / 256), 256, 0, stream>>>((const uint8_t *)W4P_payload, B8_scratch, N, K);
    static bool s_attr = false;
    if (!s_attr) { cudaFuncSetAttribute(wenc_gemm_w4p_kernel<MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(wenc_w4p_smem)); s_attr = true; }
    const int grid = ((M + W4P_BM - 1) / W4P_BM) * ((N + W4P_BN - 1) / W4P_BN);
    wenc_gemm_w4p_kernel<MODE><<<grid, W4P_NTHREADS, sizeof(wenc_w4p_smem), stream>>>(
        Af, Ascale, (const uint8_t *)W4P_payload, B8_scratch, bias, C, residual, M, N, K, ldC, ldC, Af_out, Asum_out, Ascale_out);
    return cudaGetLastError();
}
