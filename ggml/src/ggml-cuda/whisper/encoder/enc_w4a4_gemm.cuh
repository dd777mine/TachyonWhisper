#pragma once
// [Wispher-Custom] whisper/encoder/enc_w4a4_gemm.cuh — боевой INT4-GEMM W4A4 энкодера (sm_75, mma m8n8k32.s4 без распаковки).
// Включается ТОЛЬКО из whisper-encoder.cu (единая единица трансляции). Эталон и замеры — scripts/polygon/bench_w4a4_direct.cu.
//
// out[m,n] = epi( acc[m,n]·arow[m]·srow[n] + bias[n] ), веса — левый операнд mma (нить: строка весов n = ni*8 + lane/4,
// строки активаций m = q*8 + 2c + j). Без SMEM в основном цикле: фрагменты грузятся LDG.128 прямо в регистры (раскладка
// «группа-мажор» [слот][строки][64 Б]), двойной буфер, пачка загрузок следующей группы — после первого ni (один барьер ptxas).
// W4A_3B  (QKV/Out/FC1): веса G64·u (u 1..16), активации G64·m (m — целый множитель, enc_w4a4_quant.cuh); acc (INT32) += c·(u·m),
//         пара mma k32 цепочкой.
// W4A_FC2 (FC2): KT4 слотов INT4 (веса G32·u, активации G128 · fp16 sa) + K8/64 слотов INT8 (выбросы, sa8 · r8); acc — float, arow = 1.
//         Хвост K8 — из блоба (256 .. 1024): KT = K/128 = KT4 + K8/64, KT4·128 + K8 = 5120 -> KT4 = 80 − KT.
// Эпилоги: ACT (+bias), RESID (+bias + R, R может совпадать с out), GELU (gelu(+bias)). Строки m >= M не пишутся.
// Персистентная сетка: блоки по 8 варпов (4x2, тайл 128x128) обходят таблицу тайлов (группы по 8 тайлов M).

enum { W4A_3B = 0, W4A_FC2 = 1 };
enum { W4A_ACT = 0, W4A_RESID = 1, W4A_GELU = 2, W4A_QKV4 = 3, W4A_GELUQ = 4 };

// W4A_GELUQ (FC1): gelu(+bias) сразу квантуется во вход FC2 (формат wenc_w4a_quant_fc2) — без записи fp16 y1 и отдельного ядра:
// столбцы < 4864 — INT4 группа 128 (= тайл блока по N: максимум двух варпов wn через SMEM и именованный барьер на пару),
// масштаб fp16 max/7; столбцы >= 4864 — INT8 слотами по 64 (= тайл варпа), масштаб fp16 max/127. Пишутся все строки < Mp.

// W4A_QKV4 (QKV с N = 3840, варп = ровно одна голова): Q и K -> H64 + s4 на токен-голову (масштаб max/7) прямо из эпилога,
// без записи fp16 и без сглаживания K (после H64 оно не нужно: WER 36.7% против 37.7% со средним чанка);
// V -> fp16 в out как обычно + max|V| по каналу и чанку (atomicMax по битам float >= 0) для ядра квантования V.
struct w4a_qkv_dst {
    uint8_t * q4 = nullptr, * k4 = nullptr;   // [M][NH][32 Б], младший полубайт — чётный канал
    float * sq = nullptr, * sk = nullptr;     // [M][NH]
    float * vmax = nullptr;                   // [B_chunk][NH][64], обнулён до запуска
    uint8_t * a2 = nullptr; __half * s2 = nullptr;   // GELUQ: A и масштабы входа FC2 (раскладка wenc_w4a_quant_fc2)
    int fc2k4 = 4864;                         // GELUQ: число INT4-каналов входа FC2 (5120 − хвост K8), кратно 128
    int rot = 1;                              // 1 — повернуть Q/K H64 здесь; 0 — поворот уже в весах блоба (флаг бит 0), эпилог дешевле
};

static constexpr int W4K_WTM = WENC_W4A_WTM, W4K_WM = 4, W4K_WN = 2, W4K_BM = W4K_WM * W4K_WTM, W4K_BN = W4K_WN * 64;
static constexpr int W4K_NT = 32 * W4K_WM * W4K_WN, W4K_MI = W4K_WTM / 8, W4K_NI = 8;
static constexpr int W4K_ES = 68, W4K_ER = 8;    // эпилог: приватный SMEM варпа float [ER][ES] (ES = 68 — без конфликтов банков);
// ER = 8: SMEM 17.9 КБ <= 32 КБ — Turing берёт конфигурацию 32 КБ shared / 64 КБ L1 (при ER = 16 было 35.8 КБ -> L1 лишь 32 КБ)
static constexpr int W4K_SMEM_E = (W4K_NT / 32) * W4K_ER * W4K_ES * 4;     // затем GELUQ: максимумы строк [2][8 варпов][ER]
static constexpr int W4K_SMEM = W4K_SMEM_E + 2 * (W4K_NT / 32) * W4K_ER * 4;
static constexpr int W4K_KT4 = 38, W4K_K4 = W4K_KT4 * 128;   // FC2 при хвосте 256 (по умолчанию qx.k4; хвост — из блоба)

__device__ __forceinline__ void w4k_mma4_z(int & c0, int & c1, uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%0,%1}, {%2}, {%3}, {%4,%4};\n" : "=r"(c0), "=r"(c1) : "r"(a), "r"(b), "r"(0));
}
__device__ __forceinline__ void w4k_mma4(int & c0, int & c1, uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n" : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
}
__device__ __forceinline__ void w4k_mma8_z(int & c0, int & c1, uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%4};\n" : "=r"(c0), "=r"(c1) : "r"(a), "r"(b), "r"(0));
}
__device__ __forceinline__ void w4k_mma8(int & c0, int & c1, uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n" : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
}
__device__ __forceinline__ float w4k_i2f(int x) { return __int_as_float(x + 0x4B400000) - 12582912.f; }   // |x| < 2^22
__device__ __forceinline__ void w4k_ld4(uint32_t (&r)[4], const uint8_t * p) {
    const uint4 v = __ldg((const uint4 *)p); r[0] = v.x; r[1] = v.y; r[2] = v.z; r[3] = v.w;
}
// GELU (tanh-приближение) на аппаратном tanh.approx.f32 (sm_75+): ~6 инструкций против ~30 у tanhf — эпилог FC1 не тормозит IMMA;
// погрешность tanh ~2^-11 несущественна (выход FC1 дальше квантуется в INT4)
// w4k_gelu2 = 2·gelu(x) = x + x·tanh(x·(k + k·a·x²)): FMUL, FFMA, FMUL, MUFU, FFMA (против 7 + MUFU); множитель 0.5
// GELUQ переносит в масштаб квантования (точно: степень двойки), GELU — домножает.
__device__ __forceinline__ float w4k_gelu2(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * fmaf(x * x, 0.79788456080286535588f * 0.044715f, 0.79788456080286535588f)));
    return fmaf(x, t, x);
}
__device__ __forceinline__ float w4k_gelu(float x) { return 0.5f * w4k_gelu2(x); }
__device__ __forceinline__ uint32_t w4k_sel(const uint4 & v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

template<int EPI, int MODE>
__global__ void __launch_bounds__(W4K_NT, 1)
wenc_w4a_gemm_kernel(const uint8_t * __restrict__ A, const uint8_t * __restrict__ W, const void * __restrict__ sap, const uint8_t * __restrict__ swp,
                     const float * __restrict__ arow, const float * __restrict__ srow, const float * __restrict__ bias,
                     const __half * R, __half * out, const int2 * __restrict__ tiles,
                     int M, int Mp, int N, int K, int zero, int pp, w4a_qkv_dst qx) {
    extern __shared__ __align__(16) uint8_t w4k_smem[];
    using AccT = typename std::conditional<EPI == W4A_FC2, float, int>::type;
    constexpr int MI = W4K_MI, NI = W4K_NI, WTM = W4K_WTM;

    // pp («пинг-понг»): две четвёрки варпов (set 0 — варпы 0..3, строки тайла 0..63; set 1 — 4..7, строки 64..127), set 1 отстаёт
    // на полтайла (именованные барьеры 5/6 в середине и начале тайла) — эпилог одной четвёрки идёт под основной цикл другой;
    // планировщик SM (варп % 4) держит по варпу каждой четвёрки. Пара GELUQ (тот же wm, wn 0/1) — внутри четвёрки (варп ^ 2).
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, set = warp >> 2;
    const int wm = pp ? set * 2 + (warp & 1) : warp % W4K_WM, wn = pp ? (warp >> 1) & 1 : warp / W4K_WM;
    const int wpair = pp ? warp ^ 2 : warp ^ 4;
    const int r = lane >> 2, c = lane & 3;
    const int T = (Mp / W4K_BM) * (N / W4K_BN), KT = K / 128, MB = Mp / WTM, N64 = N / 64;
    const size_t gsa = (size_t)Mp * 64, gsb = (size_t)N * 64;
    int t = blockIdx.x;
    const int KT4 = EPI == W4A_FC2 ? 80 - KT : 0, KMID = (KT >> 1) & ~1;   // FC2: слоты INT4; середина K для pp
    if (t >= T || (KT & 1)) return;
    int m0, n0;
    { const int2 q = tiles[t]; m0 = q.x; n0 = q.y; }

    auto abase = [&](int tm0) { return A + (size_t)(tm0 + wm * WTM + r) * 64 + c * 16; };
    auto bbase = [&](int tn0) { return W + (size_t)(tn0 + wn * 64 + r) * 64 + c * 16; };
    constexpr int UB = EPI == W4A_3B ? 16 : 32;   // байт u на нить и группу
    auto ld_scales = [&](int tm0, int tn0, int g, uint4 & sa_, uint4 (&sb_)[2]) {
        sa_ = __ldg((const uint4 *)((const uint8_t *)sap + ((size_t)g * MB + tm0 / WTM + wm) * 64 + c * 16));
        const uint8_t * pu = swp + ((size_t)g * N64 + (tn0 >> 6) + wn) * (8 * UB) + r * UB;
        sb_[0] = __ldg((const uint4 *)pu);
        if (EPI != W4A_3B) sb_[1] = __ldg((const uint4 *)(pu + 16));
    };

    uint32_t fa[2][MI][4], fb[2][NI][4];
    uint4 sa[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)}, sb[2][2] = {{sa[0], sa[0]}, {sa[0], sa[0]}};

    auto burst = [&](auto bc, int pm0, int pn0, int g, int dz) {
        constexpr int B = decltype(bc)::value;
        const uint8_t * qa = abase(pm0) + g * gsa + dz, * qb = bbase(pn0) + g * gsb + dz;
        #pragma unroll
        for (int mi = 0; mi < MI; ++mi) w4k_ld4(fa[B][mi], qa + mi * 512);
        #pragma unroll
        for (int ni = 0; ni < NI; ++ni) w4k_ld4(fb[B][ni], qb + ni * 512);
        ld_scales(pm0, pn0, g, sa[B], sb[B]);
    };

    burst(std::integral_constant<int, 0>{}, m0, n0, 0, 0);

    bool first = true;
    for (;;) {
        const int tn = t + gridDim.x;
        const bool has_next = tn < T;
        int2 nx = make_int2(m0, n0);
        if (has_next) nx = tiles[tn];

        AccT acc[MI][NI][2];
        #pragma unroll
        for (int mi = 0; mi < MI; ++mi)
            #pragma unroll
            for (int ni = 0; ni < NI; ++ni) { acc[mi][ni][0] = 0; acc[mi][ni][1] = 0; }
        // pp: set 1 начинает тайл после середины этого тайла у set 0 (бар. 5); set 0 начинает следующий тайл после середины
        // предыдущего у set 1 (бар. 6). Каждое arrive (128 нитей) спарено с одним sync (128) другой четвёрки.
        if (pp && (set == 1 || !first)) asm volatile("bar.sync %0, 256;" :: "r"(set == 1 ? 5 : 6) : "memory");
        auto pp_mid = [&]() { asm volatile("bar.arrive %0, 256;" :: "r"(set == 0 ? 5 : 6) : "memory"); };

        auto group = [&](auto bc, auto tlc, int pm0, int pn0, int pg) {
            constexpr int B = decltype(bc)::value;
            constexpr bool TL = decltype(tlc)::value;   // FC2: слот INT8
            float saf[MI][2];
            int sh[MI][2][2];
            #pragma unroll
            for (int q = 0; q < MI; ++q) {
                const uint32_t w = w4k_sel(sa[B], q);
                if (EPI == W4A_FC2) {
                    saf[q][0] = __half2float(__ushort_as_half((unsigned short)(w & 0xFFFF)));
                    saf[q][1] = __half2float(__ushort_as_half((unsigned short)(w >> 16)));
                } else {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j)
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) sh[q][j][h] = (int)__byte_perm(w, 0, 0x4440 + j * 2 + h);
                }
            }
            int pc[MI][2][2], pu[2] = {0, 0};   // 3b-конвейер: результаты пар mma шага ni-1 и его множители u
            #pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                if constexpr (EPI == W4A_FC2) {
                    const uint32_t uw = w4k_sel(sb[B][ni >> 2], ni & 3);
                    if constexpr (TL) {
                        const float r8 = __uint_as_float(uw);
                        #pragma unroll
                        for (int q = 0; q < MI; ++q) {
                            int c0, c1;
                            w4k_mma8_z(c0, c1, fb[B][ni][0], fa[B][q][0]);
                            #pragma unroll
                            for (int kk = 1; kk < 4; ++kk) w4k_mma8(c0, c1, fb[B][ni][kk], fa[B][q][kk]);
                            acc[q][ni][0] = fmaf(w4k_i2f(c0), saf[q][0] * r8, acc[q][ni][0]);
                            acc[q][ni][1] = fmaf(w4k_i2f(c1), saf[q][1] * r8, acc[q][ni][1]);
                        }
                    } else {
                        int u[4];
                        #pragma unroll
                        for (int kk = 0; kk < 4; ++kk) u[kk] = (int)__byte_perm(uw, 0, 0x4440 + kk);
                        #pragma unroll
                        for (int q = 0; q < MI; ++q) {
                            int cc[4][2];
                            #pragma unroll
                            for (int kk = 0; kk < 4; ++kk) w4k_mma4_z(cc[kk][0], cc[kk][1], fb[B][ni][kk], fa[B][q][kk]);
                            #pragma unroll
                            for (int j = 0; j < 2; ++j) {
                                const int s = cc[0][j] * u[0] + cc[1][j] * u[1] + cc[2][j] * u[2] + cc[3][j] * u[3];
                                acc[q][ni][j] = fmaf(w4k_i2f(s), saf[q][j], acc[q][ni][j]);
                            }
                        }
                    }
                } else {
                    const uint32_t uw = w4k_sel(sb[B][0], ni >> 1);
                    const int u0 = (int)__byte_perm(uw, 0, 0x4440 + (ni & 1) * 2), u1 = (int)__byte_perm(uw, 0, 0x4441 + (ni & 1) * 2);
                    int nc[MI][2][2];
                    #pragma unroll
                    for (int q = 0; q < MI; ++q)
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            int c0, c1;
                            w4k_mma4_z(c0, c1, fb[B][ni][2 * h], fa[B][q][2 * h]);
                            w4k_mma4(c0, c1, fb[B][ni][2 * h + 1], fa[B][q][2 * h + 1]);
                            nc[q][h][0] = c0; nc[q][h][1] = c1;
                            if (ni > 0) {   // хвост шага ni-1 вперемешку с mma шага ni
                                acc[q][ni - 1][0] += pc[q][h][0] * (pu[h] * sh[q][0][h]);
                                acc[q][ni - 1][1] += pc[q][h][1] * (pu[h] * sh[q][1][h]);
                            }
                        }
                    #pragma unroll
                    for (int q = 0; q < MI; ++q)
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) { pc[q][h][0] = nc[q][h][0]; pc[q][h][1] = nc[q][h][1]; }
                    pu[0] = u0; pu[1] = u1;
                    if (ni == NI - 1) {
                        #pragma unroll
                        for (int q = 0; q < MI; ++q)
                            #pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                acc[q][NI - 1][0] += pc[q][h][0] * (pu[h] * sh[q][0][h]);
                                acc[q][NI - 1][1] += pc[q][h][1] * (pu[h] * sh[q][1][h]);
                            }
                    }
                }
                if (ni == 1) {   // пачка следующей группы — безусловно, после дожидания буфера B (общий барьер ptxas)
                    uint32_t dep = sa[B].x | sb[B][0].x;
                    if (EPI == W4A_FC2) dep |= sb[B][1].x;
                    #pragma unroll
                    for (int q = 0; q < MI; ++q) dep |= fa[B][q][0];
                    #pragma unroll
                    for (int j = 0; j < NI; ++j) dep |= fb[B][j][0];
                    burst(std::integral_constant<int, 1 - B>{}, pm0, pn0, pg, (int)dep & zero);
                }
            }
        };

        using B0 = std::integral_constant<int, 0>;
        using B1 = std::integral_constant<int, 1>;
        using T0 = std::integral_constant<bool, false>;
        using T1 = std::integral_constant<bool, true>;
        if constexpr (EPI == W4A_FC2) {
            for (int g = 0; g < KT4; g += 2) {
                if (pp && g == KMID) pp_mid();
                group(B0{}, T0{}, m0, n0, g + 1);
                group(B1{}, T0{}, m0, n0, g + 2);
            }
            for (int g = KT4; g < KT; g += 2) {
                if (pp && g == KMID) pp_mid();
                group(B0{}, T1{}, m0, n0, g + 1);
                const bool lastp = g + 2 == KT;
                group(B1{}, T1{}, lastp ? nx.x : m0, lastp ? nx.y : n0, lastp ? 0 : g + 2);
            }

        } else {
            for (int g = 0; g < KT; g += 2) {
                group(B0{}, T0{}, m0, n0, g + 1);
                const bool lastp = g + 2 == KT;
                group(B1{}, T0{}, lastp ? nx.x : m0, lastp ? nx.y : n0, lastp ? 0 : g + 2);
                if (pp && g + 2 == ((KT / 2 + 1) & ~1)) pp_mid();
            }
        }

        // эпилог тайла: float через приватный SMEM варпа, затем 8 значений строки на нить (+R) -> fp16, 16-байтные записи
        float * Es = (float *)(w4k_smem + warp * W4K_ER * W4K_ES * 4);
        // QKV4: часть (0 Q, 1 K, 2 V) и голова варпа; V — максимумы по 8 каналам нити для чанка первой строки варпа и следующего
        const int qpart = MODE == W4A_QKV4 ? (n0 + wn * 64) / WENC_K : 2, qhead = ((n0 + wn * 64) % WENC_K) / 64;
        const int vb_lo = (m0 + wm * WTM) / WIA_TOK;
        float vm1[8], vm2[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) { vm1[e] = 0.f; vm2[e] = 0.f; }
        float2 bs[NI];   // .x — bias, .y — srow столбца нити n = ni*8 + r
        #pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            const int col = n0 + wn * 64 + ni * 8 + r;
            bs[ni] = make_float2(__ldg(bias + col), __ldg(srow + col));
        }
        // GELUQ: максимум строки по 64 столбцам варпа — в фазе 1 из регистров (свёртка xor 4/8/16 по r), в SMEM
        // xs[чётность eh][варп][строка]; фаза 2 только квантует (без цепочки LDS -> shfl -> барьер): FC1 5.41M -> 4.95M тактов.
        // Для QKV4 так же вышло хуже (3.57M -> 3.81M) — там максимум считается в фазе 2.
        constexpr bool rowmax = MODE == W4A_GELUQ;
        const bool i8 = MODE == W4A_GELUQ && n0 >= qx.fc2k4;    // GELUQ: хвост выбросов (тайл блока целиком в нём: k4 кратно 128)
        #pragma unroll
        for (int eh = 0; eh < WTM / W4K_ER; ++eh) {
            float * xs = (float *)(w4k_smem + W4K_SMEM_E) + (eh & 1) * (W4K_NT / 32) * W4K_ER;
            #pragma unroll
            for (int q = 0; q < W4K_ER / 8; ++q) {
                const int mi = eh * (W4K_ER / 8) + q;
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int rr = q * 8 + 2 * c + j;
                    const float ar = EPI == W4A_FC2 ? 1.f : __ldg(arow + m0 + wm * WTM + mi * 8 + 2 * c + j);
                    float pm = 0.f;
                    #pragma unroll
                    for (int ni = 0; ni < NI; ++ni) {
                        float v = (float)acc[mi][ni][j] * ar * bs[ni].y + bs[ni].x;
                        if (MODE == W4A_GELU) v = w4k_gelu(v);
                        if (MODE == W4A_GELUQ) v = w4k_gelu2(v);   // 2·gelu: масштабы ниже — с поправкой 1/2
                        Es[rr * W4K_ES + ni * 8 + r] = v;
                        pm = fmaxf(pm, fabsf(v));
                    }
                    if constexpr (rowmax) {
                        #pragma unroll
                        for (int o = 4; o < 32; o <<= 1) pm = fmaxf(pm, __shfl_xor_sync(0xffffffffu, pm, o));
                        if (r == 0) xs[warp * W4K_ER + rr] = pm;
                    }
                }
            }
            if (MODE == W4A_GELUQ && !i8) asm volatile("bar.sync %0, %1;" :: "r"(1 + wm), "r"(64) : "memory");   // пара варпов wn = 0/1
            else __syncwarp();
            if constexpr (MODE == W4A_GELUQ) {
                #pragma unroll
                for (int i = 0; i < W4K_ER / 4; ++i) {
                    const int rr = i * 4 + (lane >> 3), ch = lane & 7;
                    const int row = m0 + wm * WTM + eh * W4K_ER + rr;
                    const float4 p0 = *(const float4 *)(Es + rr * W4K_ES + ch * 8), p1 = *(const float4 *)(Es + rr * W4K_ES + ch * 8 + 4);
                    const float f[8] = { p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w };
                    float m = xs[warp * W4K_ER + rr];
                    if (!i8) {
                        m = fmaxf(m, xs[wpair * W4K_ER + rr]);
                        const __half sh = __float2half_rn(m * (1.f / 14.f));   // m — максимум 2·gelu
                        const float sv = __half2float(sh), inv = sv > 0.f ? __fdividef(0.5f, sv) : 0.f;
                        const int slot = n0 >> 7;
                        *(uint32_t *)(qx.a2 + w4a_word_off(slot, Mp, row, wn * 8 + ch)) = w4a_pack8(f, inv);
                        if (wn == 0 && ch == 0) qx.s2[w4a_sa_idx(slot, Mp, row)] = sh;
                    } else {
                        const __half sh = __float2half_rn(m * (1.f / 254.f));
                        const float sv = __half2float(sh), inv = sv > 0.f ? __fdividef(0.5f, sv) : 0.f;
                        const int slot = (qx.fc2k4 >> 7) + ((n0 - qx.fc2k4) >> 6) + wn;
                        uint32_t w[2] = { 0, 0 };
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) w[e >> 2] |= (uint32_t)(max(-127, min(127, __float2int_rn(f[e] * inv))) & 0xFF) << (8 * (e & 3));
                        *(uint2 *)(qx.a2 + ((size_t)slot * Mp + row) * 64 + ch * 8) = make_uint2(w[0], w[1]);
                        if (ch == 0) qx.s2[w4a_sa_idx(slot, Mp, row)] = sh;
                    }
                }
                __syncwarp();
                continue;
            }
            #pragma unroll
            for (int i = 0; i < W4K_ER / 4; ++i) {
                const int rr = i * 4 + (lane >> 3), ch = lane & 7;
                const int row = m0 + wm * WTM + eh * W4K_ER + rr;
                if (MODE == W4A_QKV4 && qpart < 2) {   // Q/K -> s4 (масштаб max/7 на токен-голову); при rot — сначала H64 (биты 0..2 — регистры, 3..5 — нити ch)
                    const float4 p0 = *(const float4 *)(Es + rr * W4K_ES + ch * 8), p1 = *(const float4 *)(Es + rr * W4K_ES + ch * 8 + 4);
                    float f[8] = { p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w };
                    if (qx.rot) {
                        #pragma unroll
                        for (int hb = 1; hb < 8; hb <<= 1)
                            #pragma unroll
                            for (int e = 0; e < 8; ++e)
                                if (!(e & hb)) { const float x = f[e], y = f[e | hb]; f[e] = x + y; f[e | hb] = x - y; }
                        #pragma unroll
                        for (int o = 1; o < 8; o <<= 1) {
                            const bool hi = (ch & o) != 0;
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) { const float p = __shfl_xor_sync(0xffffffffu, f[e], o); f[e] = hi ? p - f[e] : f[e] + p; }
                        }
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) f[e] *= 0.125f;
                    }
                    float mx = 0.f;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) mx = fmaxf(mx, fabsf(f[e]));
                    #pragma unroll
                    for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                    const float sc = fmaxf(mx, 1e-8f) * (1.f / 7.f), inv = __fdividef(1.f, sc);
                    if (row < M) {
                        const uint32_t w = w4a_pack8(f, inv);
                        const size_t th = (size_t)row * WENC_NH + qhead;
                        *(uint32_t *)((qpart ? qx.k4 : qx.q4) + th * 32 + ch * 4) = w;
                        if (ch == 0) (qpart ? qx.sk : qx.sq)[th] = sc;
                    }
                    continue;
                }
                if (row < M) {
                    const float4 p0 = *(const float4 *)(Es + rr * W4K_ES + ch * 8), p1 = *(const float4 *)(Es + rr * W4K_ES + ch * 8 + 4);
                    float f[8] = { p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w };
                    const size_t o = (size_t)row * N + n0 + wn * 64 + ch * 8;
                    if (MODE == W4A_QKV4) {   // V: максимум по каналу для своего чанка
                        const bool lo = row / WIA_TOK == vb_lo;
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) { if (lo) vm1[e] = fmaxf(vm1[e], fabsf(f[e])); else vm2[e] = fmaxf(vm2[e], fabsf(f[e])); }
                    }
                    if (MODE == W4A_RESID) {
                        const uint4 rv = *(const uint4 *)(R + o);
                        const __half2 * rh = (const __half2 *)&rv;
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) { const float2 x = __half22float2(rh[e]); f[2 * e] += x.x; f[2 * e + 1] += x.y; }
                    }
                    uint4 ov;
                    __half2 * oh = (__half2 *)&ov;
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) oh[e] = __floats2half2_rn(f[2 * e], f[2 * e + 1]);
                    *(uint4 *)(out + o) = ov;
                }
            }
            __syncwarp();
        }
        if (MODE == W4A_QKV4 && qpart == 2) {   // свёртка по 4 строкам нитей (xor 8, 16) и атомики нитей 0..7
            const int rlast = min(m0 + wm * WTM + WTM - 1, M - 1);
            const bool two = rlast / WIA_TOK != vb_lo;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                vm1[e] = fmaxf(vm1[e], __shfl_xor_sync(0xffffffffu, vm1[e], 8));
                vm1[e] = fmaxf(vm1[e], __shfl_xor_sync(0xffffffffu, vm1[e], 16));
                vm2[e] = fmaxf(vm2[e], __shfl_xor_sync(0xffffffffu, vm2[e], 8));
                vm2[e] = fmaxf(vm2[e], __shfl_xor_sync(0xffffffffu, vm2[e], 16));
            }
            if (lane < 8 && m0 + wm * WTM < M) {
                int * p1 = (int *)qx.vmax + ((size_t)vb_lo * WENC_NH + qhead) * 64 + lane * 8;
                #pragma unroll
                for (int e = 0; e < 8; ++e) atomicMax(p1 + e, __float_as_int(vm1[e]));
                if (two) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) atomicMax(p1 + WENC_NH * 64 + e, __float_as_int(vm2[e]));
                }
            }
        }
        first = false;
        if (!has_next) break;
        t = tn; m0 = nx.x; n0 = nx.y;
        if (pp) asm volatile("bar.sync %0, 128;" :: "r"(7 + set) : "memory");   // четвёрка вместе (общие строки в L1)
        else __syncthreads();   // держит варпы блока рядом (общие строки фрагментов в L1)
    }
    if (pp && set == 0) asm volatile("bar.sync 6, 256;" ::: "memory");   // спарить последнее arrive set 1
}

// таблица тайлов (группы по 8 тайлов M, внутри — по N): кэш на (Mp, N)
static const int2 * wenc_w4a_tiles(int Mp, int N) {
    struct ent { int Mp, N; int2 * d; };
    static std::vector<ent> cache;
    for (const ent & e : cache) if (e.Mp == Mp && e.N == N) return e.d;
    const int nM = Mp / W4K_BM, nN = N / W4K_BN, T = nM * nN, GM = 8;
    std::vector<int2> h(T);
    for (int t = 0; t < T; ++t) {
        const int grp = t / (GM * nN), fm = grp * GM, gsz = std::min(nM - fm, GM), r = t % (GM * nN);
        h[t] = make_int2((fm + r % gsz) * W4K_BM, (r / gsz) * W4K_BN);
    }
    int2 * d = nullptr;
    if (cudaMalloc(&d, T * sizeof(int2)) != cudaSuccess) return nullptr;
    cudaMemcpy(d, h.data(), T * sizeof(int2), cudaMemcpyHostToDevice);
    cache.push_back({Mp, N, d});
    return d;
}

template<int EPI, int MODE>
static cudaError_t wenc_w4a_gemm(const uint8_t * A, const void * sap, const float * arow, const wenc_w4a_node & w,
                                 const __half * R, __half * out, int M, int Mp, cudaStream_t st, const w4a_qkv_dst & qx = w4a_qkv_dst()) {
    static int nsm = 0;
    if (!nsm) {
        int dev = 0; cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        cudaFuncSetAttribute(wenc_w4a_gemm_kernel<EPI, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, W4K_SMEM);
        cudaFuncSetAttribute(wenc_w4a_gemm_kernel<EPI, MODE>, cudaFuncAttributePreferredSharedMemoryCarveout, 0);   // максимум L1
    }
    if (Mp % W4K_BM || w.N % W4K_BN || (w.K / 128) & 1) return cudaErrorInvalidValue;
    const int2 * tiles = wenc_w4a_tiles(Mp, w.N);
    if (!tiles) return cudaErrorMemoryAllocation;
    const int T = (Mp / W4K_BM) * (w.N / W4K_BN);
    // пинг-понг четвёрок варпов — только K 1280 (3B): FC1 -1.9%, QKV -3.4%, Out -4.3% (ncu); FC2 +1.6% (L1 hit 64 -> 50%) — выкл.
    static const int pp_env = [] { const char * e = getenv("WENC_W4A_PP"); return e ? atoi(e) : 1; }();
    const int pp = EPI == W4A_3B ? pp_env : 0;
    wenc_w4a_gemm_kernel<EPI, MODE><<<std::min(nsm, T), W4K_NT, W4K_SMEM, st>>>(
        A, w.w, sap, w.u, arow, w.srow, w.bias, R, out, tiles, M, Mp, w.N, w.K, 0, pp, qx);
    return cudaGetLastError();
}
