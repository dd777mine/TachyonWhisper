#pragma once
// [Wispher-Custom] whisper/decoder/dec_w4a8.cuh — свой шаг декодера: ядра W4A8 на INT4-тензорных ядрах sm_75 (без распаковки весов).
// Включается ТОЛЬКО из whisper-dec-attn.cu (единая единица трансляции с ядрами внимания и состоянием слотов).
//
// Веса (блоб WD41, scripts/ops/make_wdec.py): W·H256 по K, INT4 с масштабом группы 32 = srow[n]·u (u 1..16),
// раскладка [K/128][N][64 Б] (слова 4x4 транспонированы, как у энкодера), u — [K/128][N][4 Б].
// Активации: строка (токен) после LN (без аффинных γ/β — вшиты в веса) и того же поворота H256 -> INT8 с масштабом
// на слот K (128): sa[slot][m] = max/127 (масштаб на всю строку ломается на выбросах остаточного потока: шаг 3 сверки —
// отн. ошибка логитов 0.77); в IMMA s4 идут двумя полубайтовыми плоскостями q = 16·hi + lo (hi s4, lo u4, раскладка как
// у весов, 64 строки): c = mma.s4.s4(W, hi)·16 + mma.s4.u4(W, lo) — точное INT8-произведение, веса остаются INT4.
// acc (INT32, слот) += c·u по подгруппам k32; out = Σ_слоты acc·sa[slot][m] · srow[n] + bias[n].

#define WDQ_MP   64    // строк активаций (B <= 64)
#define WDQ_SLOT (WDQ_MP * 64)   // байт плоскости на слот

// без volatile: чистые инструкции — компилятор волен чередовать независимые цепочки (с volatile порядок вставок
// фиксирован, и каждая пара mma -> сдвиг -> mma ждала полную латентность IMMA: GEMM в 4-5 раз медленнее)
__device__ __forceinline__ void wdq_mma_ss_z(int & c0, int & c1, uint32_t a, uint32_t b) {
    asm("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%0,%1}, {%2}, {%3}, {%4,%4};\n" : "=r"(c0), "=r"(c1) : "r"(a), "r"(b), "r"(0));
}
__device__ __forceinline__ void wdq_mma_su(int & c0, int & c1, uint32_t a, uint32_t b) {
    asm("mma.sync.aligned.m8n8k32.row.col.s32.s4.u4.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n" : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
}
// загрузки через volatile-вставку: иначе LLVM опускает __ldg предзагрузки к месту использования (внутрь веток по строкам),
// и каждая mma ждёт DRAM — вся конвейеризация весов/активаций пропадала (SASS: LDG прямо перед IMMA)
__device__ __forceinline__ uint4 wdq_ldg4(const void * p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t wdq_ldg1(const void * p) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ size_t wdq_word_off(int slot, int m, int w) {   // слово w (0..15, 8 значений) строки m в слоте
    const int pos = (w & 3) * 4 + (w >> 2);
    return ((size_t)slot * WDQ_MP + m) * 64 + pos * 4;
}
__device__ __forceinline__ uint32_t wdq_sel(const uint4 & v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// ---------------------------------------------------------------------------------------------------------------------
// GEMM: CTA = 10 варпов, варп = один слот K (его активации всех живых строк держатся в регистрах всё время ядра);
// CTA обходит тайлы по N (8 строк весов), частичные суммы 10 слотов (уже умноженные на sa[slot][m]) сводятся через SMEM
// (двойной буфер — один барьер на тайл), эпилог — сразу в f32. gridDim.y — группы по 10 слотов (K = 5120 -> 4 части):
// группа y пишет out + y·part_stride, bias добавляет только y = 0 (потребитель суммирует части).
// MT — тайлов строк по 8 (>= живых; строки >= B в плоскостях нулевые): циклы по строкам без ветвей.
// (Проверено и отброшено 2026-11-21: активации в SMEM + варпы по N — 1 варп на планировщик в узлах N = 1280,
//  ~8.6 такта на инструкцию, медленнее этой схемы.)
#define WDQ_KS 10
template<int MT>
__global__ void __launch_bounds__(32 * WDQ_KS, 1)
wdec_gemm_kernel(const uint8_t * __restrict__ Ahi, const uint8_t * __restrict__ Alo, const float * __restrict__ sa,
                 const uint8_t * __restrict__ W, const uint8_t * __restrict__ U, const float * __restrict__ srow,
                 const float * __restrict__ bias, int N, int nvalid, int B, float * __restrict__ out, int ldo, size_t part_stride) {
    extern __shared__ float wdq_red[];   // [2][KS][MT*2][32]
    constexpr int RW = MT * 2 * 32;      // float на варп в буфере сведения
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
    const int slot = blockIdx.y * WDQ_KS + warp;
    const int tiles = N / 8, gx = gridDim.x;

    uint32_t ah[MT][4], al[MT][4];
    float sf[MT][2];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const size_t o = ((size_t)slot * WDQ_MP + mt * 8 + r) * 64 + c * 16;
        const uint4 h = wdq_ldg4(Ahi + o), l = wdq_ldg4(Alo + o);
        ah[mt][0] = h.x; ah[mt][1] = h.y; ah[mt][2] = h.z; ah[mt][3] = h.w;
        al[mt][0] = l.x; al[mt][1] = l.y; al[mt][2] = l.z; al[mt][3] = l.w;
        const float2 sv = *(const float2 *)(sa + slot * WDQ_MP + mt * 8 + 2 * c);
        sf[mt][0] = sv.x; sf[mt][1] = sv.y;
    }
    float * outp = out + blockIdx.y * part_stride;
    const bool addb = blockIdx.y == 0;
    const uint8_t * Ws = W + (size_t)slot * N * 64 + r * 64 + c * 16;
    const uint8_t * Us = U + (size_t)slot * N * 4 + r * 4;

    int t = blockIdx.x;
    uint4 wv = make_uint4(0, 0, 0, 0), wn = wv, wf = wv; uint32_t uw = 0, un = 0, uf = 0;   // тайлы t, t+gx, t+2gx
    // [Wispher-Custom] srow/bias столбца нити в фазе сведения (n = t*8 + r: o & 31 == lane при шаге 32*KS) — тоже на 2 тайла
    // вперёд: прежде их LDG стоял за барьером в каждом тайле, и каждый тайл ждал полную латентность DRAM
    float sv = 0.f, svn = 0.f, svf = 0.f, bv = 0.f, bvn = 0.f, bvf = 0.f;
    if (t < tiles) { wv = wdq_ldg4(Ws + (size_t)t * 512); uw = wdq_ldg1(Us + (size_t)t * 32);
                     sv = __uint_as_float(wdq_ldg1(srow + t * 8 + r)); bv = addb ? __uint_as_float(wdq_ldg1(bias + t * 8 + r)) : 0.f; }
    if (t + gx < tiles) { wn = wdq_ldg4(Ws + (size_t)(t + gx) * 512); un = wdq_ldg1(Us + (size_t)(t + gx) * 32);
                          svn = __uint_as_float(wdq_ldg1(srow + (t + gx) * 8 + r)); bvn = addb ? __uint_as_float(wdq_ldg1(bias + (t + gx) * 8 + r)) : 0.f; }
    int it = 0;
    for (; t < tiles; t += gx, ++it) {
        if (t + 2 * gx < tiles) { wf = wdq_ldg4(Ws + (size_t)(t + 2 * gx) * 512); uf = wdq_ldg1(Us + (size_t)(t + 2 * gx) * 32);
                                  svf = __uint_as_float(wdq_ldg1(srow + (t + 2 * gx) * 8 + r)); bvf = addb ? __uint_as_float(wdq_ldg1(bias + (t + 2 * gx) * 8 + r)) : 0.f; }
        int cc[MT][4][2];   // сначала все независимые mma.s4.s4, затем сдвиг и mma.s4.u4, затем свёртка с u
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) wdq_mma_ss_z(cc[mt][kk][0], cc[mt][kk][1], wdq_sel(wv, kk), ah[mt][kk]);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                cc[mt][kk][0] <<= 4; cc[mt][kk][1] <<= 4;
                wdq_mma_su(cc[mt][kk][0], cc[mt][kk][1], wdq_sel(wv, kk), al[mt][kk]);
            }
        float * red = wdq_red + (it & 1) * (WDQ_KS * RW);
        float * rw = red + warp * RW + lane;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int a0 = 0, a1 = 0;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int u = (int)__byte_perm(uw, 0, 0x4440 + kk);
                a0 += cc[mt][kk][0] * u; a1 += cc[mt][kk][1] * u;
            }
            rw[(mt * 2 + 0) * 32] = (float)a0 * sf[mt][0];
            rw[(mt * 2 + 1) * 32] = (float)a1 * sf[mt][1];
        }
        __syncthreads();
        const int n0 = t * 8;
        for (int o = tid; o < RW; o += 32 * WDQ_KS) {
            const int lo = o & 31, j = (o >> 5) & 1, mt = o >> 6;
            const int m = mt * 8 + 2 * (lo & 3) + j, n = n0 + (lo >> 2);
            if (m < B && n < nvalid) {
                float s = 0.f;
                #pragma unroll
                for (int w = 0; w < WDQ_KS; ++w) s += red[w * RW + o];
                outp[(size_t)m * ldo + n] = s * sv + bv;
            }
        }
        wv = wn; uw = un; wn = wf; un = uf;
        sv = svn; bv = bvn; svn = svf; bvn = bvf;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Подготовка строки активаций (CTA = строка m, K/8 нитей, нить — 8 подряд идущих значений, варп — блок Адамара 256):
// источник (MODE) -> [LN без аффинных] -> H256 -> INT8 (масштаб на слот 128) -> плоскости hi/lo + sa[slot][m]. Строки m >= B — нули.
enum { WDP_EMBED = 0, WDP_RESID = 1, WDP_IN = 2, WDP_GELU = 3 };

struct wdec_prep_args {
    int B, nctx;
    float * x;                                   // остаточный поток [64][1280]
    const float * part; int nparts; size_t part_stride;   // RESID: x += Σ part[p] (выходы GEMM, bias уже в части 0)
    const float * in;                            // IN/GELU: вход [64][K]
    const int * tok; const int * pos; const __half * te; const float * pe;   // EMBED
    uint8_t * hi; uint8_t * lo; float * sa;
    float eps;
};

__device__ __forceinline__ void wdq_ld8(float (&v)[8], const float * p) {
    const float4 a = *(const float4 *)p, b = *(const float4 *)(p + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
__device__ __forceinline__ void wdq_st8(float * p, const float (&v)[8]) {
    *(float4 *)p = make_float4(v[0], v[1], v[2], v[3]); *(float4 *)(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}

template<int NW, bool MAX>
__device__ __forceinline__ float wdq_block_red(float v, float * sm) {   // sm[NW]; сумма или максимум по блоку
    #pragma unroll
    for (int o = 16; o; o >>= 1) { const float p = __shfl_xor_sync(0xffffffffu, v, o); v = MAX ? fmaxf(v, p) : v + p; }
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = sm[0];
    #pragma unroll
    for (int w = 1; w < NW; ++w) s = MAX ? fmaxf(s, sm[w]) : s + sm[w];
    __syncthreads();
    return s;
}

template<int K, int MODE, bool LN>
__global__ void __launch_bounds__(K / 8) wdec_prep_kernel(wdec_prep_args p) {
    constexpr int NW = K / 256;
    __shared__ float sm[NW];
    const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, k0 = tid * 8;
    const int slot = tid >> 4, wi = tid & 15;
    if (m >= p.B) {
        *(uint32_t *)(p.hi + wdq_word_off(slot, m, wi)) = 0u;
        *(uint32_t *)(p.lo + wdq_word_off(slot, m, wi)) = 0u;
        if (wi == 0) p.sa[slot * WDQ_MP + m] = 0.f;
        return;
    }
    float v[8];
    if (MODE == WDP_EMBED) {
        const int tk = p.tok[m], ps = min(max(p.pos[m], 0), p.nctx - 1);
        const uint4 u = *(const uint4 *)(p.te + (size_t)tk * K + k0);
        const __half2 * h2 = (const __half2 *)&u;
        float pe[8];
        wdq_ld8(pe, p.pe + (size_t)ps * K + k0);
        #pragma unroll
        for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(h2[e]); v[2 * e] = f.x + pe[2 * e]; v[2 * e + 1] = f.y + pe[2 * e + 1]; }
        wdq_st8(p.x + (size_t)m * K + k0, v);
    } else if (MODE == WDP_RESID) {
        wdq_ld8(v, p.x + (size_t)m * K + k0);
        for (int q = 0; q < p.nparts; ++q) {
            float d[8];
            wdq_ld8(d, p.part + q * p.part_stride + (size_t)m * K + k0);
            #pragma unroll
            for (int e = 0; e < 8; ++e) v[e] += d[e];
        }
        wdq_st8(p.x + (size_t)m * K + k0, v);
    } else {
        wdq_ld8(v, p.in + (size_t)m * K + k0);
        if (MODE == WDP_GELU) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float x = v[e];
                v[e] = 0.5f * x * (1.f + tanhf(0.7978845608028654f * x * (1.f + 0.044715f * x * x)));
            }
        }
    }
    if (LN) {
        float s = 0.f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) s += v[e];
        const float mu = wdq_block_red<NW, false>(s, sm) * (1.f / K);
        float s2 = 0.f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) { v[e] -= mu; s2 += v[e] * v[e]; }
        const float rs = rsqrtf(wdq_block_red<NW, false>(s2, sm) * (1.f / K) + p.eps);
        #pragma unroll
        for (int e = 0; e < 8; ++e) v[e] *= rs;
    }
    // поворот Адамара блоком 256 (порядок Сильвестра, 1/16): индекс в блоке = lane*8 + e
    #pragma unroll
    for (int h = 1; h < 8; h <<= 1)
        #pragma unroll
        for (int e = 0; e < 8; ++e)
            if (!(e & h)) { const float a = v[e], b = v[e | h]; v[e] = a + b; v[e | h] = a - b; }
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const bool up = (lane & o) != 0;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float q = __shfl_xor_sync(0xffffffffu, v[e], o);
            v[e] = up ? q - v[e] : v[e] + q;
        }
    }
    float a = 0.f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) { v[e] *= 0.0625f; a = fmaxf(a, fabsf(v[e])); }
    #pragma unroll
    for (int o = 1; o < 16; o <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));   // слот 128 = 16 нитей
    const float inv = a > 0.f ? 127.f / a : 0.f;
    uint32_t wh = 0, wl = 0;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int q = max(-127, min(127, __float2int_rn(v[e] * inv)));
        wh |= (uint32_t)((q >> 4) & 15) << (4 * e);
        wl |= (uint32_t)(q & 15) << (4 * e);
    }
    *(uint32_t *)(p.hi + wdq_word_off(slot, m, wi)) = wh;
    *(uint32_t *)(p.lo + wdq_word_off(slot, m, wi)) = wl;
    if (wi == 0) p.sa[slot * WDQ_MP + m] = a * (1.f / 127.f);
}

// ---------------------------------------------------------------------------------------------------------------------
// K/V текущего шага (столбцы 1280..3839 выхода QKV) -> q8_0 в кэш self-внимания (строка b*n_ctx_slot + pos[b] слоя),
// плюс маска (j <= pos[b] -> 0, иначе -65504) для ядра self-внимания. CTA = строка, 8 варпов, варп = блок q8_0 (32).
// [Wispher-Custom] строка m пишет в слот кэша cs[m] (несколько строк одного слота за шаг — prefill подсказки; внимание идёт
// следующим ядром, поэтому все K/V шага уже записаны); завершённые строки (заполнение до кратного 8) не пишут ничего
__global__ void __launch_bounds__(256) wdec_kv_store_kernel(const float * __restrict__ qkv, int B, const int * __restrict__ pos,
                                                            const int * __restrict__ cs, const uint8_t * __restrict__ fin,
                                                            int n_ctx_slot, char * __restrict__ kl, char * __restrict__ vl,
                                                            __half * __restrict__ mask, int nctx, int write_mask) {
    const int m = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (m >= B || (fin && fin[m])) return;
    const int ps = pos[m];
    const size_t row = (size_t)cs[m] * n_ctx_slot + ps;
    for (int bi = warp; bi < 80; bi += 8) {
        const float x = qkv[(size_t)m * 3840 + 1280 + bi * 32 + lane];
        float a = fabsf(x);
        #pragma unroll
        for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        const float d = a / 127.f, id = d > 0.f ? 1.f / d : 0.f;
        char * blk = (bi < 40 ? kl : vl) + row * 1360 + (bi % 40) * 34;
        if (lane == 0) *(__half *)blk = __float2half(d);
        blk[2 + lane] = (char)__float2int_rn(x * id);
    }
    if (write_mask)
        for (int j = threadIdx.x; j < nctx; j += 256) mask[(size_t)m * nctx + j] = __float2half(j <= ps ? 0.f : -65504.f);
}
