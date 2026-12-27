#pragma once
// [Wispher-Custom] whisper/encoder/enc_attn_int8.cuh — INT8 Flash Attention энкодера (Turing, mma.m8n8k16).
//
// Схема (по мотивам SageAttention):
//   1) wenc_ia_stats_kernel : на (чанк, голова) считает среднее K по токенам (сглаживание K: q·(k-μ) отличается от q·k на
//      константу строки, softmax инвариантен) и масштаб V по каналам sv[d] = max|V[:,d]|/127.
//   2) wenc_ia_quant_kernel : Q -> INT8 (масштаб на токен-голову), K-μ -> INT8 (масштаб на токен-голову),
//      V -> INT8 по каналам и сразу ТРАНСПОНИРОВАН в Vt[чанк][голова][d][1536 ключей] с перестановкой ключей внутри
//      блока 16 (так P из аккумулятора S ложится в A-фрагмент mma без обмена между лейнами).
//   3) wenc_ia_flash_kernel : S = Q·Kᵀ (s8·s8 -> s32), онлайн-softmax во float (exp2), P -> u8 (p*255, p<=1),
//      O += P·V (u8·s8 -> s32). Каждый варп владеет 16 строками Q и ВСЕМИ 64 ключами тайла: ни одного обмена
//      между варпами, один __syncthreads на тайл.
// Перестановка ключей: позиция p = 4q + 2t + e (q = lane&3) в блоке k16 соответствует ключу 16*kc + 8t + 2q + e.
// Требует: whisper/common/ptx_sm75.cuh; макросы WENC_K (1280), WENC_NH (20), WENC_DH (64).

#define WIA_BQ        128                   // строк Q на CTA (8 варпов x 16)
#define WIA_BK        64                    // ключей на тайл
#define WIA_NTHREADS  256
#define WIA_PITCH     80                    // шаг строки в SMEM (байт): без конфликтов банков в ldmatrix
#define WIA_KPAD      1536                  // 1500 ключей, дополненные до кратного 64
#define WIA_NTILE     (WIA_KPAD / WIA_BK)   // 24
#define WIA_TOK       1500

struct alignas(16) wenc_ia_smem {
    uint8_t k [2][WIA_BK][WIA_PITCH];       // [буфер][ключ][d]
    uint8_t v [2][64][WIA_PITCH];           // [буфер][d][позиция ключа]
    float   sk[2][WIA_BK];                  // масштабы ключей тайла
};

// ---------------------------------------------------------------------------
//  1. Статистика на (чанк, голова): среднее K и масштаб V по каналам
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void wenc_ia_stats_kernel(const half * __restrict__ qkv, int ldq, float * __restrict__ stat)
{
    __shared__ float s_k[4][64], s_v[4][64];
    const int h = blockIdx.x, b = blockIdx.y;
    const int c = threadIdx.x & 63, g = threadIdx.x >> 6;
    const half * base = qkv + (size_t)(b * WIA_TOK) * ldq + h * 64 + c;
    float ks = 0.f, vm = 0.f;
    #pragma unroll 4
    for (int r = g; r < WIA_TOK; r += 4) {
        ks += __half2float(base[(size_t)r * ldq + WENC_K]);
        vm  = fmaxf(vm, fabsf(__half2float(base[(size_t)r * ldq + 2 * WENC_K])));
    }
    s_k[g][c] = ks; s_v[g][c] = vm;
    __syncthreads();
    if (g == 0) {
        const float km = (s_k[0][c] + s_k[1][c] + s_k[2][c] + s_k[3][c]) * (1.0f / WIA_TOK);
        const float vx = fmaxf(fmaxf(s_v[0][c], s_v[1][c]), fmaxf(s_v[2][c], s_v[3][c]));
        float * st = stat + (size_t)(b * WENC_NH + h) * 128;
        st[c]      = km;
        st[64 + c] = fmaxf(vx, 1e-8f) * (1.0f / 127.0f);
    }
}

// ---------------------------------------------------------------------------
//  2. Квантование Q, K, V
// ---------------------------------------------------------------------------
__device__ __forceinline__ float wenc_ia_warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ uint16_t wenc_ia_pack2(float a, float b, float inv) {
    const int x = max(-127, min(127, __float2int_rn(a * inv)));
    const int y = max(-127, min(127, __float2int_rn(b * inv)));
    return (uint16_t)((x & 0xFF) | ((y & 0xFF) << 8));
}

__global__ __launch_bounds__(256)
void wenc_ia_quant_kernel(const half * __restrict__ qkv, int ldq, const float * __restrict__ stat,
                          int8_t * __restrict__ q8, int8_t * __restrict__ k8, uint8_t * __restrict__ vt,
                          float * __restrict__ sq, float * __restrict__ sk)
{
    __shared__ uint8_t vtile[64][65];                       // [ключ][d]
    const int tb = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float * st = stat + (size_t)(b * WENC_NH + h) * 128;
    const float2 km  = reinterpret_cast<const float2 *>(st)[lane];
    const float2 svv = reinterpret_cast<const float2 *>(st + 64)[lane];
    const float isv0 = 1.0f / svv.x, isv1 = 1.0f / svv.y;

    #pragma unroll 2
    for (int i = 0; i < 8; ++i) {
        const int tl = warp * 8 + i, t = tb * 64 + tl;
        uint16_t pv = 0;
        if (t < WIA_TOK) {
            const size_t gtok = (size_t)b * WIA_TOK + t;
            const half * row = qkv + gtok * ldq + h * 64 + lane * 2;
            const float2 qf = __half22float2(*reinterpret_cast<const half2 *>(row));
            float2 kf = __half22float2(*reinterpret_cast<const half2 *>(row + WENC_K));
            const float2 vf = __half22float2(*reinterpret_cast<const half2 *>(row + 2 * WENC_K));
            kf.x -= km.x; kf.y -= km.y;
            const float mq = wenc_ia_warp_max(fmaxf(fabsf(qf.x), fabsf(qf.y)));
            const float mk = wenc_ia_warp_max(fmaxf(fabsf(kf.x), fabsf(kf.y)));
            const float sqv = fmaxf(mq, 1e-8f) * (1.0f / 127.0f);
            const float skv = fmaxf(mk, 1e-8f) * (1.0f / 127.0f);
            const size_t o = (gtok * WENC_NH + h);
            *reinterpret_cast<uint16_t *>(q8 + o * 64 + lane * 2) = wenc_ia_pack2(qf.x, qf.y, 1.0f / sqv);
            *reinterpret_cast<uint16_t *>(k8 + o * 64 + lane * 2) = wenc_ia_pack2(kf.x, kf.y, 1.0f / skv);
            if (lane == 0) { sq[o] = sqv; sk[o] = skv; }
            pv = wenc_ia_pack2(vf.x * isv0, vf.y * isv1, 1.0f);
        }
        vtile[tl][lane * 2]     = (uint8_t)(pv & 0xFF);
        vtile[tl][lane * 2 + 1] = (uint8_t)(pv >> 8);
    }
    __syncthreads();

    const int d = tid >> 2, part = tid & 3;                 // 16 позиций блока k16 номер part
    uint8_t outb[16];
    #pragma unroll
    for (int w = 0; w < 16; ++w) {
        const int key = 16 * part + 8 * ((w >> 1) & 1) + 2 * (w >> 2) + (w & 1);
        outb[w] = vtile[key][d];
    }
    *reinterpret_cast<uint4 *>(vt + ((size_t)(b * WENC_NH + h) * 64 + d) * WIA_KPAD + tb * 64 + part * 16)
        = *reinterpret_cast<const uint4 *>(outb);
}

// ---------------------------------------------------------------------------
//  3. Flash Attention INT8
// ---------------------------------------------------------------------------
#ifndef WIA_DELTA
#define WIA_DELTA 1.0f
#endif
__global__ __launch_bounds__(WIA_NTHREADS, 2)
void wenc_ia_flash_kernel(const int8_t * __restrict__ q8, const int8_t * __restrict__ k8,
                          const uint8_t * __restrict__ vt,
                          const float * __restrict__ sqa, const float * __restrict__ ska,
                          const float * __restrict__ stat,
                          half * __restrict__ out, int ldo, float scale)
{
    __shared__ wenc_ia_smem sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int l8 = lane >> 2, q4 = lane & 3, lrow = lane & 7, lmat = lane >> 3;
    const int h = blockIdx.y, b = blockIdx.z;
    const int cbase = b * WIA_TOK;
    const int rbase = blockIdx.x * WIA_BQ + warp * 16;      // первая строка Q варпа внутри чанка
    const float LOG2E = 1.4426950408889634f;

    uint32_t qf[2][4];
    float    rmul[2], mrow[2], lrow_[2];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int row = min(rbase + mt * 8 + l8, WIA_TOK - 1);
        const size_t g = (size_t)(cbase + row) * WENC_NH + h;
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc)
            qf[mt][kc] = *reinterpret_cast<const uint32_t *>(q8 + g * 64 + kc * 16 + q4 * 4);
        rmul[mt] = sqa[g] * scale * LOG2E;
        mrow[mt] = -1e30f; lrow_[mt] = 0.f;
    }
    float oacc[2][8][2];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int j = 0; j < 8; ++j) { oacc[mt][j][0] = 0.f; oacc[mt][j][1] = 0.f; }

    int iacc[2][8][2], lint[2] = {0, 0};
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int j = 0; j < 8; ++j) { iacc[mt][j][0] = 0; iacc[mt][j][1] = 0; }

    const int ld_key = tid >> 2, ld_part = tid & 3;
    uint4 kr, vr; float skr;
    auto gload = [&](int it) {
        const int kt = it * WIA_BK + ld_key;
        kr = (kt < WIA_TOK)
           ? *reinterpret_cast<const uint4 *>(k8 + ((size_t)(cbase + kt) * WENC_NH + h) * 64 + ld_part * 16)
           : make_uint4(0, 0, 0, 0);
        vr = *reinterpret_cast<const uint4 *>(vt + ((size_t)(b * WENC_NH + h) * 64 + ld_key) * WIA_KPAD + it * WIA_BK + ld_part * 16);
        const int kk = it * WIA_BK + tid;
        skr = (tid < WIA_BK && kk < WIA_TOK) ? ska[(size_t)(cbase + kk) * WENC_NH + h] : 0.f;
    };
    auto sstore = [&](int buf) {
        *reinterpret_cast<uint4 *>(&sm.k[buf][ld_key][ld_part * 16]) = kr;
        *reinterpret_cast<uint4 *>(&sm.v[buf][ld_key][ld_part * 16]) = vr;
        if (tid < WIA_BK) sm.sk[buf][tid] = skr;
    };

    gload(0); sstore(0);
    __syncthreads();

    for (int it = 0; it < WIA_NTILE; ++it) {
        const int buf = it & 1;
        if (it + 1 < WIA_NTILE) gload(it + 1);

        // ---- S = Q Kᵀ (INT32) ----
        int sacc[2][8][2];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int j = 0; j < 8; ++j) { sacc[mt][j][0] = 0; sacc[mt][j][1] = 0; }
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            uint32_t bf[8];
            #pragma unroll
            for (int j = 0; j < 8; j += 4) {
                uint32_t r4[4];
                wenc_ldmatrix_x4(r4, wenc_sptr(&sm.k[buf][(j + lmat) * 8 + lrow][kc * 16]));
                bf[j] = r4[0]; bf[j + 1] = r4[1]; bf[j + 2] = r4[2]; bf[j + 3] = r4[3];
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    wenc_mma_s8(sacc[mt][j][0], sacc[mt][j][1], qf[mt][kc], bf[j], sacc[mt][j][0], sacc[mt][j][1]);
        }

        // ---- онлайн-softmax (в «масштабированных» единицах: u = S_int * sk, затем * rmul) ----
        // INT32 -> float без I2F: 0x4B400000 + x даёт float 12582912 + x; константу вычитаем внутри FMA.
        float u[2][8][2];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 sc = *reinterpret_cast<const float2 *>(&sm.sk[buf][j * 8 + q4 * 2]);
            const float n0 = -12582912.0f * sc.x, n1 = -12582912.0f * sc.y;
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                u[mt][j][0] = fmaf(__int_as_float(sacc[mt][j][0] + 0x4B400000), sc.x, n0);
                u[mt][j][1] = fmaf(__int_as_float(sacc[mt][j][1] + 0x4B400000), sc.y, n1);
            }
        }
        if (it == WIA_NTILE - 1) {                           // последний (неполный) тайл: маска ключей >= 1500
            const int kb = it * WIA_BK + q4 * 2;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    if (kb + j * 8     >= WIA_TOK) u[mt][j][0] = -1e30f;
                    if (kb + j * 8 + 1 >= WIA_TOK) u[mt][j][1] = -1e30f;
                }
        }
        float alpha[2], mnew[2]; bool changed = false;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            float tmax = -1e30f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) tmax = fmaxf(tmax, fmaxf(u[mt][j][0], u[mt][j][1]));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            // Опорный максимум обновляется, только если истинный вырос больше чем на WIA_DELTA (log2): P считается от опоры+DELTA, p <= 1
            // сохраняется, а дорогой сброс (INT32->float, FADD, FMUL по 32 аккумуляторам) случается редко. Цена: 1 бит точности P при DELTA=1.
            mnew[mt]  = (tmax * rmul[mt] > mrow[mt] + WIA_DELTA) ? tmax * rmul[mt] : mrow[mt];
            alpha[mt] = wenc_ex2(mrow[mt] - mnew[mt]);
            changed  |= (mnew[mt] != mrow[mt]);
            mrow[mt]  = mnew[mt];
        }
        // Максимум вырос хотя бы у одной строки варпа: сбросить накопленное (в старых единицах) с множителем alpha.
        if (__any_sync(0xffffffffu, changed)) {
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    oacc[mt][j][0] = (oacc[mt][j][0] + (float)iacc[mt][j][0]) * alpha[mt]; iacc[mt][j][0] = 0;
                    oacc[mt][j][1] = (oacc[mt][j][1] + (float)iacc[mt][j][1]) * alpha[mt]; iacc[mt][j][1] = 0;
                }
                lrow_[mt] = (lrow_[mt] + (float)lint[mt]) * alpha[mt]; lint[mt] = 0;
            }
        }

        // P = round(255 * 2^(u*rmul - m)) -> u8 прямо в A-фрагмент. Turing не имеет ex2 для half2 (эмуляция = 2 MUFU + F2F),
        // поэтому ex2 во float (1 MUFU на элемент), округление до целого магией 12582912 + 255p (младший байт = round(255p), p <= 1),
        // упаковка четвёрки байтов тремя PRMT.
        uint32_t pw[2][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                uint32_t f[4];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float arg = fmaf(u[mt][2 * kc + (e >> 1)][e & 1], rmul[mt], -mnew[mt] - WIA_DELTA);
                    f[e] = __float_as_uint(fmaf(wenc_ex2(arg), 255.0f, 12582912.0f));
                }
                uint32_t w;
                asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(w) : "r"(f[0]), "r"(f[1]));      // [f0.b0, f1.b0, ., .]
                asm("prmt.b32 %0, %0, %1, 0x3410;" : "+r"(w) : "r"(f[2]));                  // byte2 = f2.b0 (селектор 4 = байт 0 второго)
                asm("prmt.b32 %0, %0, %1, 0x4210;" : "+r"(w) : "r"(f[3]));
                pw[mt][kc] = w;
                lint[mt] = (int)__dp4a((unsigned)w, 0x01010101u, (unsigned)lint[mt]);
            }
        }

        // ---- O += P V (INT32 копится между тайлами, пока максимум не менялся) ----
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            uint32_t bv[8];
            #pragma unroll
            for (int j = 0; j < 8; j += 4) {
                uint32_t r4[4];
                wenc_ldmatrix_x4(r4, wenc_sptr(&sm.v[buf][(j + lmat) * 8 + lrow][kc * 16]));
                bv[j] = r4[0]; bv[j + 1] = r4[1]; bv[j + 2] = r4[2]; bv[j + 3] = r4[3];
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    wenc_mma_u8s8(iacc[mt][j][0], iacc[mt][j][1], pw[mt][kc], bv[j], iacc[mt][j][0], iacc[mt][j][1]);
        }

        if (it + 1 < WIA_NTILE) { sstore(buf ^ 1); __syncthreads(); }
    }

    // ---- финальный сброс накопленного и нормировка ----
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) { oacc[mt][j][0] += (float)iacc[mt][j][0]; oacc[mt][j][1] += (float)iacc[mt][j][1]; }
        lrow_[mt] += (float)lint[mt];
    }
    const float * svp = stat + (size_t)(b * WENC_NH + h) * 128 + 64;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        float l = lrow_[mt];
        l += __shfl_xor_sync(0xffffffffu, l, 1);
        l += __shfl_xor_sync(0xffffffffu, l, 2);
        const float inv = 1.0f / l;
        const int row = rbase + mt * 8 + l8;
        if (row < WIA_TOK) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = j * 8 + q4 * 2;
                const float2 sv = *reinterpret_cast<const float2 *>(svp + d);
                *reinterpret_cast<half2 *>(out + (size_t)(cbase + row) * ldo + h * 64 + d)
                    = __floats2half2_rn(oacc[mt][j][0] * inv * sv.x, oacc[mt][j][1] * inv * sv.y);
            }
        }
    }
}

// Рабочая память: scratch_a >= M*NH*64*2 + M*NH*8 байт (Q8, K8, sq, sk); scratch_b >= B*NH*64*1536 + B*NH*512 байт (Vt, stat).
static inline cudaError_t wenc_attn_int8_launch(
        const half * qkv, int ldq, half * out, int ldo, int B_chunk, float scale,
        void * scratch_a, void * scratch_b, cudaStream_t stream)
{
    const size_t M = (size_t)B_chunk * WIA_TOK;
    int8_t  * q8 = (int8_t *)scratch_a;
    int8_t  * k8 = q8 + M * WENC_NH * 64;
    float   * sq = (float *)(k8 + M * WENC_NH * 64);
    float   * sk = sq + M * WENC_NH;
    uint8_t * vt = (uint8_t *)scratch_b;
    float   * st = (float *)(vt + (size_t)B_chunk * WENC_NH * 64 * WIA_KPAD);

    wenc_ia_stats_kernel<<<dim3(WENC_NH, B_chunk), 256, 0, stream>>>(qkv, ldq, st);
    wenc_ia_quant_kernel<<<dim3(WIA_NTILE, WENC_NH, B_chunk), 256, 0, stream>>>(qkv, ldq, st, q8, k8, vt, sq, sk);
    wenc_ia_flash_kernel<<<dim3((WIA_TOK + WIA_BQ - 1) / WIA_BQ, WENC_NH, B_chunk), WIA_NTHREADS, 0, stream>>>(
        q8, k8, vt, sq, sk, st, out, ldo, scale);
    return cudaGetLastError();
}
