#pragma once
// [Wispher-Custom] whisper/encoder/enc_attn_int4.cuh — Flash Attention энкодера с QKᵀ в INT4 (Turing, mma m8n8k32.s4).
// Включается ТОЛЬКО из whisper-encoder.cu, после enc_attn_int8.cuh (общие: статистика, раскладка Vt, константы WIA_*).
//
// Отличия от INT8-версии:
//   - Q и K поворачиваются H64 по голове (в ядре квантования; либо поворот зашит в веса блоба, флаг бит 0) — q·k не меняется,
//     а выбросы каналов размазаны -> s4 с одним масштабом на токен-голову (max/7) держит качество (33.9% против 35.8% у INT8).
//   - K сглаживается средним по чанку (как в INT8), затем s4. Q4/K4: [токен][голова][32 Б], младший полубайт — чётный канал.
//   - S = Q·Kᵀ: 2 mma m8n8k32 на блок 8x8 вместо 4 mma k16; тайл K в SMEM — 32 Б на ключ (шаг 48 Б: ldmatrix без конфликтов),
//     ldmatrix.x4 по 16 Б строки даёт ровно фрагмент k32 (ключ = lane/4, k = (lane%4)*8..+7).
//   - V, онлайн-softmax и P·V (u8·s8) — без изменений.
// 2 CTA на SM (128 регистров). Проверено: 3 CTA (лимит 80 регистров) -> спилл 272 Б, flash 11.8 мс против 3.6 — не годится.

#define WIA4_PITCH 48   // шаг строки K4 в SMEM (байт)

struct alignas(16) wenc_ia4_smem {
    uint8_t k [2][WIA_BK][WIA4_PITCH];     // [буфер][ключ][32 Б s4 + запас]
    uint8_t v [2][64][WIA_PITCH];          // [буфер][d][позиция ключа] (u8 x s8 как в INT8)
    float   sk[2][WIA_BK];
};

__device__ __forceinline__ void wia4_mma_s4(int & d0, int & d1, uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n" : "+r"(d0), "+r"(d1) : "r"(a), "r"(b));
}
__device__ __forceinline__ uint8_t wia4_pack2(float a, float b, float inv) {
    const int x = max(-8, min(7, __float2int_rn(a * inv))), y = max(-8, min(7, __float2int_rn(b * inv)));
    return (uint8_t)((x & 0xF) | ((y & 0xF) << 4));
}

// Поворот H64 (Сильвестр, 1/8) вектора головы: нить держит каналы 2*lane, 2*lane+1 (бит 0 — в регистрах, биты 1..5 — shfl)
__device__ __forceinline__ float2 wia4_fwht64(float2 v, int lane) {
    float a = v.x + v.y, b = v.x - v.y;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float pa = __shfl_xor_sync(0xffffffffu, a, o), pb = __shfl_xor_sync(0xffffffffu, b, o);
        const bool hi = (lane & o) != 0;
        a = hi ? pa - a : a + pa;
        b = hi ? pb - b : b + pb;
    }
    return make_float2(a * 0.125f, b * 0.125f);
}

// Квантование: Q -> s4, K-μ -> s4 (масштаб max/7 на токен-голову), V -> INT8 по каналам + транспонирование (как INT8-версия).
// rot = 1: Q и K поворачиваются H64 здесь (блоб без поворота в весах). Раздельный путь (WENC_ATTN_FUSE=0); основной — слитый, ниже.
__global__ __launch_bounds__(256)
void wenc_ia4_quant_kernel(const half * __restrict__ qkv, int ldq, const float * __restrict__ stat,
                           uint8_t * __restrict__ q4, uint8_t * __restrict__ k4, uint8_t * __restrict__ vt,
                           float * __restrict__ sq, float * __restrict__ sk, int rot, const float * __restrict__ kmu)
{
    __shared__ uint8_t vtile[64][65];
    const int tb = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float * st = stat + (size_t)(b * WENC_NH + h) * 128;
    const float2 km  = kmu ? reinterpret_cast<const float2 *>(kmu + h * 64)[lane] : reinterpret_cast<const float2 *>(st)[lane];
    const float2 svv = reinterpret_cast<const float2 *>(st + 64)[lane];
    const float isv0 = 1.0f / svv.x, isv1 = 1.0f / svv.y;

    #pragma unroll 2
    for (int i = 0; i < 8; ++i) {
        const int tl = warp * 8 + i, t = tb * 64 + tl;
        uint16_t pv = 0;
        if (t < WIA_TOK) {
            const size_t gtok = (size_t)b * WIA_TOK + t;
            const half * row = qkv + gtok * ldq + h * 64 + lane * 2;
            float2 qf = __half22float2(*reinterpret_cast<const half2 *>(row));
            float2 kf = __half22float2(*reinterpret_cast<const half2 *>(row + WENC_K));
            const float2 vf = __half22float2(*reinterpret_cast<const half2 *>(row + 2 * WENC_K));
            kf.x -= km.x; kf.y -= km.y;
            if (rot) { qf = wia4_fwht64(qf, lane); kf = wia4_fwht64(kf, lane); }
            const float mq = wenc_ia_warp_max(fmaxf(fabsf(qf.x), fabsf(qf.y)));
            const float mk = wenc_ia_warp_max(fmaxf(fabsf(kf.x), fabsf(kf.y)));
            const float sqv = fmaxf(mq, 1e-8f) * (1.0f / 7.0f);
            const float skv = fmaxf(mk, 1e-8f) * (1.0f / 7.0f);
            const size_t o = gtok * WENC_NH + h;
            q4[o * 32 + lane] = wia4_pack2(qf.x, qf.y, 1.0f / sqv);
            k4[o * 32 + lane] = wia4_pack2(kf.x, kf.y, 1.0f / skv);
            if (lane == 0) { sq[o] = sqv; sk[o] = skv; }
            pv = wenc_ia_pack2(vf.x * isv0, vf.y * isv1, 1.0f);
        }
        vtile[tl][lane * 2]     = (uint8_t)(pv & 0xFF);
        vtile[tl][lane * 2 + 1] = (uint8_t)(pv >> 8);
    }
    __syncthreads();

    const int d = tid >> 2, part = tid & 3;
    uint8_t outb[16];
    #pragma unroll
    for (int w = 0; w < 16; ++w) {
        const int key = 16 * part + 8 * ((w >> 1) & 1) + 2 * (w >> 2) + (w & 1);
        outb[w] = vtile[key][d];
    }
    *reinterpret_cast<uint4 *>(vt + ((size_t)(b * WENC_NH + h) * 64 + d) * WIA_KPAD + tb * 64 + part * 16)
        = *reinterpret_cast<const uint4 *>(outb);
}

__global__ __launch_bounds__(WIA_NTHREADS, 2)
void wenc_ia4_flash_kernel(const uint8_t * __restrict__ q4, const uint8_t * __restrict__ k4,
                           const uint8_t * __restrict__ vt,
                           const float * __restrict__ sqa, const float * __restrict__ ska,
                           const float * __restrict__ stat,
                           half * __restrict__ out, int ldo, float scale)
{
    __shared__ wenc_ia4_smem sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int l8 = lane >> 2, q4i = lane & 3, lrow = lane & 7, lmat = lane >> 3;
    const int h = blockIdx.y, b = blockIdx.z;
    const int cbase = b * WIA_TOK;
    const int rbase = blockIdx.x * WIA_BQ + warp * 16;
    const float LOG2E = 1.4426950408889634f;

    uint32_t qf[2][2];
    float    rmul[2], mrow[2], lrow_[2];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int row = min(rbase + mt * 8 + l8, WIA_TOK - 1);
        const size_t g = (size_t)(cbase + row) * WENC_NH + h;
        #pragma unroll
        for (int kc = 0; kc < 2; ++kc)
            qf[mt][kc] = *reinterpret_cast<const uint32_t *>(q4 + g * 32 + kc * 16 + q4i * 4);
        rmul[mt] = sqa[g] * scale * LOG2E;
        mrow[mt] = -1e30f; lrow_[mt] = 0.f;
    }
    float oacc[2][8][2];
    int iacc[2][8][2], lint[2] = {0, 0};
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int j = 0; j < 8; ++j) { oacc[mt][j][0] = 0.f; oacc[mt][j][1] = 0.f; iacc[mt][j][0] = 0; iacc[mt][j][1] = 0; }

    // загрузка тайла: K4 — 64 ключа x 32 Б (нити 0..127 по 16 Б), V — 64 строки d x 64 Б (все 256 нитей по 16 Б)
    const int ld_key = tid >> 2, ld_part = tid & 3, kk_key = (tid >> 1) & 63, kk_part = tid & 1;
    uint4 kr, vr; float skr;
    auto gload = [&](int it) {
        const int kt = it * WIA_BK + kk_key;
        kr = (tid < 128 && kt < WIA_TOK)
           ? *reinterpret_cast<const uint4 *>(k4 + ((size_t)(cbase + kt) * WENC_NH + h) * 32 + kk_part * 16)
           : make_uint4(0, 0, 0, 0);
        vr = *reinterpret_cast<const uint4 *>(vt + ((size_t)(b * WENC_NH + h) * 64 + ld_key) * WIA_KPAD + it * WIA_BK + ld_part * 16);
        const int kk = it * WIA_BK + tid;
        skr = (tid < WIA_BK && kk < WIA_TOK) ? ska[(size_t)(cbase + kk) * WENC_NH + h] : 0.f;
    };
    auto sstore = [&](int buf) {
        if (tid < 128) *reinterpret_cast<uint4 *>(&sm.k[buf][kk_key][kk_part * 16]) = kr;
        *reinterpret_cast<uint4 *>(&sm.v[buf][ld_key][ld_part * 16]) = vr;
        if (tid < WIA_BK) sm.sk[buf][tid] = skr;
    };

    gload(0); sstore(0);
    __syncthreads();

    for (int it = 0; it < WIA_NTILE; ++it) {
        const int buf = it & 1;
        if (it + 1 < WIA_NTILE) gload(it + 1);

        // ---- S = Q Kᵀ (INT4 -> INT32): 2 mma k32 на блок 8x8 ----
        int sacc[2][8][2];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int j = 0; j < 8; ++j) { sacc[mt][j][0] = 0; sacc[mt][j][1] = 0; }
        #pragma unroll
        for (int kc = 0; kc < 2; ++kc) {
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
                for (int j = 0; j < 8; ++j) wia4_mma_s4(sacc[mt][j][0], sacc[mt][j][1], qf[mt][kc], bf[j]);
        }

        // ---- онлайн-softmax и P (u8) — как в INT8-версии ----
        float u[2][8][2];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 sc = *reinterpret_cast<const float2 *>(&sm.sk[buf][j * 8 + q4i * 2]);
            const float n0 = -12582912.0f * sc.x, n1 = -12582912.0f * sc.y;
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                u[mt][j][0] = fmaf(__int_as_float(sacc[mt][j][0] + 0x4B400000), sc.x, n0);
                u[mt][j][1] = fmaf(__int_as_float(sacc[mt][j][1] + 0x4B400000), sc.y, n1);
            }
        }
        if (it == WIA_NTILE - 1) {
            const int kb = it * WIA_BK + q4i * 2;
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
            mnew[mt]  = (tmax * rmul[mt] > mrow[mt] + WIA_DELTA) ? tmax * rmul[mt] : mrow[mt];
            alpha[mt] = wenc_ex2(mrow[mt] - mnew[mt]);
            changed  |= (mnew[mt] != mrow[mt]);
            mrow[mt]  = mnew[mt];
        }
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
                asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(w) : "r"(f[0]), "r"(f[1]));
                asm("prmt.b32 %0, %0, %1, 0x3410;" : "+r"(w) : "r"(f[2]));
                asm("prmt.b32 %0, %0, %1, 0x4210;" : "+r"(w) : "r"(f[3]));
                pw[mt][kc] = w;
                lint[mt] = (int)__dp4a((unsigned)w, 0x01010101u, (unsigned)lint[mt]);
            }
        }

        // ---- O += P V ----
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
                const int d = j * 8 + q4i * 2;
                const float2 sv = *reinterpret_cast<const float2 *>(svp + d);
                *reinterpret_cast<half2 *>(out + (size_t)(cbase + row) * ldo + h * 64 + d)
                    = __floats2half2_rn(oacc[mt][j][0] * inv * sv.x, oacc[mt][j][1] * inv * sv.y);
            }
        }
    }
}

// Рабочая память: scratch_a >= M*NH*(32+32) + M*NH*8 байт (Q4, K4, sq, sk); scratch_b — как у INT8 (Vt, stat).
static inline cudaError_t wenc_attn_int4_launch(
        const half * qkv, int ldq, half * out, int ldo, int B_chunk, float scale,
        void * scratch_a, void * scratch_b, cudaStream_t stream, int rot, int il = 0)
{
    const size_t M = (size_t)B_chunk * WIA_TOK;
    uint8_t * q4 = (uint8_t *)scratch_a;
    uint8_t * k4 = q4 + M * WENC_NH * 32;
    float   * sq = (float *)(k4 + M * WENC_NH * 32);
    float   * sk = sq + M * WENC_NH;
    uint8_t * vt = (uint8_t *)scratch_b;
    float   * st = (float *)(vt + (size_t)B_chunk * WENC_NH * 64 * WIA_KPAD);

    wenc_ia_stats_kernel<<<dim3(WENC_NH, B_chunk), 256, 0, stream>>>(qkv, ldq, st);
    // опыт сглаживания K: WIA4_MU=0 — среднее чанка (точно), 1 — статическое (первый чанк первого вызова слоя), 2 — без сглаживания
    static const int mu_mode = getenv("WIA4_MU") ? atoi(getenv("WIA4_MU")) : 0;
    static float * s_mu[33] = {};
    const float * kmu = nullptr;
    if (mu_mode && il >= 0 && il < 32) {
        if (!s_mu[il]) {
            cudaMalloc(&s_mu[il], WENC_NH * 64 * sizeof(float));
            if (mu_mode == 1) cudaMemcpy2DAsync(s_mu[il], 64 * sizeof(float), st, 128 * sizeof(float), 64 * sizeof(float), WENC_NH, cudaMemcpyDeviceToDevice, stream);
            else cudaMemsetAsync(s_mu[il], 0, WENC_NH * 64 * sizeof(float), stream);
        }
        kmu = s_mu[il];
    }
    wenc_ia4_quant_kernel<<<dim3(WIA_NTILE, WENC_NH, B_chunk), 256, 0, stream>>>(qkv, ldq, st, q4, k4, vt, sq, sk, rot, kmu);
    const dim3 grid((WIA_TOK + WIA_BQ - 1) / WIA_BQ, WENC_NH, B_chunk);
    wenc_ia4_flash_kernel<<<grid, WIA_NTHREADS, 0, stream>>>(q4, k4, vt, sq, sk, st, out, ldo, scale);
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
//  Слитый вариант: Q4/K4 и максимумы V пишет эпилог QKV-GEMM (enc_w4a4_gemm.cuh, W4A_QKV4) — без статистики и
//  без чтения Q/K из fp16; здесь остаются квантование V (масштаб на канал по чанку) с транспонированием и flash.
//  Вся рабочая память — в scratch_b (d_enc_buf): scratch_a (d_conv_buf) во время QKV-GEMM занят его входом.
// ---------------------------------------------------------------------------
struct wenc_ia4_bufs {
    uint8_t * vt; float * st; float * vmax;   // Vt [B][NH][64][1536], stat [B][NH][128] (sv в [64..127]), max|V| [B][NH][64]
    uint8_t * q4; uint8_t * k4; float * sq; float * sk;
};
static inline wenc_ia4_bufs wenc_ia4_bufs_at(void * scratch_b, int B_chunk) {
    const size_t M = (size_t)B_chunk * WIA_TOK, BH = (size_t)B_chunk * WENC_NH;
    wenc_ia4_bufs b;
    b.vt   = (uint8_t *)scratch_b;
    b.st   = (float *)(b.vt + BH * 64 * WIA_KPAD);
    b.vmax = b.st + BH * 128;
    b.q4   = (uint8_t *)(b.vmax + BH * 64);
    b.k4   = b.q4 + M * WENC_NH * 32;
    b.sq   = (float *)(b.k4 + M * WENC_NH * 32);
    b.sk   = b.sq + M * WENC_NH;
    return b;
}

__global__ __launch_bounds__(256)
void wenc_ia4_vquant_kernel(const half * __restrict__ qkv, int ldq, const float * __restrict__ vmax,
                            float * __restrict__ stat, uint8_t * __restrict__ vt)
{
    __shared__ uint8_t vtile[64][65];
    const int tb = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float2 vx = reinterpret_cast<const float2 *>(vmax + (size_t)(b * WENC_NH + h) * 64)[lane];
    const float sv0 = fmaxf(vx.x, 1e-8f) * (1.0f / 127.0f), sv1 = fmaxf(vx.y, 1e-8f) * (1.0f / 127.0f);
    const float isv0 = 1.0f / sv0, isv1 = 1.0f / sv1;
    if (tb == 0 && warp == 0) reinterpret_cast<float2 *>(stat + (size_t)(b * WENC_NH + h) * 128 + 64)[lane] = make_float2(sv0, sv1);

    #pragma unroll 4
    for (int i = 0; i < 8; ++i) {
        const int tl = warp * 8 + i, t = tb * 64 + tl;
        uint16_t pv = 0;
        if (t < WIA_TOK) {
            const half * row = qkv + ((size_t)b * WIA_TOK + t) * ldq + 2 * WENC_K + h * 64 + lane * 2;
            const float2 vf = __half22float2(*reinterpret_cast<const half2 *>(row));
            pv = wenc_ia_pack2(vf.x * isv0, vf.y * isv1, 1.0f);
        }
        vtile[tl][lane * 2]     = (uint8_t)(pv & 0xFF);
        vtile[tl][lane * 2 + 1] = (uint8_t)(pv >> 8);
    }
    __syncthreads();

    const int d = tid >> 2, part = tid & 3;
    uint8_t outb[16];
    #pragma unroll
    for (int w = 0; w < 16; ++w) {
        const int key = 16 * part + 8 * ((w >> 1) & 1) + 2 * (w >> 2) + (w & 1);
        outb[w] = vtile[key][d];
    }
    *reinterpret_cast<uint4 *>(vt + ((size_t)(b * WENC_NH + h) * 64 + d) * WIA_KPAD + tb * 64 + part * 16)
        = *reinterpret_cast<const uint4 *>(outb);
}

static inline cudaError_t wenc_attn_int4_fused_launch(const half * qkv, int ldq, half * out, int ldo, int B_chunk, float scale,
                                                      const wenc_ia4_bufs & bf, cudaStream_t stream)
{
    wenc_ia4_vquant_kernel<<<dim3(WIA_NTILE, WENC_NH, B_chunk), 256, 0, stream>>>(qkv, ldq, bf.vmax, bf.st, bf.vt);
    const dim3 grid((WIA_TOK + WIA_BQ - 1) / WIA_BQ, WENC_NH, B_chunk);
    wenc_ia4_flash_kernel<<<grid, WIA_NTHREADS, 0, stream>>>(bf.q4, bf.k4, bf.vt, bf.sq, bf.sk, bf.st, out, ldo, scale);
    return cudaGetLastError();
}
