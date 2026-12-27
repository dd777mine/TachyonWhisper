#pragma once
// [Wispher-Custom] whisper/encoder/enc_gemm_row.cuh — INT8 GEMM (m8n8k16) по весам W4P с масштабом активаций НА СТРОКУ.
//
// Отличие от enc_gemm_w4p.cuh: активации квантованы одним масштабом на строку (arow[M], float), поэтому INT32 копится по
// всему K без промежуточной свёртки в float. Это освобождает 64 регистра (facc) -> тайл варпа 64x64 (128 регистров накопителя,
// повторное использование фрагментов вдвое выше), CTA 256x128x64, 2 ступени SMEM, один барьер на итерацию.
// Прототип (scripts/polygon/gemm_row_test.cu): 1.30–1.41x быстрее группового ядра на формах энкодера.
// Переполнение: |acc| <= 127*127*K = 82.6M при K = 5120 < 2^31.
// Веса: INT8-scratch в тайловой раскладке wenc_w4p_dequant_kernel ([n/128][k/64][128][64]) + масштабы строк весов snb[N].
// Режимы: ACT (C = v), RESID (C = v + R), GELU_QUANT_INT8 (GELU + INT8-квантование группами 128 для следующего GEMM).
// Требует: enc_gemm_w4p.cuh (формат W4P, деквантизация), enum WENC_MODE_*.

#define WGR_BM 256
#define WGR_BN 128
#define WGR_BK 64
#define WGR_SK 80                // шаг строки B в SMEM (байт): ldmatrix без конфликтов
#define WGR_MT 8                 // тайл варпа: 64 строки
#define WGR_NT 8                 //              64 столбца

union wenc_gr_smem {
    struct {
        uint32_t As[2][WGR_BK / 16][WGR_BM / 8][32];   // 2 x 16 КиБ, фрагменты A
        uint8_t  Bs[2][WGR_BN][WGR_SK];                // 2 x 10 КиБ, INT8 веса [n][k]
    } k;
    half s_gelu[WGR_BM][WGR_BN];                       // 64 КиБ — эпилог GELU_QUANT (алиас)
};

template<int MODE>
__global__ __launch_bounds__(256, 1)
static void wenc_gemm_row_kernel(
        const uint32_t * __restrict__ Af, const float * __restrict__ arow, const uint8_t * __restrict__ B8,
        const float * __restrict__ snb, const float * __restrict__ bias, __half * __restrict__ C, const __half * __restrict__ R,
        int M, int N, int K, int ldC,
        uint32_t * __restrict__ Af_out, int16_t * __restrict__ Asum_out, __half * __restrict__ Ascale_out)
{
    extern __shared__ __align__(16) unsigned char wgr_raw[];
    wenc_gr_smem & sm = *reinterpret_cast<wenc_gr_smem *>(wgr_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp & 3, wn = warp >> 2;
    const int npm = (M + WGR_BM - 1) / WGR_BM, npn = N / WGR_BN;
    constexpr int SW = 8;
    const int gsz0 = SW * npn, fm = (blockIdx.x / gsz0) * SW, gsz = min(npm - fm, SW);
    const int rem = blockIdx.x % gsz0, pid_m = fm + rem % gsz, pid_n = rem / gsz;
    if (pid_m >= npm) return;
    const int m0 = pid_m * WGR_BM, n0 = pid_n * WGR_BN;
    const int n_mt = (M + 7) >> 3, nit = K / WGR_BK;

    uint4 ra[4], rb[2];
    const uint8_t * Btile = B8 + (size_t)pid_n * (K / WGR_BK) * (WGR_BN * WGR_BK);
    auto load = [&](int it) {
        const int k16 = it * (WGR_BK / 16);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = tid + i * 256, blk = c >> 3, part = c & 7, mt = blk >> 2, kc = blk & 3;
            const int g = (m0 >> 3) + mt;
            ra[i] = g < n_mt ? __ldg(reinterpret_cast<const uint4 *>(Af + ((size_t)g * (K / 16) + k16 + kc) * 32 + part * 4))
                             : make_uint4(0, 0, 0, 0);
        }
        const uint4 * bt = reinterpret_cast<const uint4 *>(Btile + (size_t)it * (WGR_BN * WGR_BK));
        #pragma unroll
        for (int i = 0; i < 2; ++i) rb[i] = __ldg(bt + tid + i * 256);
    };
    auto store = [&](int b) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = tid + i * 256, blk = c >> 3, part = c & 7;
            *reinterpret_cast<uint4 *>(&sm.k.As[b][blk & 3][blk >> 2][part * 4]) = ra[i];
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + i * 256;
            *reinterpret_cast<uint4 *>(&sm.k.Bs[b][c >> 2][(c & 3) * 16]) = rb[i];
        }
    };

    int acc[WGR_MT][WGR_NT][2];
    #pragma unroll
    for (int i = 0; i < WGR_MT; ++i)
        #pragma unroll
        for (int j = 0; j < WGR_NT; ++j) acc[i][j][0] = acc[i][j][1] = 0;

    const int lrow = lane & 7, lmat = lane >> 3;
    load(0); store(0); __syncthreads();
    if (nit > 1) load(1);
    for (int it = 0; it < nit; ++it) {
        const int b = it & 1;
        #pragma unroll
        for (int kk = 0; kk < WGR_BK / 16; ++kk) {
            uint32_t af[WGR_MT], bf[WGR_NT];
            #pragma unroll
            for (int i = 0; i < WGR_MT; ++i) af[i] = sm.k.As[b][kk][wm * WGR_MT + i][lane];
            #pragma unroll
            for (int j = 0; j < WGR_NT; j += 4) {
                uint32_t r4[4];
                wenc_ldmatrix_x4(r4, wenc_sptr(&sm.k.Bs[b][wn * 64 + (j + lmat) * 8 + lrow][kk * 16]));
                bf[j] = r4[0]; bf[j + 1] = r4[1]; bf[j + 2] = r4[2]; bf[j + 3] = r4[3];
            }
            #pragma unroll
            for (int i = 0; i < WGR_MT; ++i)
                #pragma unroll
                for (int j = 0; j < WGR_NT; ++j) wenc_mma_s8(acc[i][j][0], acc[i][j][1], af[i], bf[j], acc[i][j][0], acc[i][j][1]);
        }
        if (it + 1 < nit) store(b ^ 1);
        __syncthreads();                       // буфер b^1 записан; буфер b все прочитали (его перепишет итерация it+1)
        if (it + 2 < nit) load(it + 2);
    }

    const int l4 = lane & 3, l8 = lane >> 2;
    if constexpr (MODE == WENC_MODE_GELU_QUANT_INT8) {
        // Шаг 1: v = GELU(acc * arow * sn + bias) -> s_gelu (half); SMEM цикла свободна (последний барьер цикла пройден)
        #pragma unroll
        for (int j = 0; j < WGR_NT; ++j) {
            const int c_in = wn * 64 + j * 8 + l4 * 2, col = n0 + c_in;
            const float2 sc = *reinterpret_cast<const float2 *>(&snb[col]);
            const float2 bv = bias ? *reinterpret_cast<const float2 *>(&bias[col]) : make_float2(0.f, 0.f);
            #pragma unroll
            for (int i = 0; i < WGR_MT; ++i) {
                const int r_in = wm * 64 + i * 8 + l8, row = m0 + r_in;
                const float ar = row < M ? arow[row] : 0.f;
                const float v0 = wenc_gelu(fmaf((float)acc[i][j][0] * ar, sc.x, bv.x));
                const float v1 = wenc_gelu(fmaf((float)acc[i][j][1] * ar, sc.y, bv.y));
                *reinterpret_cast<__half2 *>(&sm.s_gelu[r_in][c_in]) = __floats2half2_rn(v0, v1);
            }
        }
        __syncthreads();
        // Шаг 2: квантование группой 128 (весь тайл BN = одна группа) -> Af_out (фрагменты), Ascale_out, Asum_out
        const int grp = pid_n, sub = lane & 3;
        int8_t (*s_q)[WGR_BN * 2] = reinterpret_cast<int8_t (*)[WGR_BN * 2]>(&sm.s_gelu[0][0]);
        #pragma unroll 1
        for (int rp = 0; rp < WGR_BM / 64; ++rp) {
            const int r_in = rp * 64 + warp * 8 + (lane >> 2), row = m0 + r_in;
            float vals[32], mx = 0.f;
            #pragma unroll
            for (int e = 0; e < 32; e += 2) {
                const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&sm.s_gelu[r_in][sub * 32 + e]));
                vals[e] = f.x; vals[e + 1] = f.y; mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            const float inv_s = mx > 0.f ? 127.0f / mx : 0.f;
            __syncwarp();
            int s32 = 0;
            #pragma unroll
            for (int e = 0; e < 32; ++e) {
                const int q = max(-127, min(127, __float2int_rn(vals[e] * inv_s)));
                s_q[r_in][sub * 32 + e] = (int8_t)q;
                s32 += q;
            }
            if (row < M) {
                if (Asum_out) Asum_out[(size_t)row * (N / 32) + grp * 4 + sub] = (int16_t)s32;
                if (sub == 0) Ascale_out[(size_t)row * (N / 128) + grp] = __float2half(mx > 0.f ? mx / 127.0f : 1.0f);
            }
            __syncwarp();
            const int mt = (m0 >> 3) + rp * 8 + warp, rt = lane >> 2;
            if (m0 + (rp * 8 + warp) * 8 + rt < M) {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const uint32_t w = *reinterpret_cast<const uint32_t *>(&s_q[rp * 64 + warp * 8 + rt][u * 16 + l4 * 4]);
                    Af_out[((size_t)mt * (N / 16) + grp * 8 + u) * 32 + lane] = w;
                }
            }
            __syncwarp();
        }
    } else {
        // ACT / RESID: пары N-тайлов, обмен в квартете -> 32 Б подряд на строку (как в W4P-эпилоге)
        const bool odd = l4 & 1;
        #pragma unroll
        for (int j = 0; j < WGR_NT; j += 2) {
            const int c0 = n0 + wn * 64 + j * 8 + l4 * 2, c1 = c0 + 8;
            const float2 sa = *reinterpret_cast<const float2 *>(&snb[c0]), sb = *reinterpret_cast<const float2 *>(&snb[c1]);
            const float2 ba = bias ? *reinterpret_cast<const float2 *>(&bias[c0]) : make_float2(0.f, 0.f);
            const float2 bb = bias ? *reinterpret_cast<const float2 *>(&bias[c1]) : make_float2(0.f, 0.f);
            #pragma unroll
            for (int i = 0; i < WGR_MT; ++i) {
                const int row = m0 + wm * 64 + i * 8 + l8;
                const bool ok = row < M;
                const float ar = ok ? arow[row] : 0.f;
                float v0 = fmaf((float)acc[i][j][0] * ar, sa.x, ba.x),     v1 = fmaf((float)acc[i][j][1] * ar, sa.y, ba.y);
                float w0 = fmaf((float)acc[i][j + 1][0] * ar, sb.x, bb.x), w1 = fmaf((float)acc[i][j + 1][1] * ar, sb.y, bb.y);
                if (MODE == WENC_MODE_RESID && R && ok) {
                    const __half2 r0 = *reinterpret_cast<const __half2 *>(&R[(size_t)row * ldC + c0]);
                    const __half2 r1 = *reinterpret_cast<const __half2 *>(&R[(size_t)row * ldC + c1]);
                    v0 += __low2float(r0); v1 += __high2float(r0); w0 += __low2float(r1); w1 += __high2float(r1);
                }
                const __half2 hj = __floats2half2_rn(v0, v1), hj1 = __floats2half2_rn(w0, w1);
                const uint32_t uj = *reinterpret_cast<const uint32_t *>(&hj), uj1 = *reinterpret_cast<const uint32_t *>(&hj1);
                const uint32_t recv = __shfl_xor_sync(0xffffffffu, odd ? uj : uj1, 1);
                if (ok) {
                    if (!odd) *reinterpret_cast<uint2 *>(&C[(size_t)row * ldC + c0])     = make_uint2(uj, recv);
                    else      *reinterpret_cast<uint2 *>(&C[(size_t)row * ldC + c1 - 2]) = make_uint2(recv, uj1);
                }
            }
        }
    }
}

// Копия масштабов строк весов W4P (sn) в непрерывный массив snb[off .. off+N)
__global__ static void wenc_w4p_copy_sn_kernel(const uint8_t * __restrict__ W, float * __restrict__ snb, int N, int K) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    snb[n] = reinterpret_cast<const float *>(W + WENC_W4P_HDR + (size_t)N * K / 2 + (size_t)N * K / 32)[n];
}

// Подготовка весов: деквантизация W4P (np нагрузок по N_each строк, подряд по N) в B8 и масштабы в snb.
static inline void wenc_gemm_row_prep(const void * const * W4P, int np, int N_each, int K, uint8_t * B8, float * snb, cudaStream_t stream) {
    for (int p = 0; p < np; ++p) {
        wenc_w4p_dequant_kernel<<<(unsigned)(((size_t)N_each * (K / 32) + 255) / 256), 256, 0, stream>>>(
            (const uint8_t *)W4P[p], B8 + (size_t)p * N_each * K, N_each, K);
        wenc_w4p_copy_sn_kernel<<<(N_each + 255) / 256, 256, 0, stream>>>((const uint8_t *)W4P[p], snb + (size_t)p * N_each, N_each, K);
    }
}

// C[M,N] = epilogue(arow * (Af x B8) * snb + bias). N кратно 128, K кратно 64.
template<int MODE>
static inline cudaError_t wenc_gemm_row_launch(
    const uint32_t * Af, const float * arow, const uint8_t * B8, const float * snb, const float * bias,
    const half * residual, half * C, int M, int N, int K, int ldC, cudaStream_t stream,
    uint32_t * Af_out = nullptr, int16_t * Asum_out = nullptr, __half * Ascale_out = nullptr)
{
    if (M <= 0) return cudaSuccess;
    static bool s_attr = false;
    if (!s_attr) { cudaFuncSetAttribute(wenc_gemm_row_kernel<MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(wenc_gr_smem)); s_attr = true; }
    const int grid = ((M + WGR_BM - 1) / WGR_BM) * (N / WGR_BN);
    const size_t shm = (MODE == WENC_MODE_GELU_QUANT_INT8) ? sizeof(wenc_gr_smem) : sizeof(((wenc_gr_smem *)0)->k);
    wenc_gemm_row_kernel<MODE><<<grid, 256, shm, stream>>>(Af, arow, B8, snb, bias, C, residual, M, N, K, ldC, Af_out, Asum_out, Ascale_out);
    return cudaGetLastError();
}
