// [Wispher-Custom] architectures/vega/dec_kernels.cpp — ядра декодера Whisper large-v3-turbo на AMD Vega 8 (gfx90c):
// embed+LN+H256+pack, enc->H256+pack, cross-KV quant (int8+fp16), kv_self_store, self-attn (fp16), sparse cross-attn (int8, eps), greedy argmax.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstring>
#include <cmath>

#ifndef DEC_KD
#define DEC_KD 1280
#define DEC_H  20
#define DEC_DH 64
#define DEC_NB 5
#endif

__device__ __forceinline__ float dec_wsum(float v) {
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o);
    return v;
}
__device__ __forceinline__ float dec_wmax(float v) {
    for (int o = 32; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o));
    return v;
}

// 1. Токен + позиционный эмбеддинг -> X[M_pad][1280] fp16 + LN (без gamma/beta) + H256 + A[M_pad/8][640][8].
__global__ void __launch_bounds__(512) dec_embed_ln_fwht_pack(
    const __half* __restrict__ te, const float* __restrict__ pe,
    const int* __restrict__ tok, const int* __restrict__ pos,
    __half* __restrict__ X, uint32_t* __restrict__ A,
    int B, int M_pad, int nctx, float eps)
{
    const int wid = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int m = blockIdx.x * 8 + wid;
    if (m >= M_pad) return;
    __half* xr = X + (size_t)m * DEC_KD;
    if (m >= B) {
#pragma unroll
        for (int b = 0; b < DEC_NB; b++) {
#pragma unroll
            for (int j = 0; j < 4; j++) xr[b * 256 + lane + 64 * j] = __float2half(0.0f);
            if ((lane & 1) == 0) {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int k = b * 256 + lane + 64 * j;
                    A[((size_t)(m >> 3) * (DEC_KD / 2) + (k >> 1)) * 8 + (m & 7)] = 0u;
                }
            }
        }
        return;
    }
    const int tk = tok[m];
    const int ps = pos[m] < 0 ? 0 : (pos[m] >= nctx ? nctx - 1 : pos[m]);
    const __half* tr = te + (size_t)tk * DEC_KD;
    const float*  pr = pe + (size_t)ps * DEC_KD;

    float x[DEC_NB][4];
    float s = 0.f;
#pragma unroll
    for (int b = 0; b < DEC_NB; b++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int col = b * 256 + lane + 64 * j;
            const float v = __half2float(tr[col]) + pr[col];
            x[b][j] = v;
            xr[col] = __float2half(v);
            s += v;
        }
    }
    const float mean = dec_wsum(s) * (1.0f / DEC_KD);
    float ss = 0.f;
#pragma unroll
    for (int b = 0; b < DEC_NB; b++) {
#pragma unroll
        for (int j = 0; j < 4; j++) { x[b][j] -= mean; ss += x[b][j] * x[b][j]; }
    }
    const float inv = 0.0625f * rsqrtf(dec_wsum(ss) * (1.0f / DEC_KD) + eps);
#pragma unroll
    for (int b = 0; b < DEC_NB; b++) {
        float* r = x[b];
#pragma unroll
        for (int j = 0; j < 4; j++) r[j] *= inv;
        { float a = r[0], c = r[1], d = r[2], e = r[3]; r[0] = a + c; r[1] = a - c; r[2] = d + e; r[3] = d - e; }
        { float a = r[0], c = r[2], d = r[1], e = r[3]; r[0] = a + c; r[2] = a - c; r[1] = d + e; r[3] = d - e; }
#pragma unroll
        for (int o = 1; o < 64; o <<= 1) {
            const bool up = (lane & o) != 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float p = __shfl_xor(r[j], o);
                r[j] = up ? (p - r[j]) : (r[j] + p);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float partner = __shfl_xor(r[j], 1);
            if ((lane & 1) == 0) {
                const int k = b * 256 + lane + 64 * j;
                __half2 h = __floats2half2_rn(r[j], partner);
                uint32_t u; memcpy(&u, &h, 4);
                A[((size_t)(m >> 3) * (DEC_KD / 2) + (k >> 1)) * 8 + (m & 7)] = u;
            }
        }
    }
}

// 2. Поворот H256 + упаковка fp32 выхода энкодера [L, 1280] -> A [M_pad/8][640][8] для GEMM W4X1 (cross-KV).
__global__ void __launch_bounds__(512) dec_enc_h256_pack(
    const float* __restrict__ enc_out, uint32_t* __restrict__ A, int L, int M_pad)
{
    const int wid = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int m = blockIdx.x * 8 + wid;
    if (m >= M_pad) return;
    if (m >= L) {
        if ((lane & 1) == 0) {
            for (int b = 0; b < DEC_NB; b++)
                for (int j = 0; j < 4; j++) {
                    const int k = b * 256 + lane + 64 * j;
                    A[((size_t)(m >> 3) * (DEC_KD / 2) + (k >> 1)) * 8 + (m & 7)] = 0u;
                }
        }
        return;
    }
    const float* xr = enc_out + (size_t)m * DEC_KD;
#pragma unroll
    for (int b = 0; b < DEC_NB; b++) {
        float r[4];
#pragma unroll
        for (int j = 0; j < 4; j++) r[j] = xr[b * 256 + lane + 64 * j] * 0.0625f;
        { float a = r[0], c = r[1], d = r[2], e = r[3]; r[0] = a + c; r[1] = a - c; r[2] = d + e; r[3] = d - e; }
        { float a = r[0], c = r[2], d = r[1], e = r[3]; r[0] = a + c; r[2] = a - c; r[1] = d + e; r[3] = d - e; }
#pragma unroll
        for (int o = 1; o < 64; o <<= 1) {
            const bool up = (lane & o) != 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float p = __shfl_xor(r[j], o);
                r[j] = up ? (p - r[j]) : (r[j] + p);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float partner = __shfl_xor(r[j], 1);
            if ((lane & 1) == 0) {
                const int k = b * 256 + lane + 64 * j;
                __half2 h = __floats2half2_rn(r[j], partner);
                uint32_t u; memcpy(&u, &h, 4);
                A[((size_t)(m >> 3) * (DEC_KD / 2) + (k >> 1)) * 8 + (m & 7)] = u;
            }
        }
    }
}

__device__ __forceinline__ float dec_gelu_t(float x) {
    const float c = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
}

// 2b. tanh-GELU + H256 + упаковка Y[M][5120] fp16 -> A[M/8][2560][8] для F2 в декодере (WD41 повернул f2 по H256).
// grid: (M/8, 4), block: 512 (по blk4 = 0..3 на 1280 столбцов).
__global__ void __launch_bounds__(512) dec_gelu_h256_pack(
    const __half* __restrict__ Y, uint32_t* __restrict__ A, int M)
{
    const int wid = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int m = blockIdx.x * 8 + wid, blk4 = blockIdx.y;
    if (m >= M) return;
    const int col_base = blk4 * DEC_KD;
    const __half* yr = Y + (size_t)m * 5120 + col_base;
#pragma unroll
    for (int b = 0; b < DEC_NB; b++) {
        float r[4];
#pragma unroll
        for (int j = 0; j < 4; j++) r[j] = dec_gelu_t(__half2float(yr[b * 256 + lane + 64 * j])) * 0.0625f;
        { float a = r[0], c = r[1], d = r[2], e = r[3]; r[0] = a + c; r[1] = a - c; r[2] = d + e; r[3] = d - e; }
        { float a = r[0], c = r[2], d = r[1], e = r[3]; r[0] = a + c; r[2] = a - c; r[1] = d + e; r[3] = d - e; }
#pragma unroll
        for (int o = 1; o < 64; o <<= 1) {
            const bool up = (lane & o) != 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float p = __shfl_xor(r[j], o);
                r[j] = up ? (p - r[j]) : (r[j] + p);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float partner = __shfl_xor(r[j], 1);
            if ((lane & 1) == 0) {
                const int k = col_base + b * 256 + lane + 64 * j;
                __half2 h = __floats2half2_rn(r[j], partner);
                uint32_t u; memcpy(&u, &h, 4);
                A[((size_t)(m >> 3) * 2560 + (k >> 1)) * 8 + (m & 7)] = u;
            }
        }
    }
}

// 3. Квантование cross-KV одного слоя: kv [S, 2560] fp16 -> kc_q/vc_q [H][S_pad][64] int8, kc_s/vc_s [H][S_pad] fp16.
// grid: (S, H), block: 64 (1 волна на вектор d=0..63; 20*1500 = 30000 волн, мгновенно).
__global__ void __launch_bounds__(64) dec_cross_kv_quant(
    const __half* __restrict__ kv,
    int8_t* __restrict__ kc_q, __half* __restrict__ kc_s,
    int8_t* __restrict__ vc_q, __half* __restrict__ vc_s,
    int S, int S_pad)
{
    const int s = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (s >= S) return;
    const __half* row = kv + (size_t)s * (2 * DEC_KD) + h * DEC_DH;
    const float fk = __half2float(row[d]);
    const float fv = __half2float(row[DEC_KD + d]);
    const float ak = dec_wmax(fabsf(fk)), av = dec_wmax(fabsf(fv));
    const float sk = ak > 1e-8f ? ak / 127.0f : 1.0f;
    const float sv = av > 1e-8f ? av / 127.0f : 1.0f;
    int qk = __float2int_rn(fk / sk); if (qk > 127) qk = 127; if (qk < -127) qk = -127;
    int qv = __float2int_rn(fv / sv); if (qv > 127) qv = 127; if (qv < -127) qv = -127;
    const size_t off = ((size_t)h * S_pad + s) * DEC_DH + d;
#ifdef CROSS_F16_DOT
    kc_q[off] = (int8_t)((uint8_t)(qk + 128));
#else
    kc_q[off] = (int8_t)qk;
#endif
    vc_q[off] = (int8_t)qv;
    if (d == 0) {
        const size_t soff = (size_t)h * S_pad + s;
        kc_s[soff] = __float2half(sk);
        vc_s[soff] = __float2half(sv);
    }
}

// 4. Запись K/V текущего шага в кэш self-attention fp16: [B_cache][H][S_slot][64].
// grid: (H, B), block: 64.
__global__ void __launch_bounds__(64) dec_kv_self_store(
    const __half* __restrict__ qkv, const int* __restrict__ pos, const int* __restrict__ cslot,
    __half* __restrict__ k_self, __half* __restrict__ v_self, int S_slot, int ld_qkv)
{
    const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    const int cs = cslot ? cslot[b] : b;
    const int p = pos[b];
    if (p < 0 || p >= S_slot) return;
    const __half* src = qkv + (size_t)b * ld_qkv + h * DEC_DH + d;
    const size_t dst = (((size_t)cs * DEC_H + h) * S_slot + p) * DEC_DH + d;
    k_self[dst] = src[DEC_KD];
    v_self[dst] = src[2 * DEC_KD];
}

// 5. Self-attention декодера на Vega 8 (fp16 KV, scale=1.0 т.к. 64^-0.25 вшито в WD41).
// grid: (H, B), block: 256 (4 волны по 64 нити = 32 группы по 8 нитей; каждая нить держит 8 компонент d).
__global__ void __launch_bounds__(256) dec_attn_self(
    const __half* __restrict__ qkv,
    const __half* __restrict__ k_self, const __half* __restrict__ v_self,
    const int* __restrict__ pos, const int* __restrict__ cslot,
    __half* __restrict__ out, int S_slot, float scale, int ld_qkv)
{
    const int h = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const int kg = tid >> 3, sub = tid & 7;   // 32 группы (0..31), 8 компонент d на нить
    const int cs = cslot ? cslot[b] : b;
    const int S_cur = pos[b] + 1;
    const __half* qp = qkv + (size_t)b * ld_qkv + h * DEC_DH + sub * 8;
    float qv[8];
#pragma unroll
    for (int e = 0; e < 8; e++) qv[e] = __half2float(qp[e]) * scale;

    const __half* kb = k_self + ((size_t)cs * DEC_H + h) * S_slot * DEC_DH;
    const __half* vb = v_self + ((size_t)cs * DEC_H + h) * S_slot * DEC_DH;

    __shared__ float s_sc[512];   // n_text_ctx <= 448 <= 512
    __shared__ float s_rmax[4], s_rsum[4];
    __shared__ float s_out[4][64];

    float tmax = -1e30f;
    for (int s = kg; s < S_cur; s += 32) {
        const uint4 ku = *reinterpret_cast<const uint4*>(kb + (size_t)s * DEC_DH + sub * 8);
        const __half* kh = reinterpret_cast<const __half*>(&ku);
        float dot = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++) dot += qv[e] * __half2float(kh[e]);
        dot += __shfl_xor(dot, 1);
        dot += __shfl_xor(dot, 2);
        dot += __shfl_xor(dot, 4);
        if (sub == 0) { s_sc[s] = dot; tmax = fmaxf(tmax, dot); }
    }
    const float wmx = dec_wmax(tmax);
    if ((tid & 63) == 0) s_rmax[tid >> 6] = wmx;
    __syncthreads();
    float smax = -1e30f;
    for (int w = 0; w < 4; w++) smax = fmaxf(smax, s_rmax[w]);

    float tsum = 0.f;
    for (int s = tid; s < S_cur; s += 256) {
        const float p = expf(s_sc[s] - smax);
        s_sc[s] = p;
        tsum += p;
    }
    const float wsm = dec_wsum(tsum);
    if ((tid & 63) == 0) s_rsum[tid >> 6] = wsm;
    __syncthreads();
    const float inv_sum = 1.0f / (s_rsum[0] + s_rsum[1] + s_rsum[2] + s_rsum[3] + 1e-30f);

    float acc[8] = {0.f};
    for (int s = kg; s < S_cur; s += 32) {
        const float w = s_sc[s] * inv_sum;
        const uint4 vu = *reinterpret_cast<const uint4*>(vb + (size_t)s * DEC_DH + sub * 8);
        const __half* vh = reinterpret_cast<const __half*>(&vu);
#pragma unroll
        for (int e = 0; e < 8; e++) acc[e] += w * __half2float(vh[e]);
    }
    // Редукция по 8 группам внутри волны (шаги 8, 16, 32 в lane)
#pragma unroll
    for (int e = 0; e < 8; e++) {
        acc[e] += __shfl_xor(acc[e], 8);
        acc[e] += __shfl_xor(acc[e], 16);
        acc[e] += __shfl_xor(acc[e], 32);
    }
    if ((tid & 56) == 0) {   // первая группа 0..7 каждой из 4 волн
#pragma unroll
        for (int e = 0; e < 8; e++) s_out[tid >> 6][sub * 8 + e] = acc[e];
    }
    __syncthreads();
    if (tid < DEC_DH) {
        const float tot = s_out[0][tid] + s_out[1][tid] + s_out[2][tid] + s_out[3][tid];
        out[(size_t)b * DEC_KD + h * DEC_DH + tid] = __float2half(tot);
    }
}

// 6. Разреженное cross-внимание декодера на Vega 8: K/V в int8+fp16 scale, V читается только при p = exp(s - max) > eps.
// grid: (B, H), block: 256 (4 волны по 64 нити = 64 квада по 4 нити; нить держит 16 компонент d).
__global__ void __launch_bounds__(256) dec_attn_cross_sparse(
    const __half* __restrict__ qc,
    const int8_t* __restrict__ kc_q, const __half* __restrict__ kc_s,
    const int8_t* __restrict__ vc_q, const __half* __restrict__ vc_s,
    const int* __restrict__ chunk_id,
    __half* __restrict__ out,
    int S_def, int S_pad, size_t layer_stride_q, size_t layer_stride_s,
    float scale, float eps, int* __restrict__ out_kept = nullptr,
    const int* __restrict__ chunk_L = nullptr)
{
    const int b = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, lane = tid & 63;
    const int kq = tid >> 2, sub = tid & 3;   // 64 квада (0..63), 16 компонент d на нить
    const int chunk = chunk_id ? chunk_id[b] : 0;
    const int S = (chunk_L && chunk_id) ? chunk_L[chunk] : S_def;

    const __half* qp = qc + (size_t)b * DEC_KD + h * DEC_DH + sub * 16;
    float qv[16];
#pragma unroll
    for (int e = 0; e < 16; e++) qv[e] = __half2float(qp[e]);

    const size_t qoff = (size_t)chunk * layer_stride_q + (size_t)h * S_pad * DEC_DH;
    const size_t soff = (size_t)chunk * layer_stride_s + (size_t)h * S_pad;
    const int8_t* kqp = kc_q + qoff;
    const __half* ksp = kc_s + soff;
    const int8_t* vqp = vc_q + qoff;
    const __half* vsp = vc_s + soff;

    __shared__ float    s_sc[1536];
    __shared__ uint16_t s_idx[1536];
    __shared__ float    s_rmax[4], s_rsum[4];
    __shared__ float    s_out[4][64];
    __shared__ int      s_cnt;
    if (tid == 0) s_cnt = 0;

    // Проход 1: точный dot(Q, K) по всем S ключам (16 байт/нить коалесцированным uint4) и max
    float tmax = -1e30f;
#ifdef CROSS_F16_DOT
    __half2 qev[4], qod[4];
    const float qsc = 1.0f / 64.0f;
#pragma unroll
    for (int u = 0; u < 4; u++) {
        qev[u] = __floats2half2_rn(qv[u * 4 + 0] * qsc, qv[u * 4 + 2] * qsc);
        qod[u] = __floats2half2_rn(qv[u * 4 + 1] * qsc, qv[u * 4 + 3] * qsc);
    }
    __half2 c_off; { uint32_t uu = 0xe480e480u; memcpy(&c_off, &uu, 4); }
    for (int s = kq; s < S; s += 64) {
        const uint4 w4 = *reinterpret_cast<const uint4*>(kqp + (size_t)s * DEC_DH + sub * 16);
        const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
        __half2 a0 = __float2half2_rn(0.f), a1 = __float2half2_rn(0.f);
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const uint32_t word = ws[u];
            const uint32_t ue = (word & 0x00FF00FFu) | 0x64006400u;
            const uint32_t uo = ((word >> 8) & 0x00FF00FFu) | 0x64006400u;
            __half2 ke, ko;
            memcpy(&ke, &ue, 4); memcpy(&ko, &uo, 4);
            ke = __hadd2(ke, c_off); ko = __hadd2(ko, c_off);
            a0 = __hfma2(ke, qev[u], a0);
            a1 = __hfma2(ko, qod[u], a1);
        }
        const __half2 asum = __hadd2(a0, a1);
        float dot = (__low2float(asum) + __high2float(asum)) * 64.0f;
        dot += __shfl_xor(dot, 1);
        dot += __shfl_xor(dot, 2);
        if (sub == 0) {
            const float sc = dot * scale * __half2float(ksp[s]);
            s_sc[s] = sc;
            tmax = fmaxf(tmax, sc);
        }
    }
#else
    for (int s = kq; s < S; s += 64) {
        const uint4 w4 = *reinterpret_cast<const uint4*>(kqp + (size_t)s * DEC_DH + sub * 16);
        const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
        float dot = 0.f;
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const uint32_t word = ws[u];
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const int8_t q8 = (int8_t)((word >> (8 * c)) & 0xFF);
                dot += qv[u * 4 + c] * (float)q8;
            }
        }
        dot += __shfl_xor(dot, 1);
        dot += __shfl_xor(dot, 2);
        if (sub == 0) {
            const float sc = dot * scale * __half2float(ksp[s]);
            s_sc[s] = sc;
            tmax = fmaxf(tmax, sc);
        }
    }
#endif
    const float wmx = dec_wmax(tmax);
    if (lane == 0) s_rmax[tid >> 6] = wmx;
    __syncthreads();
    float smax = -1e30f;
    for (int w = 0; w < 4; w++) smax = fmaxf(smax, s_rmax[w]);

    // Проход 2: softmax + агрегация волной через __ballot / __popcll (1 атомик на волну)
    float ksum = 0.f;
    for (int s0 = 0; s0 < S; s0 += 256) {
        const int s = s0 + tid;
        float p = 0.f;
        if (s < S) p = expf(s_sc[s] - smax);
        const bool keep = (s < S) && (p > eps);
        const unsigned long long mask = __ballot(keep);
        int base = 0;
        if (lane == 0 && mask) base = atomicAdd(&s_cnt, __popcll(mask));
        base = __shfl(base, 0);
        if (keep) {
            const int idx_pos = base + __popcll(mask & ((1ULL << lane) - 1ULL));
            s_idx[idx_pos] = (uint16_t)s;
            s_sc[s] = p;
            ksum += p;
        }
    }
    const float wsm = dec_wsum(ksum);
    if (lane == 0) s_rsum[tid >> 6] = wsm;
    __syncthreads();
    const int n_kept = s_cnt;
    if (out_kept && b == 0 && tid == 0) out_kept[h] = n_kept;
    const float inv_sum = 1.0f / (s_rsum[0] + s_rsum[1] + s_rsum[2] + s_rsum[3] + 1e-30f);

    // Проход 3: V-взвешивание только по n_kept индексам
    float acc[16] = {0.f};
    for (int i = kq; i < n_kept; i += 64) {
        const int s = (int)s_idx[i];
        const float wt = s_sc[s] * inv_sum * __half2float(vsp[s]);
        const uint4 w4 = *reinterpret_cast<const uint4*>(vqp + (size_t)s * DEC_DH + sub * 16);
        const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const uint32_t word = ws[u];
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const int8_t v8 = (int8_t)((word >> (8 * c)) & 0xFF);
                acc[u * 4 + c] += wt * (float)v8;
            }
        }
    }
    // Редукция по 16 квадам внутри волны (шаги 4, 8, 16, 32 в lane)
#pragma unroll
    for (int e = 0; e < 16; e++) {
        acc[e] += __shfl_xor(acc[e], 4);
        acc[e] += __shfl_xor(acc[e], 8);
        acc[e] += __shfl_xor(acc[e], 16);
        acc[e] += __shfl_xor(acc[e], 32);
    }
    if ((tid & 60) == 0) {   // первый квад 0..3 каждой из 4 волн
#pragma unroll
        for (int e = 0; e < 16; e++) s_out[tid >> 6][sub * 16 + e] = acc[e];
    }
    __syncthreads();
    if (tid < DEC_DH) {
        const float tot = s_out[0][tid] + s_out[1][tid] + s_out[2][tid] + s_out[3][tid];
        out[(size_t)b * DEC_KD + h * DEC_DH + tid] = __float2half(tot);
    }
}

// 7. Простая жадная выборка argmax [B, V] fp16 -> next_tok[B]. grid: B, block: 512.
__global__ void __launch_bounds__(512) dec_greedy_sample(
    const __half* __restrict__ logits, int* __restrict__ next_tok, int V, int ld_logits)
{
    const int b = blockIdx.x, tid = threadIdx.x, wid = tid >> 6, lane = tid & 63;
    const __half* row = logits + (size_t)b * ld_logits;
    float mx = -1e30f; int id = 0;
    for (int i = tid; i < V; i += 512) {
        const float v = __half2float(row[i]);
        if (v > mx) { mx = v; id = i; }
    }
    for (int o = 32; o > 0; o >>= 1) {
        const float pv = __shfl_xor(mx, o);
        const int   pi = __shfl_xor(id, o);
        if (pv > mx || (pv == mx && pi < id)) { mx = pv; id = pi; }
    }
    __shared__ float s_mx[8];
    __shared__ int   s_id[8];
    if (lane == 0) { s_mx[wid] = mx; s_id[wid] = id; }
    __syncthreads();
    if (tid == 0) {
        float bm = s_mx[0]; int bi = s_id[0];
        for (int w = 1; w < 8; w++) {
            if (s_mx[w] > bm || (s_mx[w] == bm && s_id[w] < bi)) { bm = s_mx[w]; bi = s_id[w]; }
        }
        next_tok[b] = bi;
    }
}
