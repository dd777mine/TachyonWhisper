#pragma once
// [Wispher-Custom] whisper/encoder/enc_attn.cuh — Flash Attention энкодера (FP16 MMA, FP32 аккумулятор)
// Включается ТОЛЬКО из whisper-encoder.cu (единая единица трансляции: тот же код ядер, что и до разбиения).

// ---------------------------------------------------------------------------
//  4. Flash Attention (Dual-CTA/SM, Shared K/P union, 4 warps = 128 threads, BQ=64)
// ---------------------------------------------------------------------------
struct alignas(16) wenc_fa_smem {
    half  q[WA_BQ * WA_QP];                 //  9216 B
    union {
        half k[WA_BK2 * WA_QP];             //  9216 B
        half p[WA_BQ  * WA_QP];             //  9216 B
    };
    half  v[WA_BK2 * WA_VP];                //  9216 B
    float red_max[WA_NWARP][WA_BQ * 2];     //  2048 B
    float red_sum[WA_NWARP][WA_BQ * 2];     //  2048 B
}; // 31,744 B -> 2 CTAs per SM!

__device__ __forceinline__ void wenc_fa_gmem_tile(
        float4 (&kr)[WA_NIT], float4 (&vr)[WA_NIT],
        const half * __restrict__ qkv, int ldq, int hd, int n0, int chunk_lim)
{
    #pragma unroll
    for (int it = 0; it < WA_NIT; ++it) {
        const int j  = threadIdx.x + it * WA_NTHREADS;   // 0..511
        const int r  = j >> 3;                           // token 0..63
        const int c  = j & 7;                            // channel group 0..7
        const int gr = n0 + r;
        const half * g = qkv + (size_t)gr * ldq + hd + c * 8;
        const bool ok = (gr < chunk_lim);
        kr[it] = ok ? *(const float4 *)(g + WENC_K)     : make_float4(0.f, 0.f, 0.f, 0.f);
        vr[it] = ok ? *(const float4 *)(g + 2 * WENC_K) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
}

__device__ __forceinline__ void wenc_fa_smem_k(half * ksm, const float4 (&kr)[WA_NIT]) {
    #pragma unroll
    for (int it = 0; it < WA_NIT; ++it) {
        const int j = threadIdx.x + it * WA_NTHREADS;
        const int r = j >> 3, c = j & 7;
        *(float4 *)(ksm + r * WA_QP + c * 8) = kr[it];
    }
}

__device__ __forceinline__ void wenc_fa_smem_v(half * vsm, const float4 (&vr)[WA_NIT]) {
    #pragma unroll
    for (int it = 0; it < WA_NIT; ++it) {
        const int j = threadIdx.x + it * WA_NTHREADS;
        const int r = j >> 3, c = j & 7;
        *(float4 *)(vsm + r * WA_VP + c * 8) = vr[it];
    }
}

__global__ __launch_bounds__(WA_NTHREADS, 2)
void wenc_flash_kernel(const half * __restrict__ qkv, int ldq,
                       half * __restrict__ out, int ldo,
                       float scale)
{
    __shared__ wenc_fa_smem sm;

    const int tid  = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WA_WN, wn = warp % WA_WN;
    const int lrow = lane >> 2, lcol = lane & 3;

    const int b_idx      = blockIdx.z;
    const int chunk_base = b_idx * 1500;
    const int chunk_lim  = chunk_base + 1500;

    const int m0 = chunk_base + blockIdx.x * WA_BQ;
    const int h  = blockIdx.y;
    const int hd = h * WA_D;
    constexpr int ntiles = (1500 + WA_BK2 - 1) / WA_BK2;

    #pragma unroll
    for (int it = 0; it < WA_NIT; ++it) {
        const int j = tid + it * WA_NTHREADS;
        const int r = j >> 3, c = j & 7;
        const int gr = m0 + r;
        *(float4 *)(&sm.q[r * WA_QP + c * 8]) =
            (gr < chunk_lim) ? *(const float4 *)(qkv + (size_t)gr * ldq + hd + c * 8)
                             : make_float4(0.f, 0.f, 0.f, 0.f);
    }

    float oacc[2][4][4];
    float rmax[4], rsum[4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int e = 0; e < 4; ++e) oacc[i][j][e] = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { rmax[i] = -1e30f; rsum[i] = 0.0f; }

    float4 kr[WA_NIT], vr[WA_NIT];
    wenc_fa_gmem_tile(kr, vr, qkv, ldq, hd, chunk_base, chunk_lim);
    wenc_fa_smem_k(sm.k, kr);
    __syncthreads();

    for (int it = 0; it < ntiles; ++it) {
        const int n0 = chunk_base + it * WA_BK2;

        wenc_fa_smem_v(sm.v, vr);

        if (it + 1 < ntiles) {
            wenc_fa_gmem_tile(kr, vr, qkv, ldq, hd, chunk_base + (it + 1) * WA_BK2, chunk_lim);
        }

        float acc[2][4][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
          #pragma unroll
          for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t af[2][4], bf[4][2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const half * p = sm.q + (wm * 32 + i * 16 + (lane & 15)) * WA_QP
                                       + ks * 16 + ((lane >> 4) << 3);
                wenc_ldmatrix_x4(af[i], wenc_sptr(p));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const half * p = sm.k + (wn * 32 + j * 8 + (lane & 7)) * WA_QP
                                      + ks * 16 + ((lane >> 3) << 3);
                uint32_t r[4];
                wenc_ldmatrix_x4(r, wenc_sptr(p));
                bf[j][0] = r[0]; bf[j][1] = r[1];
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i)
              #pragma unroll
              for (int j = 0; j < 4; ++j) wenc_mma(acc[i][j], af[i], bf[j]);
        }

        const int keycol = n0 + wn * 32 + lcol * 2;
        float rm[4];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            float a = -1e30f, b = -1e30f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int  c   = keycol + j * 8;
                const bool ok0 = (c < chunk_lim);
                const bool ok1 = (c + 1 < chunk_lim);
                a = fmaxf(a, (ok0 ? acc[i][j][0] * scale : -1e30f));
                a = fmaxf(a, (ok1 ? acc[i][j][1] * scale : -1e30f));
                b = fmaxf(b, (ok0 ? acc[i][j][2] * scale : -1e30f));
                b = fmaxf(b, (ok1 ? acc[i][j][3] * scale : -1e30f));
            }
            rm[i * 2 + 0] = wenc_warp_max(a);
            rm[i * 2 + 1] = wenc_warp_max(b);
        }
        const int rr_lo = wm * 32 + lrow, rr_hi = rr_lo + 8;
        if (lcol == 0) {
            sm.red_max[wn][rr_lo]         = rm[0];
            sm.red_max[wn][rr_hi]         = rm[1];
            sm.red_max[wn][WA_BQ + rr_lo] = rm[2];
            sm.red_max[wn][WA_BQ + rr_hi] = rm[3];
        }
        __syncthreads(); // B1

        float mnew[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r  = (i & 1) ? rr_hi : rr_lo;
            const int rq = r + (i < 2 ? 0 : WA_BQ);
            float mm = fmaxf(sm.red_max[0][rq], sm.red_max[1][rq]);
            mnew[i] = fmaxf(rmax[i], mm);
        }

        float rs[4];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r_lo = wm * 32 + i * 16 + lrow, r_hi = r_lo + 8;
            float a = 0.0f, b = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int  c   = keycol + j * 8;
                const bool ok0 = (c < chunk_lim);
                const bool ok1 = (c + 1 < chunk_lim);
                float p0 = ok0 ? expf(acc[i][j][0] * scale - mnew[i * 2 + 0]) : 0.0f;
                float p1 = ok1 ? expf(acc[i][j][1] * scale - mnew[i * 2 + 0]) : 0.0f;
                float p2 = ok0 ? expf(acc[i][j][2] * scale - mnew[i * 2 + 1]) : 0.0f;
                float p3 = ok1 ? expf(acc[i][j][3] * scale - mnew[i * 2 + 1]) : 0.0f;
                a += p0 + p1;
                b += p2 + p3;
                const int cc = wn * 32 + j * 8 + lcol * 2;
                *(uint32_t *)&sm.p[r_lo * WA_QP + cc] = wenc_f2h(p0, p1);
                *(uint32_t *)&sm.p[r_hi * WA_QP + cc] = wenc_f2h(p2, p3);
            }
            rs[i * 2 + 0] = wenc_warp_sum2(a);
            rs[i * 2 + 1] = wenc_warp_sum2(b);
        }
        if (lcol == 0) {
            sm.red_sum[wn][rr_lo]         = rs[0];
            sm.red_sum[wn][rr_hi]         = rs[1];
            sm.red_sum[wn][WA_BQ + rr_lo] = rs[2];
            sm.red_sum[wn][WA_BQ + rr_hi] = rs[3];
        }
        float alpha[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) alpha[i] = expf(rmax[i] - mnew[i]);
        #pragma unroll
        for (int i = 0; i < 2; ++i)
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
                oacc[i][j][0] *= alpha[i * 2 + 0]; oacc[i][j][1] *= alpha[i * 2 + 0];
                oacc[i][j][2] *= alpha[i * 2 + 1]; oacc[i][j][3] *= alpha[i * 2 + 1];
          }
        __syncthreads(); // B2

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int  r  = (i & 1) ? rr_hi : rr_lo;
            const int  rq = r + (i < 2 ? 0 : WA_BQ);
            const float tot = sm.red_sum[0][rq] + sm.red_sum[1][rq];
            rsum[i] = rsum[i] * alpha[i] + tot;
            rmax[i] = mnew[i];
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t af[2][4], bf[4][2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const half * p = sm.p + (wm * 32 + i * 16 + (lane & 15)) * WA_QP
                                       + ks * 16 + ((lane >> 4) << 3);
                wenc_ldmatrix_x4(af[i], wenc_sptr(p));
            }
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                uint32_t r[4];
                const half * p = sm.v + (ks * 16 + kt * 8 + (lane & 7)) * WA_VP
                                      + wn * 32 + ((lane >> 3) << 3);
                wenc_ldmatrix_x4_trans(r, wenc_sptr(p));
                #pragma unroll
                for (int j = 0; j < 4; ++j) bf[j][kt] = r[j];
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i)
              #pragma unroll
              for (int j = 0; j < 4; ++j) wenc_mma(oacc[i][j], af[i], bf[j]);
        }

        if (it + 1 < ntiles) {
            __syncthreads();
            wenc_fa_smem_k(sm.k, kr);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = hd + wn * 32 + j * 8 + lcol * 2;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r_lo = m0 + wm * 32 + i * 16 + lrow;
            if (r_lo < chunk_lim) {
                const float inv = 1.0f / rsum[i * 2 + 0];
                *(uint32_t *)(out + (size_t)r_lo * ldo + d) =
                    wenc_f2h(oacc[i][j][0] * inv, oacc[i][j][1] * inv);
            }
            const int r_hi = r_lo + 8;
            if (r_hi < chunk_lim) {
                const float inv = 1.0f / rsum[i * 2 + 1];
                *(uint32_t *)(out + (size_t)r_hi * ldo + d) =
                    wenc_f2h(oacc[i][j][2] * inv, oacc[i][j][3] * inv);
            }
        }
    }
}

static inline cudaError_t wenc_flash_launch(
        const half * qkv, int ldq, half * out, int ldo,
        int B_chunk, int nhead, float scale, cudaStream_t stream)
{
    dim3 grid((1500 + WA_BQ - 1) / WA_BQ, nhead, B_chunk);
    wenc_flash_kernel<<<grid, WA_NTHREADS, 0, stream>>>(
        qkv, ldq, out, ldo, scale);
    return cudaGetLastError();
}
