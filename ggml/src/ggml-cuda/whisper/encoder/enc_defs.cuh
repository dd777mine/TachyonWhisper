#pragma once
// [Wispher-Custom] whisper/encoder/enc_defs.cuh — геометрия attention и вспомогательные функции распаковки Q4_K
// Включается ТОЛЬКО из whisper-encoder.cu (единая единица трансляции: тот же код ядер, что и до разбиения).

// ---------------------------------------------------------------------------
//  Attention geometry
// ---------------------------------------------------------------------------
#define WA_BQ          64                  // queries per CTA
#define WA_BK2         64                  // keys per iteration
#define WA_D           64                  // head dimension
#define WA_QP          (WA_D + 8)          // 72 halves
#define WA_VP          (WA_D + 8)          // 72 halves
#define WA_NTHREADS   128                  // 4 warps
#define WA_WM           2
#define WA_WN           2
#define WA_NWARP       (WA_WM * WA_WN)     // 4
#define WA_NIT         ((WA_BK2 * (WA_D / 8)) / WA_NTHREADS) // 4 float4 / thread / tile

// ---------------------------------------------------------------------------
//  Device helpers
// ---------------------------------------------------------------------------
static inline __device__ void wenc_get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}
