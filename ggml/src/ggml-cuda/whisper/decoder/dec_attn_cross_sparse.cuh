#pragma once
// [Wispher-Custom] whisper/decoder/dec_attn_cross_sparse.cuh — cross-внимание декодера (K/V = q4_0, K в домене FWHT64)
// одним ядром на (голова, слот): точный максимум по всем S токенам, затем V читается ТОЛЬКО для токенов с весом
// softmax p = exp(s - max) > eps (остальные отбрасываются, нормировка — по оставленным). Нет Split-K и ядра свёртки.
// Включается ТОЛЬКО из whisper-dec-attn.cu (после dec_state.cuh).
//
// Проход 1 (K): варп берёт плитку из 32 токенов (32 строки по 36 Б = 288 слов подряд), грузит её слитно в SMEM,
//   затем поток считает скалярное произведение своей строки целиком: 16 dp4a (полубайты -> байты масками), −8·Σq.
//   Строка 36 Б = 9 слов, шаг 9 взаимно прост с 32 — чтение SMEM без конфликтов банков.
// Проход 2 (V): отбор токенов (ballot + атомик в SMEM), 32 группы по 8 потоков, поток — 8 измерений (как в q4_0-ядре).

constexpr int WXS_THREADS = 256;
constexpr int WXS_SMAX    = 1536;   // предел S (n_audio_ctx = 1500)

__global__ void __launch_bounds__(WXS_THREADS) wdec_xattn_sparse_kernel(
    const float   * __restrict__ Q,       // [B][H*64] (cross-Q из GEMM, не повёрнут)
    const char    * __restrict__ Kc,      // слой: [слот][H][n_ctx_pad][36 Б]
    const char    * __restrict__ Vc,
    float         * __restrict__ out,     // [B][H*64]
    const uint8_t * __restrict__ slot_finished,
    const int32_t * __restrict__ slot_chunk_id,
    int S, float scale, float eps,
    int64_t head_stride, int64_t slot_stride, int ldq)
{
    const int h = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (slot_finished && slot_finished[b]) return;

    __shared__ float    s_sc[WXS_SMAX];          // оценки, затем p
    __shared__ uint16_t s_idx[WXS_SMAX];         // оставленные токены
    __shared__ uint32_t s_tile[8][288];          // плитка K варпа; затем [32][64] float для свёртки V
    __shared__ int      s_q[16];
    __shared__ float    s_red[8];
    __shared__ float    s_qsc;
    __shared__ int      s_cnt;

    const int chunk = slot_chunk_id ? slot_chunk_id[b] : b;
    const char * kb = Kc + (int64_t)chunk * slot_stride + (int64_t)h * head_stride;
    const char * vb = Vc + (int64_t)chunk * slot_stride + (int64_t)h * head_stride;

    // Q: FWHT64 + INT8 с общим масштабом (как в q4_0-ядре)
    if (warp == 0) {
        const float * q = Q + (int64_t)b * ldq + h * WDEC_D;
        float x0 = q[lane * 2], x1 = q[lane * 2 + 1];
        fwht64_reg(x0, x1, lane);
        float a = fmaxf(fabsf(x0), fabsf(x1));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
        const float qs = a > 1e-8f ? a / 127.0f : 1.0f, inv = a > 1e-8f ? 1.0f / qs : 0.0f;
        const int i0 = __float2int_rn(x0 * inv), i1 = __float2int_rn(x1 * inv);
        // слово w = элементы 4w..4w+3: lane даёт пару (2·lane, 2·lane+1) — собираем через shfl
        const int pr = (i0 & 0xFF) | ((i1 & 0xFF) << 8);
        const int nb = __shfl_down_sync(0xffffffff, pr, 1);
        if ((lane & 1) == 0) s_q[lane >> 1] = pr | (nb << 16);
        if (lane == 0) { s_qsc = qs; s_cnt = 0; }
    }
    __syncthreads();
    int qw[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) qw[i] = s_q[i];
    int qsum0 = 0, qsum1 = 0;   // Σq по блокам (поправка на −8)
    #pragma unroll
    for (int i = 0; i < 8; ++i) { qsum0 = __dp4a(qw[i], 0x01010101, qsum0); qsum1 = __dp4a(qw[8 + i], 0x01010101, qsum1); }
    const float sc_mul = s_qsc * scale;

    // ---- проход 1: оценки всех токенов ----
    float mx = -1e30f;
    const int n_tiles = (S + 31) >> 5;
    const uint32_t * kw = reinterpret_cast<const uint32_t *>(kb);
    for (int t = warp; t < n_tiles; t += 8) {
        const int w0 = t * 288, wlim = S * 9 - w0;
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            const int w = lane + 32 * i;
            s_tile[warp][w] = w < wlim ? __ldg(kw + w0 + w) : 0u;
        }
        __syncwarp();
        uint32_t W[9];
        #pragma unroll
        for (int i = 0; i < 9; ++i) W[i] = s_tile[warp][lane * 9 + i];
        __syncwarp();
        const float d0 = __half2float(__ushort_as_half((unsigned short)(W[0] & 0xFFFF)));
        const float d1 = __half2float(__ushort_as_half((unsigned short)(W[4] >> 16)));
        int a0 = 0, a1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t x = __byte_perm(W[k], W[k + 1], 0x5432);   // байты qs блока 0
            a0 = __dp4a(qw[k],     (int)(x & 0x0F0F0F0Fu), a0);
            a0 = __dp4a(qw[4 + k], (int)((x >> 4) & 0x0F0F0F0Fu), a0);
            const uint32_t y = W[5 + k];                              // байты qs блока 1 (выровнены)
            a1 = __dp4a(qw[8 + k],  (int)(y & 0x0F0F0F0Fu), a1);
            a1 = __dp4a(qw[12 + k], (int)((y >> 4) & 0x0F0F0F0Fu), a1);
        }
        const int s = t * 32 + lane;
        if (s < S) {
            const float sc = (d0 * (float)(a0 - 8 * qsum0) + d1 * (float)(a1 - 8 * qsum1)) * sc_mul;
            s_sc[s] = sc;
            mx = fmaxf(mx, sc);
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    if (lane == 0) s_red[warp] = mx;
    __syncthreads();
    mx = s_red[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, s_red[i]);
    __syncthreads();

    // ---- отбор: p = exp(s - max) > eps ----
    float l = 0.0f;
    for (int s0 = 0; s0 < S; s0 += WXS_THREADS) {
        const int s = s0 + tid;
        float p = 0.0f;
        if (s < S) p = __expf(s_sc[s] - mx);
        const bool keep = s < S && p > eps;
        const unsigned m = __ballot_sync(0xffffffff, keep);
        int base = 0;
        if (lane == 0 && m) base = atomicAdd(&s_cnt, __popc(m));
        base = __shfl_sync(0xffffffff, base, 0);
        if (keep) {
            const int pos = base + __popc(m & ((1u << lane) - 1u));
            s_idx[pos] = (uint16_t)s;
            s_sc[s] = p;
            l += p;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffff, l, o);
    if (lane == 0) s_red[warp] = l;
    __syncthreads();
    const int cnt = s_cnt;

    // ---- проход 2: V только по оставленным токенам ----
    const int g = tid >> 3, gl = tid & 7, blk = gl >> 2, sub = gl & 3;
    const int qoff = blk * 18 + 2 + (sub & 1) * 8, sh = sub >= 2 ? 4 : 0;
    float acc[8] = {};
    for (int j = g; j < cnt; j += 32) {
        const int s = s_idx[j];
        const float p = s_sc[s];
        const char * row = vb + (int64_t)s * 36;
        const float dv = __half2float(*reinterpret_cast<const __half *>(row + blk * 18)) * p;
        const uint16_t * u = reinterpret_cast<const uint16_t *>(row + qoff);
        const uint32_t r0 = ((uint32_t)__ldg(u) | ((uint32_t)__ldg(u + 1) << 16)) >> sh;
        const uint32_t r1 = ((uint32_t)__ldg(u + 2) | ((uint32_t)__ldg(u + 3) << 16)) >> sh;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i]     += dv * (float)((int)((r0 >> (8 * i)) & 0xF) - 8);
            acc[4 + i] += dv * (float)((int)((r1 >> (8 * i)) & 0xF) - 8);
        }
    }
    float * red = reinterpret_cast<float *>(&s_tile[0][0]);   // [32 группы][64]
    #pragma unroll
    for (int i = 0; i < 8; ++i) red[g * 64 + gl * 8 + i] = acc[i];
    __syncthreads();
    if (tid < WDEC_D) {
        float lt = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) lt += s_red[i];
        float o = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < 32; ++k) o += red[k * 64 + tid];
        out[(int64_t)b * ldq + h * WDEC_D + tid] = lt > 0.0f ? o / lt : 0.0f;
    }
}
