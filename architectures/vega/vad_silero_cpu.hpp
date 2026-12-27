#pragma once
// [Wispher-Custom] architectures/vega/vad_silero_cpu.hpp
// Автономный CPU Silero VAD v5.1.2 (AVX2+FMA полиномиальные exp/tanh, OpenMP STFT+Conv1d+ih,
// поблочный LSTM, сегментация и упаковка BFD / Next-Fit).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

struct VegaVadSegment {
    int64_t start_cs;
    int64_t end_cs;
};

struct VegaVadMapPoint {
    int64_t processed_cs;
    int64_t orig_cs;
};

struct VegaVadParams {
    float threshold = 0.5f;
    int   min_speech_duration_ms = 250;
    int   min_silence_duration_ms = 100;
    int   max_gap_ms = 200;
    float max_speech_duration_s = 1e9f;
    int   speech_pad_ms = 30;
    float samples_overlap = 0.1f;
};

struct VegaSileroVad {
    int32_t n_window = 512;
    int32_t n_context = 64;
    std::vector<float> stft_w;   // [258][256]
    std::vector<float> enc_w[4], enc_b[4];
    int enc_in[4] = {}, enc_out[4] = {}, enc_k[4] = {};
    std::vector<float> ih_w, hh_w, lstm_b;
    std::vector<float> fin_w;
    float fin_b = 0.0f;

    static inline float fp16_to_f32(uint16_t h) {
        uint32_t s = (uint32_t)(h & 0x8000u) << 16;
        uint32_t e = (h >> 10) & 0x1Fu;
        uint32_t m = h & 0x3FFu;
        uint32_t v = 0;
        if (e == 0) {
            if (m == 0) v = s;
            else { e = 1; while ((m & 0x400u) == 0) { m <<= 1; e--; } m &= 0x3FFu; v = s | ((e + 112) << 23) | (m << 13); }
        } else if (e == 31) {
            v = s | 0x7F800000u | (m << 13);
        } else {
            v = s | ((e + 112) << 23) | (m << 13);
        }
        float f; std::memcpy(&f, &v, 4); return f;
    }

    bool load(const char* path) {
        FILE* f = std::fopen(path, "rb");
        if (!f) { std::fprintf(stderr, "[VegaVAD] cannot open %s\n", path); return false; }
        auto rd = [&](void* dst, size_t sz) -> bool { return std::fread(dst, 1, sz, f) == sz; };
        uint32_t magic = 0; int32_t slen = 0;
        if (!rd(&magic, 4) || magic != 0x67676d6cu || !rd(&slen, 4)) { std::fclose(f); return false; }
        std::string tp(slen, '\0');
        if (!rd(tp.data(), slen)) { std::fclose(f); return false; }
        int32_t maj, minv, pat, li, lh, fi, fo, nl;
        if (!rd(&maj, 4) || !rd(&minv, 4) || !rd(&pat, 4)) { std::fclose(f); return false; }
        if (!rd(&n_window, 4) || !rd(&n_context, 4) || !rd(&nl, 4) || nl != 4) { std::fclose(f); return false; }
        for (int i = 0; i < 4; ++i) if (!rd(&enc_in[i], 4) || !rd(&enc_out[i], 4) || !rd(&enc_k[i], 4)) { std::fclose(f); return false; }
        if (!rd(&li, 4) || !rd(&lh, 4) || !rd(&fi, 4) || !rd(&fo, 4)) { std::fclose(f); return false; }

        std::vector<float> bias_ih, bias_hh;
        while (true) {
            int32_t nd = 0, len = 0, tt = 0;
            if (std::fread(&nd, 4, 1, f) != 1) break;
            if (!rd(&len, 4) || !rd(&tt, 4)) { std::fclose(f); return false; }
            int32_t ne[4] = {1, 1, 1, 1}; size_t nel = 1;
            for (int i = 0; i < nd; ++i) { if (!rd(&ne[i], 4)) { std::fclose(f); return false; } nel *= ne[i]; }
            std::string name(len, '\0');
            if (!rd(name.data(), len)) { std::fclose(f); return false; }
            std::vector<float> buf(nel);
            if (tt == 1) {
                std::vector<uint16_t> h(nel);
                if (!rd(h.data(), nel * 2)) { std::fclose(f); return false; }
                for (size_t i = 0; i < nel; ++i) buf[i] = fp16_to_f32(h[i]);
            } else {
                if (!rd(buf.data(), nel * 4)) { std::fclose(f); return false; }
            }
            if (name == "_model.stft.forward_basis_buffer") stft_w = std::move(buf);
            else if (name.rfind("_model.encoder.", 0) == 0) {
                int idx = name[15] - '0';
                if (name.find("weight") != std::string::npos) {
                    int oc = enc_out[idx], ic = enc_in[idx], k = enc_k[idx];
                    enc_w[idx].resize((size_t)oc * k * ic);
                    for (int o = 0; o < oc; ++o)
                        for (int c = 0; c < ic; ++c)
                            for (int t = 0; t < k; ++t)
                                enc_w[idx][((size_t)o * k + t) * ic + c] = buf[((size_t)o * ic + c) * k + t];
                } else enc_b[idx] = std::move(buf);
            } else if (name == "_model.decoder.rnn.weight_ih") ih_w = std::move(buf);
            else if (name == "_model.decoder.rnn.weight_hh") hh_w = std::move(buf);
            else if (name == "_model.decoder.rnn.bias_ih") bias_ih = std::move(buf);
            else if (name == "_model.decoder.rnn.bias_hh") bias_hh = std::move(buf);
            else if (name == "_model.decoder.decoder.2.weight") fin_w = std::move(buf);
            else if (name == "_model.decoder.decoder.2.bias") fin_b = buf[0];
        }
        std::fclose(f);
        if (stft_w.empty() || ih_w.empty() || hh_w.empty() || fin_w.empty()) return false;
        lstm_b.resize(512);
        for (int i = 0; i < 512; ++i) lstm_b[i] = bias_ih[i] + bias_hh[i];
        return true;
    }

    static inline float dot_f32(const float* a, const float* b, int n) {
#if defined(__AVX2__) && defined(__FMA__)
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 15 < n; i += 16) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
        }
        for (; i + 7 < n; i += 8) acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc0 = _mm256_add_ps(acc0, acc1);
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
        s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
        float sum = _mm_cvtss_f32(s);
        for (; i < n; ++i) sum += a[i] * b[i];
        return sum;
#else
        float sum = 0.0f; for (int i = 0; i < n; ++i) sum += a[i] * b[i]; return sum;
#endif
    }

#if defined(__AVX2__) && defined(__FMA__)
    // Быстрый AVX2 exp(x) (~1e-6 точность, без вызовов libm)
    static inline __m256 exp256_fast(__m256 x) {
        x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.0f)), _mm256_set1_ps(-88.0f));
        const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
        const __m256 c_half = _mm256_set1_ps(0.5f);
        __m256 fx = _mm256_fmadd_ps(x, log2e, c_half);
        __m256 tmp = _mm256_floor_ps(fx);
        __m256i imm0 = _mm256_cvttps_epi32(tmp);
        tmp = _mm256_cvtepi32_ps(imm0);
        __m256 r = _mm256_fnmadd_ps(tmp, _mm256_set1_ps(0.693359375f), x);
        r = _mm256_fnmadd_ps(tmp, _mm256_set1_ps(-2.12194440e-4f), r);
        __m256 z = _mm256_mul_ps(r, r);
        __m256 y = _mm256_set1_ps(1.9875691500e-4f);
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.3981999507e-3f));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.3334519073e-3f));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1665795894e-2f));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666665459e-1f));
        y = _mm256_fmadd_ps(y, r, c_half);
        y = _mm256_fmadd_ps(y, z, r);
        y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
        imm0 = _mm256_add_epi32(imm0, _mm256_set1_epi32(0x7f));
        imm0 = _mm256_slli_epi32(imm0, 23);
        return _mm256_mul_ps(y, _mm256_castsi256_ps(imm0));
    }
    static inline __m256 sig256_fast(__m256 x) {
        __m256 e = exp256_fast(_mm256_sub_ps(_mm256_setzero_ps(), x));
        return _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_add_ps(_mm256_set1_ps(1.0f), e));
    }
    static inline __m256 tanh256_fast(__m256 x) {
        __m256 e2 = exp256_fast(_mm256_add_ps(x, x));
        __m256 one = _mm256_set1_ps(1.0f);
        return _mm256_div_ps(_mm256_sub_ps(e2, one), _mm256_add_ps(e2, one));
    }
#endif

    // 4-строчный matvec [512][128] -> out[512] с минимальным числом горизонтальных редукций
    static inline void matvec_512x128_add(const float* __restrict__ w, const float* __restrict__ x,
                                          const float* __restrict__ addv, float* __restrict__ out) {
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 x0 = _mm256_loadu_ps(x + 0),   x1 = _mm256_loadu_ps(x + 8);
        const __m256 x2 = _mm256_loadu_ps(x + 16),  x3 = _mm256_loadu_ps(x + 24);
        const __m256 x4 = _mm256_loadu_ps(x + 32),  x5 = _mm256_loadu_ps(x + 40);
        const __m256 x6 = _mm256_loadu_ps(x + 48),  x7 = _mm256_loadu_ps(x + 56);
        const __m256 x8 = _mm256_loadu_ps(x + 64),  x9 = _mm256_loadu_ps(x + 72);
        const __m256 xa = _mm256_loadu_ps(x + 80),  xb = _mm256_loadu_ps(x + 88);
        const __m256 xc = _mm256_loadu_ps(x + 96),  xd = _mm256_loadu_ps(x + 104);
        const __m256 xe = _mm256_loadu_ps(x + 112), xf = _mm256_loadu_ps(x + 120);
        for (int r = 0; r < 512; r += 4) {
            const float* w0 = w + (r + 0) * 128;
            const float* w1 = w + (r + 1) * 128;
            const float* w2 = w + (r + 2) * 128;
            const float* w3 = w + (r + 3) * 128;
            __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(w0), x0), b0 = _mm256_mul_ps(_mm256_loadu_ps(w0 + 8), x1);
            __m256 a1 = _mm256_mul_ps(_mm256_loadu_ps(w1), x0), b1 = _mm256_mul_ps(_mm256_loadu_ps(w1 + 8), x1);
            __m256 a2 = _mm256_mul_ps(_mm256_loadu_ps(w2), x0), b2 = _mm256_mul_ps(_mm256_loadu_ps(w2 + 8), x1);
            __m256 a3 = _mm256_mul_ps(_mm256_loadu_ps(w3), x0), b3 = _mm256_mul_ps(_mm256_loadu_ps(w3 + 8), x1);
            #define FMA_STEP(idx, xx, yy) \
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + idx), xx, a0); b0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + idx + 8), yy, b0); \
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + idx), xx, a1); b1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + idx + 8), yy, b1); \
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + idx), xx, a2); b2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + idx + 8), yy, b2); \
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + idx), xx, a3); b3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + idx + 8), yy, b3);
            FMA_STEP(16, x2, x3); FMA_STEP(32, x4, x5); FMA_STEP(48, x6, x7);
            FMA_STEP(64, x8, x9); FMA_STEP(80, xa, xb); FMA_STEP(96, xc, xd); FMA_STEP(112, xe, xf);
            #undef FMA_STEP
            a0 = _mm256_add_ps(a0, b0); a1 = _mm256_add_ps(a1, b1);
            a2 = _mm256_add_ps(a2, b2); a3 = _mm256_add_ps(a3, b3);
            // Горизонтальная свёртка 4 регистров в один __m128 через transpose+add
            __m256 h01 = _mm256_hadd_ps(a0, a1);
            __m256 h23 = _mm256_hadd_ps(a2, a3);
            __m256 hh  = _mm256_hadd_ps(h01, h23);
            __m128 sum4 = _mm_add_ps(_mm256_castps256_ps128(hh), _mm256_extractf128_ps(hh, 1));
            sum4 = _mm_add_ps(sum4, _mm_loadu_ps(addv + r));
            _mm_storeu_ps(out + r, sum4);
        }
#else
        for (int r = 0; r < 512; ++r) out[r] = dot_f32(w + r * 128, x, 128) + addv[r];
#endif
    }

#if defined(__AVX2__) && defined(__FMA__)
    // 8-чанковый matvec: w[OC][IC] * x[IC][8] (+ bias[OC], optional ReLU) -> y[OC][8], без горизонтальных редукций.
    static inline void matvec_kx8(const float* __restrict__ w, int OC, int IC,
                                  const float* __restrict__ x_ic8, const float* __restrict__ bias,
                                  float* __restrict__ y_oc8, bool relu) {
        int o = 0;
        const __m256 vz = _mm256_setzero_ps();
        for (; o + 3 < OC; o += 4) {
            const float* w0 = w + (size_t)(o + 0) * IC;
            const float* w1 = w + (size_t)(o + 1) * IC;
            const float* w2 = w + (size_t)(o + 2) * IC;
            const float* w3 = w + (size_t)(o + 3) * IC;
            __m256 a0 = bias ? _mm256_set1_ps(bias[o + 0]) : _mm256_setzero_ps();
            __m256 a1 = bias ? _mm256_set1_ps(bias[o + 1]) : _mm256_setzero_ps();
            __m256 a2 = bias ? _mm256_set1_ps(bias[o + 2]) : _mm256_setzero_ps();
            __m256 a3 = bias ? _mm256_set1_ps(bias[o + 3]) : _mm256_setzero_ps();
            for (int k = 0; k < IC; ++k) {
                const __m256 xv = _mm256_load_ps(x_ic8 + (size_t)k * 8);
                a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + k), xv, a1);
                a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(w2 + k), xv, a2);
                a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(w3 + k), xv, a3);
            }
            if (relu) {
                a0 = _mm256_max_ps(a0, vz); a1 = _mm256_max_ps(a1, vz);
                a2 = _mm256_max_ps(a2, vz); a3 = _mm256_max_ps(a3, vz);
            }
            _mm256_store_ps(y_oc8 + (size_t)(o + 0) * 8, a0);
            _mm256_store_ps(y_oc8 + (size_t)(o + 1) * 8, a1);
            _mm256_store_ps(y_oc8 + (size_t)(o + 2) * 8, a2);
            _mm256_store_ps(y_oc8 + (size_t)(o + 3) * 8, a3);
        }
        for (; o < OC; ++o) {
            const float* w0 = w + (size_t)o * IC;
            __m256 a0 = bias ? _mm256_set1_ps(bias[o]) : _mm256_setzero_ps();
            for (int k = 0; k < IC; ++k) a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w0 + k), _mm256_load_ps(x_ic8 + (size_t)k * 8), a0);
            if (relu) a0 = _mm256_max_ps(a0, vz);
            _mm256_store_ps(y_oc8 + (size_t)o * 8, a0);
        }
    }

    static inline void stft_kx8(const float* __restrict__ stft_w, const float* __restrict__ seg_256x8, float* __restrict__ dst_129x8) {
        const float* wr_base = stft_w;
        const float* wi_base = stft_w + 129 * 256;
        int o = 0;
        for (; o + 3 < 129; o += 4) {
            const float *r0 = wr_base + (o + 0) * 256, *r1 = wr_base + (o + 1) * 256, *r2 = wr_base + (o + 2) * 256, *r3 = wr_base + (o + 3) * 256;
            const float *i0 = wi_base + (o + 0) * 256, *i1 = wi_base + (o + 1) * 256, *i2 = wi_base + (o + 2) * 256, *i3 = wi_base + (o + 3) * 256;
            __m256 ar0 = _mm256_setzero_ps(), ar1 = _mm256_setzero_ps(), ar2 = _mm256_setzero_ps(), ar3 = _mm256_setzero_ps();
            __m256 ai0 = _mm256_setzero_ps(), ai1 = _mm256_setzero_ps(), ai2 = _mm256_setzero_ps(), ai3 = _mm256_setzero_ps();
            for (int k = 0; k < 256; ++k) {
                const __m256 xv = _mm256_load_ps(seg_256x8 + k * 8);
                ar0 = _mm256_fmadd_ps(_mm256_broadcast_ss(r0 + k), xv, ar0);
                ar1 = _mm256_fmadd_ps(_mm256_broadcast_ss(r1 + k), xv, ar1);
                ar2 = _mm256_fmadd_ps(_mm256_broadcast_ss(r2 + k), xv, ar2);
                ar3 = _mm256_fmadd_ps(_mm256_broadcast_ss(r3 + k), xv, ar3);
                ai0 = _mm256_fmadd_ps(_mm256_broadcast_ss(i0 + k), xv, ai0);
                ai1 = _mm256_fmadd_ps(_mm256_broadcast_ss(i1 + k), xv, ai1);
                ai2 = _mm256_fmadd_ps(_mm256_broadcast_ss(i2 + k), xv, ai2);
                ai3 = _mm256_fmadd_ps(_mm256_broadcast_ss(i3 + k), xv, ai3);
            }
            _mm256_store_ps(dst_129x8 + (o + 0) * 8, _mm256_sqrt_ps(_mm256_fmadd_ps(ar0, ar0, _mm256_mul_ps(ai0, ai0))));
            _mm256_store_ps(dst_129x8 + (o + 1) * 8, _mm256_sqrt_ps(_mm256_fmadd_ps(ar1, ar1, _mm256_mul_ps(ai1, ai1))));
            _mm256_store_ps(dst_129x8 + (o + 2) * 8, _mm256_sqrt_ps(_mm256_fmadd_ps(ar2, ar2, _mm256_mul_ps(ai2, ai2))));
            _mm256_store_ps(dst_129x8 + (o + 3) * 8, _mm256_sqrt_ps(_mm256_fmadd_ps(ar3, ar3, _mm256_mul_ps(ai3, ai3))));
        }
        for (; o < 129; ++o) {
            const float *r0 = wr_base + o * 256, *i0 = wi_base + o * 256;
            __m256 ar = _mm256_setzero_ps(), ai = _mm256_setzero_ps();
            for (int k = 0; k < 256; ++k) {
                const __m256 xv = _mm256_load_ps(seg_256x8 + k * 8);
                ar = _mm256_fmadd_ps(_mm256_broadcast_ss(r0 + k), xv, ar);
                ai = _mm256_fmadd_ps(_mm256_broadcast_ss(i0 + k), xv, ai);
            }
            _mm256_store_ps(dst_129x8 + o * 8, _mm256_sqrt_ps(_mm256_fmadd_ps(ar, ar, _mm256_mul_ps(ai, ai))));
        }
    }
#endif

    static inline float fast_sig(float x) { return 1.0f / (1.0f + std::exp(-x)); }

    std::vector<float> detect_probs(const float* samples, int n_samples) const {
        const int n_chunks = (n_samples + n_window - 1) / n_window;
        std::vector<float> probs(n_chunks, 0.0f);

        auto eval_chunk_block = [&](int g0, int cnt, float* ih_out) {
#if defined(__AVX2__) && defined(__FMA__)
            const int n8 = (cnt / 8) * 8;
            for (int cg = 0; cg < n8; cg += 8) {
                alignas(32) float padded8[640 * 8];
                alignas(32) float b0[6 * 129 * 8];
                alignas(32) float b1[6 * 128 * 8];
                alignas(32) float b2[4 * 64 * 8];
                alignas(32) float b3[3 * 64 * 8];
                alignas(32) float feat[128 * 8];
                alignas(32) float ih8[512 * 8];
                std::memset(b0, 0, sizeof(b0));
                std::memset(b1, 0, sizeof(b1));
                std::memset(b2, 0, sizeof(b2));
                std::memset(b3, 0, sizeof(b3));
                const int base = g0 + cg;
                for (int u = 0; u < 512; ++u) {
                    float* dst = &padded8[(64 + u) * 8];
                    for (int l = 0; l < 8; ++l) {
                        const int pos = (base + l) * n_window + u;
                        dst[l] = (pos < n_samples) ? samples[pos] : 0.0f;
                    }
                }
                for (int i = 0; i < 64; ++i) {
                    _mm256_store_ps(&padded8[i * 8], _mm256_load_ps(&padded8[(64 + 64 - i) * 8]));
                    _mm256_store_ps(&padded8[(576 + i) * 8], _mm256_load_ps(&padded8[(64 + 510 - i) * 8]));
                }
                for (int t = 0; t < 4; ++t) stft_kx8(stft_w.data(), padded8 + t * 128 * 8, b0 + (t + 1) * 129 * 8);
                for (int t = 0; t < 4; ++t) matvec_kx8(enc_w[0].data(), 128, 3 * 129, b0 + t * 129 * 8, enc_b[0].data(), b1 + (t + 1) * 128 * 8, true);
                for (int t = 0; t < 2; ++t) matvec_kx8(enc_w[1].data(), 64, 3 * 128, b1 + (t * 2) * 128 * 8, enc_b[1].data(), b2 + (t + 1) * 64 * 8, true);
                matvec_kx8(enc_w[2].data(), 64, 3 * 64, b2, enc_b[2].data(), b3 + 64 * 8, true);
                matvec_kx8(enc_w[3].data(), 128, 3 * 64, b3, enc_b[3].data(), feat, true);
                matvec_kx8(ih_w.data(), 512, 128, feat, lstm_b.data(), ih8, false);
                for (int l = 0; l < 8; ++l) {
                    float* dst = ih_out + (size_t)(cg + l) * 512;
                    for (int r = 0; r < 512; ++r) dst[r] = ih8[r * 8 + l];
                }
            }
            const int ci_start = n8;
#else
            const int ci_start = 0;
#endif
            for (int ci = ci_start; ci < cnt; ++ci) {
                const int gidx = g0 + ci, a = gidx * n_window;
                const int avail = std::min(n_window, n_samples - a);
                float frame[512] = {0.0f};
                if (avail > 0) std::memcpy(frame, samples + a, (size_t)avail * sizeof(float));
                float padded[640];
                for (int i = 0; i < 64; ++i) padded[i] = frame[64 - i];
                std::memcpy(padded + 64, frame, 512 * sizeof(float));
                for (int i = 0; i < 64; ++i) padded[576 + i] = frame[510 - i];

                float b0[6 * 129] = {0.0f};
                for (int t = 0; t < 4; ++t) {
                    const float* seg = padded + t * 128;
                    float* dst = b0 + (t + 1) * 129;
                    for (int k = 0; k < 129; ++k) {
                        const float re = dot_f32(stft_w.data() + k * 256, seg, 256);
                        const float im = dot_f32(stft_w.data() + (129 + k) * 256, seg, 256);
                        dst[k] = std::sqrt(re * re + im * im);
                    }
                }
                float b1[6 * 128] = {0.0f};
                for (int t = 0; t < 4; ++t) {
                    const float* inp = b0 + t * 129; float* out = b1 + (t + 1) * 128;
                    for (int o = 0; o < 128; ++o) {
                        float v = dot_f32(enc_w[0].data() + o * (3 * 129), inp, 3 * 129) + enc_b[0][o];
                        out[o] = v > 0.0f ? v : 0.0f;
                    }
                }
                float b2[4 * 64] = {0.0f};
                for (int t = 0; t < 2; ++t) {
                    const float* inp = b1 + (t * 2) * 128; float* out = b2 + (t + 1) * 64;
                    for (int o = 0; o < 64; ++o) {
                        float v = dot_f32(enc_w[1].data() + o * (3 * 128), inp, 3 * 128) + enc_b[1][o];
                        out[o] = v > 0.0f ? v : 0.0f;
                    }
                }
                float b3[3 * 64] = {0.0f};
                for (int o = 0; o < 64; ++o) {
                    float v = dot_f32(enc_w[2].data() + o * (3 * 64), b2, 3 * 64) + enc_b[2][o];
                    b3[64 + o] = v > 0.0f ? v : 0.0f;
                }
                float feat[128];
                for (int o = 0; o < 128; ++o) {
                    float v = dot_f32(enc_w[3].data() + o * (3 * 64), b3, 3 * 64) + enc_b[3][o];
                    feat[o] = v > 0.0f ? v : 0.0f;
                }
                matvec_512x128_add(ih_w.data(), feat, lstm_b.data(), ih_out + (size_t)ci * 512);
            }
        };

        auto step_lstm_block = [&](int g0, int write_from, int cnt, const float* ih_in, float* h_state, float* c_state) {
            alignas(32) float gate[512], relu_h[128];
            for (int ci = 0; ci < cnt; ++ci) {
                matvec_512x128_add(hh_w.data(), h_state, ih_in + (size_t)ci * 512, gate);
#if defined(__AVX2__) && defined(__FMA__)
                __m256 vzero = _mm256_setzero_ps();
                for (int j = 0; j < 128; j += 8) {
                    __m256 i_g = sig256_fast(_mm256_loadu_ps(gate + j));
                    __m256 f_g = sig256_fast(_mm256_loadu_ps(gate + 128 + j));
                    __m256 g_g = tanh256_fast(_mm256_loadu_ps(gate + 256 + j));
                    __m256 o_g = sig256_fast(_mm256_loadu_ps(gate + 384 + j));
                    __m256 c_n = _mm256_fmadd_ps(f_g, _mm256_loadu_ps(c_state + j), _mm256_mul_ps(i_g, g_g));
                    __m256 h_n = _mm256_mul_ps(o_g, tanh256_fast(c_n));
                    _mm256_storeu_ps(c_state + j, c_n);
                    _mm256_storeu_ps(h_state + j, h_n);
                    _mm256_storeu_ps(relu_h + j, _mm256_max_ps(h_n, vzero));
                }
#else
                for (int j = 0; j < 128; ++j) {
                    float i_g = fast_sig(gate[j]), f_g = fast_sig(gate[128 + j]);
                    float g_g = std::tanh(gate[256 + j]), o_g = fast_sig(gate[384 + j]);
                    float c_n = f_g * c_state[j] + i_g * g_g, h_n = o_g * std::tanh(c_n);
                    c_state[j] = c_n; h_state[j] = h_n; relu_h[j] = h_n > 0.0f ? h_n : 0.0f;
                }
#endif
                if (g0 + ci >= write_from) probs[g0 + ci] = fast_sig(dot_f32(fin_w.data(), relu_h, 128) + fin_b);
            }
        };

        if (n_chunks >= 4096) {
            const int NS = 8, WARMUP = 128, BLK = 64;
            #pragma omp parallel for schedule(static, 1)
            for (int s = 0; s < NS; ++s) {
                const int s_beg = (int)(((int64_t)s * n_chunks) / NS);
                const int s_end = (int)(((int64_t)(s + 1) * n_chunks) / NS);
                const int w_beg = std::max(0, s_beg - WARMUP);
                alignas(32) float h_st[128] = {0.0f}, c_st[128] = {0.0f};
                std::vector<float> ih_blk(BLK * 512);
                for (int c0 = w_beg; c0 < s_end; c0 += BLK) {
                    const int cnt = std::min(BLK, s_end - c0);
                    eval_chunk_block(c0, cnt, ih_blk.data());
                    step_lstm_block(c0, s_beg, cnt, ih_blk.data(), h_st, c_st);
                }
            }
        } else {
            const int BLK = 256;
            std::vector<float> ih_buf((size_t)std::min(n_chunks, BLK) * 512);
            float h_state[128] = {0.0f}, c_state[128] = {0.0f};
            for (int c0 = 0; c0 < n_chunks; c0 += BLK) {
                const int cnt = std::min(BLK, n_chunks - c0);
                eval_chunk_block(c0, cnt, ih_buf.data());
                step_lstm_block(c0, c0, cnt, ih_buf.data(), h_state, c_state);
            }
        }
        return probs;
    }

    static std::vector<VegaVadSegment> segments_from_probs(const std::vector<float>& probs, int n_window, const VegaVadParams& p = {}) {
        const int n_probs = (int)probs.size(), sr = 16000;
        const int min_sil_samples = sr * p.min_silence_duration_ms / 1000;
        const int min_sp_samples = sr * p.min_speech_duration_ms / 1000;
        const int pad_samples = sr * p.speech_pad_ms / 1000;
        const int audio_len = n_probs * n_window;
        int max_sp_samples = (p.max_speech_duration_s > 100000.0f) ? (1 << 29) :
            (int)std::max<int64_t>(1, (int64_t)sr * (int64_t)p.max_speech_duration_s - n_window - 2 * pad_samples);
        const int min_sil_max_sp = sr * 98 / 1000;
        const float neg_thr = std::max(0.01f, p.threshold - 0.15f);

        struct Sp { int s, e; };
        std::vector<Sp> sp;
        bool in_sp = false, has_cur = false;
        int tmp_end = 0, prev_end = 0, next_start = 0, cur_s = 0;

        for (int i = 0; i < n_probs; ++i) {
            float pr = probs[i]; int cs = n_window * i;
            if (pr >= p.threshold && tmp_end) { tmp_end = 0; if (next_start < prev_end) next_start = cs; }
            if (pr >= p.threshold && !in_sp) { in_sp = true; cur_s = cs; has_cur = true; continue; }
            if (in_sp && (cs - cur_s) > max_sp_samples) {
                if (prev_end) {
                    sp.push_back({cur_s, prev_end}); has_cur = true;
                    if (next_start < prev_end) { in_sp = false; has_cur = false; } else cur_s = next_start;
                    prev_end = next_start = tmp_end = 0;
                } else {
                    sp.push_back({cur_s, cs}); prev_end = next_start = tmp_end = 0; in_sp = false; has_cur = false; continue;
                }
            }
            if (pr < neg_thr && in_sp) {
                if (!tmp_end) tmp_end = cs;
                if ((cs - tmp_end) > min_sil_max_sp) prev_end = tmp_end;
                if ((cs - tmp_end) < min_sil_samples) continue;
                if ((tmp_end - cur_s) > min_sp_samples) sp.push_back({cur_s, tmp_end});
                prev_end = next_start = tmp_end = 0; in_sp = false; has_cur = false;
            }
        }
        if (has_cur && (audio_len - cur_s) > min_sp_samples) sp.push_back({cur_s, audio_len});
        if (sp.size() > 1 && p.max_gap_ms > 0) {
            const int max_gap = sr * p.max_gap_ms / 1000;
            for (int i = 0; i < (int)sp.size() - 1; ++i) {
                if (sp[i + 1].s - sp[i].e < max_gap) { sp[i].e = sp[i + 1].e; sp.erase(sp.begin() + i + 1); --i; }
            }
        }
        for (int i = 0; i < (int)sp.size(); ++i) {
            if (sp[i].e - sp[i].s < min_sp_samples) { sp.erase(sp.begin() + i); --i; }
        }
        std::vector<VegaVadSegment> out(sp.size());
        auto to_cs = [](int samps) -> int64_t { return (int64_t)((samps / 16000.0) * 100.0 + 0.5); };
        for (int i = 0; i < (int)sp.size(); ++i) {
            if (i == 0) sp[i].s = std::max(0, sp[i].s - pad_samples);
            if (i < (int)sp.size() - 1) {
                int sil = sp[i + 1].s - sp[i].e;
                if (sil < 2 * pad_samples) { sp[i].e += sil / 2; sp[i + 1].s = std::max(0, sp[i + 1].s - sil / 2); }
                else { sp[i].e = std::min(audio_len, sp[i].e + pad_samples); sp[i + 1].s = std::max(0, sp[i + 1].s - pad_samples); }
            } else sp[i].e = std::min(audio_len, sp[i].e + pad_samples);
            out[i] = {to_cs(sp[i].s), to_cs(sp[i].e)};
        }
        return out;
    }
};
