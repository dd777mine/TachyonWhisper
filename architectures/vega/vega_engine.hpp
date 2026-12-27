// [Wispher-Custom] Общий движок сквозного конвейера Vega 8 (gfx90c):
// используется и в автономном CLI (vega_pipeline.cpp), и в библиотеке libwhisper_vega (vega_backend.cpp).
#pragma once

#ifndef NO_MAIN
#define NO_MAIN
#endif
#ifndef SWZ_GM
#define SWZ_GM 8
#endif
#ifndef CONTIG_KV
#define CONTIG_KV
#endif
#ifndef CROSS_F16_DOT
#define CROSS_F16_DOT
#endif

#include "gemm_w4a16_b.cpp"
#include "enc_ln_fwht.cpp"
#include "enc_attn.cpp"
#include "enc_frontend.cpp"
#include "dec_kernels.cpp"
#include "mel_fft_hip.cpp"
#include "vad_silero_cpu.hpp"
#include "vega_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#define VEGA_CK(x) do { \
    hipError_t _ve = (x); \
    if (_ve != hipSuccess) { \
        std::fprintf(stderr, "[Wispher-Custom] HIP ошибка %s (строка %d)\n", hipGetErrorString(_ve), __LINE__); \
        return false; \
    } \
} while (0)
#define VEGA_CK_K() VEGA_CK(hipGetLastError())

// Флаги состояния слота для правил таймкодов (идентично WGS_TS_* в ggml-cuda.h)
#define VGS_TS_LAST       1
#define VGS_TS_PENULT     2
#define VGS_TS_INITIAL    4
#define VGS_TS_HAS        8
#define VGS_TS_NOEOT     16
#define VGS_TS_LANG_DET  32
#define VGS_TS_IDX_MASK  0xFFFF
#define VGS_TS_TEMP_SHIFT 24
#define VGS_TS_TEMP_STEP 0.2f
#define VGS_TS_SEED_SHIFT 28

struct GemmNodeV { uint32_t *W = nullptr, *S = nullptr, *W8 = nullptr, *S8 = nullptr; float* b = nullptr; int N = 0, K = 0, K8 = 0; };

static inline void vega_free_gemm(GemmNodeV& g) {
    if (g.W)  { (void)hipFree(g.W);  g.W  = nullptr; }
    if (g.S)  { (void)hipFree(g.S);  g.S  = nullptr; }
    if (g.W8) { (void)hipFree(g.W8); g.W8 = nullptr; }
    if (g.S8) { (void)hipFree(g.S8); g.S8 = nullptr; }
    if (g.b)  { (void)hipFree(g.b);  g.b  = nullptr; }
}

static inline bool vega_rd_arr(FILE* f, std::vector<char>& dst) {
    uint64_t sz = 0;
    if (std::fread(&sz, 8, 1, f) != 1) { std::fprintf(stderr, "[Wispher-Custom] ошибка чтения массива блоба\n"); return false; }
    dst.resize((size_t)sz);
    if (sz && std::fread(dst.data(), 1, (size_t)sz, f) != sz) { std::fprintf(stderr, "[Wispher-Custom] ошибка чтения тела блоба\n"); return false; }
    return true;
}

template <typename T>
static inline bool vega_gpu_up(const std::vector<char>& buf, T*& out, size_t extra = 0) {
    out = nullptr;
    VEGA_CK(hipMalloc(&out, std::max<size_t>(1, buf.size() + extra)));
    if (extra) VEGA_CK(hipMemset((char*)out + buf.size(), 0, extra));
    if (!buf.empty()) VEGA_CK(hipMemcpy(out, buf.data(), buf.size(), hipMemcpyHostToDevice));
    return true;
}

static inline bool vega_rd_gemm(FILE* f, GemmNodeV& g, int N, int K, int K8 = 0) {
    g.N = N; g.K = K; g.K8 = K8;
    std::vector<char> w, s, w8, s8, b;
    if (!vega_rd_arr(f, w) || !vega_rd_arr(f, s)) return false;
    if (K8 > 0 && (!vega_rd_arr(f, w8) || !vega_rd_arr(f, s8))) return false;
    if (!vega_rd_arr(f, b)) return false;
    if (!vega_gpu_up<uint32_t>(w, g.W, 16384)) return false;
    if (!vega_gpu_up<uint32_t>(s, g.S, 4096))  return false;
    if (K8 > 0) {
        if (!vega_gpu_up<uint32_t>(w8, g.W8, 16384)) return false;
        if (!vega_gpu_up<uint32_t>(s8, g.S8, 4096))  return false;
    }
    if (!vega_gpu_up<float>(b, g.b)) return false;
    return true;
}

static inline std::string vega_read_sclk_mhz() {
    for (int card = 0; card < 4; ++card) {
        char path[128];
        std::snprintf(path, sizeof(path), "/sys/class/drm/card%d/device/pp_dpm_sclk", card);
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        char line[128];
        std::string active;
        while (std::fgets(line, sizeof(line), f)) {
            if (std::strchr(line, '*')) {
                active = line;
                while (!active.empty() && (active.back() == '\n' || active.back() == '\r')) active.pop_back();
            }
        }
        std::fclose(f);
        if (!active.empty()) return active;
    }
    return "n/a";
}

struct WhisperMeta {
    int n_mel = 128, n_fft = 201, n_vocab = 51866, num_lang = 100;
    int token_eot = 50257, token_sot = 50258, token_ru = 50263;
    int token_translate = 50359, token_transcribe = 50360;
    int token_solm = 50361, token_prev = 50362, token_nosp = 50363, token_not = 50364, token_beg = 50365;
    int token_blank = 220;
    std::vector<float> filters;
    std::vector<std::string> id_to_tok;
    std::vector<uint8_t> base_suppressed;
    std::vector<uint8_t> nst_suppressed;

    void rebuild_suppressed(const uint8_t* extra_nst = nullptr) {
        base_suppressed.assign(n_vocab, 0);
        auto set_s = [&](int t) { if (t >= 0 && t < n_vocab) base_suppressed[t] = 1; };
        set_s(token_not); set_s(token_sot); set_s(token_nosp); set_s(token_solm);
        set_s(token_translate); set_s(token_transcribe); set_s(token_prev);
        for (int i = 0; i < num_lang; ++i) set_s(token_sot + 1 + i);
        nst_suppressed = base_suppressed;
        if (extra_nst) {
            for (int i = 0; i < n_vocab; ++i) if (extra_nst[i]) nst_suppressed[i] = 1;
        }
    }

    bool load_from_desc(const VegaInitDesc& d) {
        if (!d.filters || !d.id_to_tok || d.n_vocab <= 0) return false;
        n_mel = d.n_mel; n_fft = d.n_fft; n_vocab = d.n_vocab; num_lang = d.num_lang;
        token_eot = d.token_eot; token_sot = d.token_sot; token_ru = d.token_sot + 1 + 4;
        token_translate = d.token_translate; token_transcribe = d.token_transcribe;
        token_solm = d.token_solm; token_prev = d.token_prev; token_nosp = d.token_nosp;
        token_not = d.token_not; token_beg = d.token_beg; token_blank = d.token_blank;
        filters.assign(d.filters, d.filters + (size_t)n_mel * n_fft);
        id_to_tok.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) id_to_tok[i] = d.id_to_tok[i] ? d.id_to_tok[i] : "";
        rebuild_suppressed(d.suppress_nst);
        return true;
    }

    bool load_from_ggml(const char* path) {
        FILE* f = std::fopen(path, "rb");
        if (!f) return false;
        uint32_t magic = 0;
        int32_t hp[11] = {};
        if (std::fread(&magic, 4, 1, f) != 1 || magic != 0x67676d6cu || std::fread(hp, 4, 11, f) != 11) {
            std::fclose(f); return false;
        }
        n_vocab = hp[0];
        if (std::fread(&n_mel, 4, 1, f) != 1 || std::fread(&n_fft, 4, 1, f) != 1) { std::fclose(f); return false; }
        filters.resize((size_t)n_mel * n_fft);
        if (std::fread(filters.data(), 4, filters.size(), f) != filters.size()) { std::fclose(f); return false; }
        int32_t nv = 0;
        if (std::fread(&nv, 4, 1, f) != 1) { std::fclose(f); return false; }
        id_to_tok.resize(n_vocab);
        std::unordered_map<std::string, int> tok_to_id;
        tok_to_id.reserve(nv);
        for (int i = 0; i < nv; ++i) {
            uint32_t l = 0;
            if (std::fread(&l, 4, 1, f) != 1) { std::fclose(f); return false; }
            std::string w(l, '\0');
            if (l && std::fread(w.data(), 1, l, f) != l) { std::fclose(f); return false; }
            id_to_tok[i] = w;
            tok_to_id[w] = i;
        }
        std::fclose(f);

        num_lang = (n_vocab - nv - 1501 - 8);
        int dt = num_lang - 98;
        token_eot = nv;
        token_sot = nv + 1;
        token_ru = token_sot + 1 + 4;
        token_translate = 50357 + dt;
        token_transcribe = 50358 + dt;
        token_solm = 50359 + dt;
        token_prev = 50360 + dt;
        token_nosp = 50361 + dt;
        token_not = 50362 + dt;
        token_beg = 50363 + dt;

        auto it_sp = tok_to_id.find(" ");
        token_blank = (it_sp != tok_to_id.end()) ? it_sp->second : 220;
        rebuild_suppressed(nullptr);
        return true;
    }
};

__global__ void pcm16_to_f32_kernel(const int16_t* __restrict__ in, float* __restrict__ out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (float)in[i] * (1.0f / 32768.0f);
}

__global__ void gather_mel_windows_kernel(const float* __restrict__ mel_all, int n_len,
                                          const int* __restrict__ win_offsets, int nwin,
                                          float* __restrict__ out_batch) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)nwin * 128 * 3000;
    if (idx >= total) return;
    const int t = (int)(idx % 3000);
    const size_t r = idx / 3000;
    const int c = (int)(r % 128);
    const int w = (int)(r / 128);
    const int tg = win_offsets[w] + t;
    out_batch[idx] = (tg >= 0 && tg < n_len) ? mel_all[(size_t)c * n_len + tg] : 0.0f;
}

__global__ void vega_move_slot_kernel(__half* __restrict__ dKself, __half* __restrict__ dVself,
                                      size_t layer_stride, int nl, int src_slot, int dst_slot, int n_rows, int S_slot) {
    const int il = blockIdx.y;
    const int h  = blockIdx.x;
    const size_t lbase = (size_t)il * layer_stride;
    const size_t soff = lbase + ((size_t)src_slot * 20 + h) * S_slot * 64;
    const size_t doff = lbase + ((size_t)dst_slot * 20 + h) * S_slot * 64;
    const size_t nel = (size_t)n_rows * 64;
    for (size_t i = threadIdx.x; i < nel; i += blockDim.x) {
        dKself[doff + i] = dKself[soff + i];
        dVself[doff + i] = dVself[soff + i];
    }
}

__device__ __forceinline__ uint32_t vgs_hash(uint32_t seed, int b, int i) {
    uint32_t h = seed ^ (uint32_t)(b * 0x9E3779B9u) ^ (uint32_t)(i * 0x85EBCA6Bu);
    h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
    return h;
}
__device__ __forceinline__ void vgs_red(float& v, int& id, float ov, int oid) {
    if (ov > v || (ov == v && oid < id)) { v = ov; id = oid; }
}

__global__ void __launch_bounds__(512) vega_greedy_sample_rules_kernel(
    const __half* __restrict__ logits, int ld_logits,
    const uint8_t* __restrict__ d_sup,
    const uint8_t* __restrict__ d_fin,
    const int32_t* __restrict__ d_ts,
    int n_vocab, int token_beg, bool suppress_blank, int token_eot, int token_blank,
    int max_initial_tid, int lang_lo, int num_lang, uint32_t seed,
    int* __restrict__ d_out_id, int* __restrict__ d_out_tid)
{
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 63, wid = tid >> 6;
    if (d_fin && d_fin[b]) {
        if (tid == 0) { d_out_id[b] = token_eot; d_out_tid[b] = token_beg; }
        return;
    }
    const bool rules   = (d_ts != nullptr);
    const int  st      = rules ? d_ts[b] : 0;
    const __half* row = logits + (size_t)b * ld_logits;
    __shared__ float s_xv[8], s_tv[8], s_xr[8], s_tr[8], s_sum[8];
    __shared__ int   s_xi[8], s_ti[8];

    if (rules && (st & VGS_TS_LANG_DET)) {
        float lv = -1e30f;
        int   li = lang_lo;
        const int l_hi = min(n_vocab, lang_lo + num_lang);
        for (int i = lang_lo + tid; i < l_hi; i += 512) {
            const float v = __half2float(row[i]);
            if (v > lv || (v == lv && i < li)) { lv = v; li = i; }
        }
        for (int o = 32; o > 0; o >>= 1) vgs_red(lv, li, __shfl_xor(lv, o), __shfl_xor(li, o));
        if (lane == 0) { s_xv[wid] = lv; s_xi[wid] = li; }
        __syncthreads();
        if (tid < 8) {
            lv = s_xv[tid]; li = s_xi[tid];
            for (int o = 4; o > 0; o >>= 1) vgs_red(lv, li, __shfl_xor(lv, o), __shfl_xor(li, o));
            if (tid == 0) { d_out_id[b] = li; d_out_tid[b] = token_beg; }
        }
        return;
    }

    const bool initial = (st & VGS_TS_INITIAL) != 0;
    const bool no_text = rules && (st & VGS_TS_LAST) && !(st & VGS_TS_PENULT);
    const bool no_ts   = rules && (st & VGS_TS_LAST) && (st & VGS_TS_PENULT);
    const int  ts_lo   = token_beg + ((st & VGS_TS_HAS) ? ((st >> 8) & VGS_TS_IDX_MASK) : 0);
    const float temp   = VGS_TS_TEMP_STEP * ((st >> VGS_TS_TEMP_SHIFT) & 15);
    const uint32_t slot_seed = seed ^ ((uint32_t)((st >> VGS_TS_SEED_SHIFT) & 15) * 0x9E3779B9u);
    const int  ts_hi   = (initial && max_initial_tid >= 0) ? min(n_vocab - 1, token_beg + max_initial_tid) : (n_vocab - 1);
    const bool sup_bl  = suppress_blank && initial;
    const bool no_eot  = (st & VGS_TS_NOEOT) != 0;

    float xv = -1e30f, tv = -1e30f, xr = -1e30f, tr = -1e30f;
    int   xi = 0, ti = token_beg;

    #define VGS_UPD(L_VAL, IDX_VAL, M_VAL) do { \
        const float _vgs_l = (L_VAL); const int _vgs_i = (IDX_VAL); const uint8_t _vgs_m = (M_VAL); \
        if (_vgs_m == 0) { \
            float _vgs_n = _vgs_l; \
            if (temp > 0.f) { \
                const float _vgs_u = (vgs_hash(slot_seed, b, _vgs_i) >> 8) * (1.0f / 16777216.0f) + (0.5f / 16777216.0f); \
                _vgs_n = _vgs_l - temp * __logf(-__logf(_vgs_u)); \
            } \
            if (_vgs_i < token_beg) { \
                if (!((no_text && _vgs_i < token_eot) || ((sup_bl || no_eot) && _vgs_i == token_eot) || (sup_bl && _vgs_i == token_blank))) { \
                    xr = fmaxf(xr, _vgs_l); \
                    if (_vgs_n > xv || (_vgs_n == xv && _vgs_i < xi)) { xv = _vgs_n; xi = _vgs_i; } \
                } \
            } else { \
                if (!(no_ts || _vgs_i < ts_lo || _vgs_i > ts_hi)) { \
                    tr = fmaxf(tr, _vgs_l); \
                    if (_vgs_n > tv || (_vgs_n == tv && _vgs_i < ti)) { tv = _vgs_n; ti = _vgs_i; } \
                } \
            } \
        } \
    } while (0)

    const int n2 = n_vocab >> 1;
    const __half2* l2 = reinterpret_cast<const __half2*>(row);
    const uchar2*  s2 = reinterpret_cast<const uchar2*>(d_sup);
    for (int j = tid; j < n2; j += 512) {
        const __half2 v = l2[j];
        const float2 vf = __half22float2(v);
        const uchar2 m = s2 ? s2[j] : make_uchar2(0, 0);
        VGS_UPD(vf.x, 2 * j, m.x);
        VGS_UPD(vf.y, 2 * j + 1, m.y);
    }
    if ((n2 * 2) + tid < n_vocab) {
        const int i = n2 * 2 + tid;
        VGS_UPD(__half2float(row[i]), i, d_sup ? d_sup[i] : 0);
    }
    #undef VGS_UPD

    for (int o = 32; o > 0; o >>= 1) {
        vgs_red(xv, xi, __shfl_xor(xv, o), __shfl_xor(xi, o));
        vgs_red(tv, ti, __shfl_xor(tv, o), __shfl_xor(ti, o));
        xr = fmaxf(xr, __shfl_xor(xr, o));
        tr = fmaxf(tr, __shfl_xor(tr, o));
    }
    if (lane == 0) { s_xv[wid] = xv; s_xi[wid] = xi; s_tv[wid] = tv; s_ti[wid] = ti; s_xr[wid] = xr; s_tr[wid] = tr; }
    __syncthreads();
    if (tid < 8) {
        xv = s_xv[tid]; xi = s_xi[tid]; tv = s_tv[tid]; ti = s_ti[tid]; xr = s_xr[tid]; tr = s_tr[tid];
        for (int o = 4; o > 0; o >>= 1) {
            vgs_red(xv, xi, __shfl_xor(xv, o), __shfl_xor(xi, o));
            vgs_red(tv, ti, __shfl_xor(tv, o), __shfl_xor(ti, o));
            xr = fmaxf(xr, __shfl_xor(xr, o));
            tr = fmaxf(tr, __shfl_xor(tr, o));
        }
        if (tid == 0) { s_xv[0] = xv; s_xi[0] = xi; s_tv[0] = tv; s_ti[0] = ti; s_xr[0] = xr; s_tr[0] = tr; }
    }
    __syncthreads();
    xv = s_xv[0]; xi = s_xi[0]; tv = s_tv[0]; ti = s_ti[0]; xr = s_xr[0]; tr = s_tr[0];

    bool take_ts = false;
    if (rules && tr > -1e29f) {
        float sum = 0.f;
        for (int i = ts_lo + tid; i <= ts_hi; i += 512) {
            if (d_sup && d_sup[i]) continue;
            const float d = __half2float(row[i]) - tr;
            if (d > -16.f) sum += __expf(d);
        }
        for (int o = 32; o > 0; o >>= 1) sum += __shfl_xor(sum, o);
        if (lane == 0) s_sum[wid] = sum;
        __syncthreads();
        if (tid < 8) {
            sum = s_sum[tid];
            for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor(sum, o);
            if (tid == 0) s_sum[0] = sum;
        }
        __syncthreads();
        take_ts = s_sum[0] > 0.f && (__logf(s_sum[0]) + tr > xr);
    }
    if (tid == 0) {
        const int id = (take_ts || tv > xv) ? ti : xi;
        d_out_id[b]  = id;
        d_out_tid[b] = (id >= token_beg) ? id : ti;
    }
}

struct VegaTokDat { int id, tid; };

static inline int vega_ts_state(const std::vector<VegaTokDat>& toks, int token_beg, bool initial) {
    const int n = (int)toks.size();
    int st = initial ? VGS_TS_INITIAL : 0;
    if (n > 0 && toks[n - 1].id >= token_beg) st |= VGS_TS_LAST;
    if (n < 2 || toks[n - 2].id >= token_beg) st |= VGS_TS_PENULT;
    for (int i = n - 1; i >= 0; --i) {
        if (toks[i].id >= token_beg) {
            st |= VGS_TS_HAS | (((toks[i].id - token_beg) & VGS_TS_IDX_MASK) << 8);
            break;
        }
    }
    return st;
}

static inline size_t vega_utf8_incomplete_tail_bytes(const std::string& s) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(s.data());
    size_t i = 0, n = s.size();
    while (i < n) {
        uint8_t c = p[i];
        size_t need = 1;
        if (c < 0x80) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else { i += 1; continue; }
        if (i + need > n) {
            for (size_t k = i + 1; k < n; ++k) if ((p[k] & 0xC0) != 0x80) return 0;
            return n - i;
        }
        i += need;
    }
    return 0;
}

enum VegaScript { VSCR_CYR = 0, VSCR_LAT = 1, VSCR_CJK = 2, VSCR_OTHER = 3 };

static inline int vega_script_of_cp(uint32_t cp) {
    if ((cp >= 0x0400 && cp <= 0x04FF) || (cp >= 0x0500 && cp <= 0x052F)) return VSCR_CYR;
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || (cp >= 0x00C0 && cp <= 0x024F)) return VSCR_LAT;
    if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
        (cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0xAC00 && cp <= 0xD7AF)) return VSCR_CJK;
    if (cp >= 0x0530 && !(cp >= 0x2000 && cp <= 0x206F) && !(cp >= 0x2100 && cp <= 0x218F)) return VSCR_OTHER;
    return -1;
}

static inline bool vega_validate_window_candidate(const std::vector<VegaTokDat>& toks, const WhisperMeta& meta, int temp_lvl,
                                                int& rollback_tok_idx, const char*& reason) {
    rollback_tok_idx = -1;
    reason = nullptr;
    std::string bytes;
    std::vector<int> b2tok;
    bytes.reserve(toks.size() * 4);
    b2tok.reserve(toks.size() * 4);
    for (int i = 0; i < (int)toks.size(); ++i) {
        int id = toks[i].id;
        if (id >= 0 && id < meta.token_eot && id < (int)meta.id_to_tok.size()) {
            const std::string& w = meta.id_to_tok[id];
            bytes.append(w);
            b2tok.insert(b2tok.end(), w.size(), i);
        }
    }
    if (bytes.empty()) return true;

    struct AlphaCp { int scr; int tok_idx; bool non_ascii_lat; };
    std::vector<AlphaCp> alphas;
    alphas.reserve(bytes.size());

    const uint8_t* p = reinterpret_cast<const uint8_t*>(bytes.data());
    const size_t n = bytes.size();
    size_t i = 0;
    while (i < n) {
        uint8_t c = p[i];
        uint32_t cp = 0;
        size_t clen = 0;
        if (c < 0x80) { cp = c; clen = 1; }
        else if ((c & 0xE0) == 0xC0) {
            if (i + 1 >= n || (p[i + 1] & 0xC0) != 0x80) { rollback_tok_idx = b2tok[i]; reason = "bad_utf8"; return false; }
            cp = ((uint32_t)(c & 0x1F) << 6) | (uint32_t)(p[i + 1] & 0x3F);
            if (cp < 0x80) { rollback_tok_idx = b2tok[i]; reason = "bad_utf8"; return false; }
            clen = 2;
        } else if ((c & 0xF0) == 0xE0) {
            if (i + 2 >= n || (p[i + 1] & 0xC0) != 0x80 || (p[i + 2] & 0xC0) != 0x80) { rollback_tok_idx = b2tok[i]; reason = "bad_utf8"; return false; }
            cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(p[i + 1] & 0x3F) << 6) | (uint32_t)(p[i + 2] & 0x3F);
            if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) { rollback_tok_idx = b2tok[i]; reason = "bad_utf8"; return false; }
            clen = 3;
        } else if ((c & 0xF8) == 0xF0) {
            if (i + 3 >= n || (p[i + 1] & 0xC0) != 0x80 || (p[i + 2] & 0xC0) != 0x80 || (p[i + 3] & 0xC0) != 0x80) { rollback_tok_idx = b2tok[i]; reason = "bad_utf8"; return false; }
            cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(p[i + 1] & 0x3F) << 12) | ((uint32_t)(p[i + 2] & 0x3F) << 6) | (uint32_t)(p[i + 3] & 0x3F);
            if (cp < 0x10000 || cp > 0x10FFFF) { rollback_tok_idx = b2tok[i]; reason = "bad_utf8"; return false; }
            clen = 4;
        } else {
            rollback_tok_idx = b2tok[i]; reason = "bad_utf8"; return false;
        }
        int scr = vega_script_of_cp(cp);
        if (scr >= 0) alphas.push_back({scr, b2tok[i], (scr == VSCR_LAT && cp >= 0x00C0)});
        i += clen;
    }

    const int NA = (int)alphas.size();
    if (NA < 16) return true;
    const int P = std::min(std::max(12, NA / 3), 40);
    int pref[4] = {0, 0, 0, 0};
    for (int k = 0; k < P; ++k) pref[alphas[k].scr]++;
    int dom = 0;
    for (int s = 1; s < 4; ++s) if (pref[s] > pref[dom]) dom = s;

    if (pref[VSCR_CJK] == 0 && pref[VSCR_OTHER] == 0) {
        for (int k = P; k < NA; ++k) {
            if (alphas[k].scr == VSCR_CJK || alphas[k].scr == VSCR_OTHER) {
                rollback_tok_idx = alphas[k].tok_idx; reason = "alien_script"; return false;
            }
            if (dom == VSCR_CYR && pref[VSCR_LAT] == 0 && alphas[k].non_ascii_lat) {
                rollback_tok_idx = alphas[k].tok_idx; reason = "diacritic_lat"; return false;
            }
        }
    }
    if (pref[dom] * 100 >= 80 * P && NA - P >= 24) {
        const int W = std::min(28, NA - P);
        const int thr_pct = (temp_lvl > 0) ? 55 : 68;
        for (int s0 = P; s0 + W <= NA; ++s0) {
            int alien = 0;
            for (int k = s0; k < s0 + W; ++k) {
                int sc = alphas[k].scr;
                if (pref[sc] * 100 < 15 * P) alien++;
            }
            if (alien * 100 >= thr_pct * W) {
                rollback_tok_idx = alphas[s0].tok_idx; reason = "script_jump"; return false;
            }
        }
    }
    return true;
}

static inline std::string vega_sanitize_utf8_lossy(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    const uint8_t* p = reinterpret_cast<const uint8_t*>(s.data());
    size_t i = 0, n = s.size();
    while (i < n) {
        uint8_t c = p[i];
        if (c < 0x80) { out.push_back((char)c); i += 1; }
        else if ((c & 0xE0) == 0xC0 && i + 1 < n && (p[i + 1] & 0xC0) == 0x80 && ((((uint32_t)(c & 0x1F) << 6) | (p[i + 1] & 0x3F)) >= 0x80)) {
            out.append(s, i, 2); i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n && (p[i + 1] & 0xC0) == 0x80 && (p[i + 2] & 0xC0) == 0x80) {
            uint32_t cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F);
            if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) out.append(s, i, 3);
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n && (p[i + 1] & 0xC0) == 0x80 && (p[i + 2] & 0xC0) == 0x80 && (p[i + 3] & 0xC0) == 0x80) {
            uint32_t cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(p[i + 1] & 0x3F) << 12) | ((uint32_t)(p[i + 2] & 0x3F) << 6) | (p[i + 3] & 0x3F);
            if (cp >= 0x10000 && cp <= 0x10FFFF) out.append(s, i, 4);
            i += 4;
        } else { i += 1; }
    }
    return out;
}

static inline int vega_snap_cut_utf8(const std::vector<VegaTokDat>& seq, int cut, const WhisperMeta& meta) {
    while (cut > 0) {
        std::string pref;
        for (int i = std::max(0, cut - 4); i < cut; ++i) {
            int id = seq[i].id;
            if (id >= 0 && id < meta.token_eot && id < (int)meta.id_to_tok.size()) pref += meta.id_to_tok[id];
        }
        if (vega_utf8_incomplete_tail_bytes(pref) == 0) break;
        cut--;
    }
    return cut;
}

static inline int vega_tail_loop_cut(const std::vector<VegaTokDat>& seq, int token_beg, int token_eot, int req_l1 = 16) {
    constexpr int TAIL_MAX = 384, L_SHORT = 4, L_MED = 16, L_LONG = 64;
    std::vector<int> tail, pos;
    tail.reserve(TAIL_MAX); pos.reserve(TAIL_MAX);
    for (int i = (int)seq.size() - 1; i >= 0 && (int)tail.size() < TAIL_MAX; --i) {
        if (seq[i].id < token_beg && seq[i].id != token_eot) {
            tail.push_back(seq[i].id);
            pos.push_back(i);
        }
    }
    const int n_tail = (int)tail.size();
    for (int L = 1; L <= L_LONG; ++L) {
        const int req = (L == 1) ? req_l1 : (L <= L_SHORT ? L * 6 : (L <= L_MED ? L * 3 : L * 2));
        if (n_tail < req) continue;
        bool ok = true;
        for (int i = L; i < req; ++i) if (tail[i] != tail[i - L]) { ok = false; break; }
        if (!ok) continue;
        int m = req;
        while (m < n_tail && tail[m] == tail[m - L]) ++m;
        return pos[m - L - 1];
    }
    if (!seq.empty() && seq.back().id > token_beg && n_tail >= 8) {
        int t_end = seq.back().tid - token_beg;
        int t_start = -1;
        for (int i = (int)seq.size() - 2; i >= 0; --i) {
            if (seq[i].id > token_beg) { t_start = seq[i].tid - token_beg; break; }
        }
        if (t_start >= 0 && (t_end - t_start) <= 2) {
            for (int L = 4; L <= L_MED; ++L) {
                if (n_tail < 2 * L) continue;
                bool ok = true;
                for (int i = 0; i < L; ++i) if (tail[i] != tail[i + L]) { ok = false; break; }
                if (ok) return pos[L - 1];
            }
        }
    }
    return -1;
}

struct BinSegMap {
    int64_t p0_cs, p1_cs, p_ov_cs;
    int64_t o0_cs, o1_cs;
};

static inline int64_t map_bin_vad_time(int64_t t_loc_cs, const std::vector<BinSegMap>& bmap) {
    if (bmap.empty()) return t_loc_cs;
    for (size_t i = 0; i < bmap.size(); ++i) {
        const auto& s = bmap[i];
        if (t_loc_cs <= s.p0_cs) {
            if (i == 0) return s.o0_cs;
            const auto& prev = bmap[i - 1];
            int64_t d_prev = std::llabs(t_loc_cs - prev.p_ov_cs);
            int64_t d_curr = std::llabs(s.p0_cs - t_loc_cs);
            return (d_prev <= d_curr) ? prev.o1_cs : s.o0_cs;
        }
        if (t_loc_cs <= s.p1_cs) {
            if (s.p1_cs == s.p0_cs) return s.o0_cs;
            double frac = (double)(t_loc_cs - s.p0_cs) / (double)(s.p1_cs - s.p0_cs);
            return s.o0_cs + (int64_t)std::llround(frac * (double)(s.o1_cs - s.o0_cs));
        }
        if (t_loc_cs <= s.p_ov_cs) return s.o1_cs;
    }
    return bmap.back().o1_cs;
}

static inline std::string fmt_ts(int64_t cs) {
    if (cs < 0) cs = 0;
    int64_t ms = cs * 10;
    int h = (int)(ms / 3600000); ms %= 3600000;
    int m = (int)(ms / 60000); ms %= 60000;
    int s = (int)(ms / 1000); ms %= 1000;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d.%03d", h, m, s, (int)ms);
    return buf;
}

static inline bool load_wav_pcm16(const char* path, std::vector<int16_t>& pcm, int& sr_out) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::printf("[Wispher-Custom] Ошибка WAV: не удалось открыть %s\n", path); return false; }
    char hdr[12];
    if (std::fread(hdr, 1, 12, f) != 12 || std::memcmp(hdr, "RIFF", 4) != 0 || std::memcmp(hdr + 8, "WAVE", 4) != 0) {
        std::printf("[Wispher-Custom] Ошибка WAV: заголовок не RIFF/WAVE\n");
        std::fclose(f); return false;
    }
    uint16_t fmt_tag = 0, ch = 0, bits = 0;
    uint32_t sr = 0;
    bool got_fmt = false, got_data = false;
    while (!std::feof(f)) {
        char id[4]; uint32_t sz = 0;
        if (std::fread(id, 1, 4, f) != 4 || std::fread(&sz, 4, 1, f) != 1) break;
        if (std::memcmp(id, "fmt ", 4) == 0) {
            if (sz < 16) { std::printf("[Wispher-Custom] Ошибка WAV: fmt короче 16 байт\n"); std::fclose(f); return false; }
            std::vector<uint8_t> fb(sz);
            if (std::fread(fb.data(), 1, sz, f) != sz) { std::printf("[Wispher-Custom] Ошибка WAV: обрыв чтения fmt\n"); std::fclose(f); return false; }
            fmt_tag = *(uint16_t*)(fb.data() + 0);
            ch = *(uint16_t*)(fb.data() + 2);
            sr = *(uint32_t*)(fb.data() + 4);
            bits = *(uint16_t*)(fb.data() + 14);
            got_fmt = true;
            if (sz & 1) std::fseek(f, 1, SEEK_CUR);
        } else if (std::memcmp(id, "data", 4) == 0) {
            if (!got_fmt || fmt_tag != 1 || ch != 1 || sr != 16000 || bits != 16) {
                std::printf("[Wispher-Custom] Ошибка WAV: ожидается PCM mono 16kHz 16-bit (получено fmt=%u ch=%u sr=%u bits=%u)\n",
                            fmt_tag, ch, sr, bits);
                std::fclose(f); return false;
            }
            if (sz < 2) { std::printf("[Wispher-Custom] Ошибка WAV: пустой чанк data\n"); std::fclose(f); return false; }
            pcm.resize(sz / 2);
            if (std::fread(pcm.data(), 2, pcm.size(), f) != pcm.size()) {
                std::printf("[Wispher-Custom] Ошибка WAV: обрыв чтения data\n");
                std::fclose(f); return false;
            }
            sr_out = (int)sr;
            got_data = true;
            break;
        } else {
            if (std::fseek(f, (long)(sz + (sz & 1)), SEEK_CUR) != 0) break;
        }
    }
    std::fclose(f);
    if (!got_data || pcm.empty()) { std::printf("[Wispher-Custom] Ошибка WAV: отсутствует аудиоданные\n"); return false; }
    return true;
}

struct VegaEngine {
    bool initialized = false;
    WhisperMeta meta;
    VegaSileroVad vad;
    bool vad_loaded = false;
    std::string loaded_vad_path;

    // Размеры модели
    int enc_nl = 32, D = 1280, N1 = 5120, K4 = 4864, K8 = 256, K2 = 5120;
    int dec_nl = 4, dec_D = 1280, F = 5120, V = 51866, Vp = 51968, nctx = 448;
    static constexpr int MAX_EWIN = 2, Mwin = 1536, L = 1500, RING_CAP = 72, S_cpad = 1536, B_MAX = 64, S_self = 512;

    // Веса на GPU
    __half *dW1 = nullptr, *dTE = nullptr;
    float *db1 = nullptr, *dPE_e = nullptr, *dLnW = nullptr, *dLnB = nullptr, *dPE_d = nullptr;
    GemmNodeV conv2;
    struct EncLayer { GemmNodeV qkv, out, fc1, fc2; };
    std::vector<EncLayer> enc_layers;
    struct DecLayer { GemmNodeV qkv, o, cq, co, f1, f2; };
    std::vector<DecLayer> dec_layers;
    GemmNodeV logits_node;
    std::vector<GemmNodeV> xkv;

    // Mel / suppress
    float *d_filt = nullptr, *d_mel_max = nullptr;
    int2 *d_lohi = nullptr;
    uint8_t *d_sup = nullptr, *d_sup_nst = nullptr;

    // Динамически выделяемый GPU пул энкодера + ring + декодера (кэшируется между запросами, освобождается по idle)
    int cap_ewin = 0, cap_ring = 0, cap_b_self = 0, cap_m_dec = 0;
    int *d_win_offs = nullptr;
    float *dMelBatch = nullptr, *dEncOut = nullptr;
    __half *dH1 = nullptr, *dX_e = nullptr, *dQKV_e = nullptr, *dO_e = nullptr, *dKVtmp = nullptr;
    uint32_t *dAc2 = nullptr, *dA1_e = nullptr, *dA2_e = nullptr, *dA3_e = nullptr, *dAenc = nullptr;

    size_t lq_stride = 0, ls_stride = 0, chunk_q_stride = 0, chunk_s_stride = 0, self_layer = 0;
    int8_t *dKcQ = nullptr, *dVcQ = nullptr;
    __half *dKcS = nullptr, *dVcS = nullptr;
    __half *dX_d = nullptr, *dQKV_d = nullptr, *dQc = nullptr, *dO_d = nullptr, *dY_d = nullptr, *dLogits = nullptr, *dKself = nullptr, *dVself = nullptr;
    uint32_t *dA1_d = nullptr, *dA3_d = nullptr;
    int *dTok = nullptr, *dPos = nullptr, *dCslot = nullptr, *dChunk = nullptr, *dTs = nullptr, *dOutId = nullptr, *dOutTid = nullptr, *d_ring_L = nullptr;
    uint8_t *dFin = nullptr;
    int *h_out_id = nullptr, *h_out_tid = nullptr;
    hipEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr, ev4 = nullptr;

    // Переиспользуемый пул входных/мел буферов (растёт под запрос, кэшируется, освобождается по idle)
    int16_t *d_pcm16_pool = nullptr;
    size_t cap_pcm16 = 0;
    float *d_raw_pool = nullptr;
    size_t cap_raw = 0;
    int *d_seg_pool = nullptr;
    size_t cap_seg3 = 0;
    float *d_mel_pool = nullptr;
    size_t cap_mel_f32 = 0;

    bool ensure_pcm16(size_t n) {
        if (n <= cap_pcm16) return true;
        if (d_pcm16_pool) { (void)hipFree(d_pcm16_pool); d_pcm16_pool = nullptr; cap_pcm16 = 0; }
        size_t alloc_n = std::max(n, (size_t)30 * 16000);
        VEGA_CK(hipMalloc(&d_pcm16_pool, alloc_n * sizeof(int16_t)));
        cap_pcm16 = alloc_n;
        return true;
    }
    bool ensure_raw(size_t n) {
        if (n <= cap_raw) return true;
        if (d_raw_pool) { (void)hipFree(d_raw_pool); d_raw_pool = nullptr; cap_raw = 0; }
        size_t alloc_n = std::max(n, (size_t)30 * 16000);
        VEGA_CK(hipMalloc(&d_raw_pool, alloc_n * sizeof(float)));
        cap_raw = alloc_n;
        return true;
    }
    bool ensure_seg(size_t n3) {
        if (n3 <= cap_seg3) return true;
        if (d_seg_pool) { (void)hipFree(d_seg_pool); d_seg_pool = nullptr; cap_seg3 = 0; }
        size_t alloc_n = std::max(n3, (size_t)256 * 3);
        VEGA_CK(hipMalloc(&d_seg_pool, alloc_n * sizeof(int)));
        cap_seg3 = alloc_n;
        return true;
    }
    bool ensure_mel(size_t n_floats) {
        if (n_floats <= cap_mel_f32) return true;
        if (d_mel_pool) { (void)hipFree(d_mel_pool); d_mel_pool = nullptr; cap_mel_f32 = 0; }
        size_t alloc_n = std::max(n_floats, (size_t)128 * 6000);
        VEGA_CK(hipMalloc(&d_mel_pool, alloc_n * sizeof(float)));
        cap_mel_f32 = alloc_n;
        return true;
    }

    bool has_workspace() const {
        return d_pcm16_pool || d_raw_pool || d_seg_pool || d_mel_pool ||
               cap_ewin > 0 || cap_ring > 0 || cap_b_self > 0 || cap_m_dec > 0;
    }

    void free_enc_workspace() {
        auto hf = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        hf(d_win_offs); hf(dMelBatch); hf(dH1); hf(dAc2); hf(dX_e); hf(dQKV_e); hf(dO_e);
        hf(dA1_e); hf(dA2_e); hf(dA3_e); hf(dEncOut); hf(dAenc); hf(dKVtmp);
        cap_ewin = 0;
    }

    void free_ring_workspace() {
        auto hf = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        hf(dKcQ); hf(dVcQ); hf(dKcS); hf(dVcS); hf(d_ring_L);
        cap_ring = 0;
    }

    void free_dec_workspace() {
        auto hf = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        hf(dX_d); hf(dQKV_d); hf(dQc); hf(dO_d); hf(dY_d); hf(dLogits); hf(dKself); hf(dVself);
        hf(dA1_d); hf(dA3_d); hf(dTok); hf(dPos); hf(dCslot); hf(dChunk); hf(dTs); hf(dFin); hf(dOutId); hf(dOutTid);
        cap_b_self = 0;
        cap_m_dec = 0;
        self_layer = 0;
    }

    void free_workspace() {
        if (initialized) (void)hipDeviceSynchronize();
        auto hf = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        hf(d_pcm16_pool); cap_pcm16 = 0;
        hf(d_raw_pool);   cap_raw = 0;
        hf(d_seg_pool);   cap_seg3 = 0;
        hf(d_mel_pool);   cap_mel_f32 = 0;
        free_enc_workspace();
        free_ring_workspace();
        free_dec_workspace();
    }

    bool ensure_workspace(int req_ewin, int req_ring, int req_b_self) {
        req_ewin = std::max(1, std::min(MAX_EWIN, req_ewin));
        req_ring = std::max(1, std::min(RING_CAP, req_ring));
        req_b_self = std::max(8, std::min(B_MAX, req_b_self));
        int req_m_dec = (req_b_self <= 8) ? 32 : B_MAX;
        if (req_ewin <= cap_ewin && req_ring <= cap_ring && req_b_self <= cap_b_self && req_m_dec <= cap_m_dec) {
            return true;
        }
        auto tw0 = std::chrono::steady_clock::now();
        if (req_ewin > cap_ewin) {
            free_enc_workspace();
            const int Mtot_max = req_ewin * Mwin;
            VEGA_CK(hipMalloc(&d_win_offs, (size_t)MAX_EWIN * sizeof(int)));
            VEGA_CK(hipMalloc(&dMelBatch, (size_t)req_ewin * 128 * 3000 * 4));
            VEGA_CK(hipMalloc(&dH1, (size_t)req_ewin * 3000 * D * 2));
            VEGA_CK(hipMalloc(&dAc2, (size_t)Mtot_max * 3840 * 2 + 1024));
            VEGA_CK(hipMalloc(&dX_e, (size_t)Mtot_max * D * 2));
            VEGA_CK(hipMalloc(&dQKV_e, (size_t)Mtot_max * 3 * D * 2));
            VEGA_CK(hipMalloc(&dO_e, (size_t)Mtot_max * D * 2));
            VEGA_CK(hipMalloc(&dA1_e, (size_t)Mtot_max * D * 2 + 1024));
            VEGA_CK(hipMalloc(&dA2_e, (size_t)Mtot_max * D * 2 + 1024));
            VEGA_CK(hipMalloc(&dA3_e, (size_t)Mtot_max * K2 * 2 + 1024));
            VEGA_CK(hipMalloc(&dEncOut, (size_t)req_ewin * L * D * 4));
            VEGA_CK(hipMalloc(&dAenc, (size_t)req_ewin * (S_cpad / 8) * (D / 2) * 8 * 4 + 1024));
            VEGA_CK(hipMalloc(&dKVtmp, (size_t)req_ewin * S_cpad * 2 * D * 2));
            cap_ewin = req_ewin;
        }
        if (req_ring > cap_ring) {
            free_ring_workspace();
            VEGA_CK(hipMalloc(&dKcQ, (size_t)req_ring * chunk_q_stride));
            VEGA_CK(hipMalloc(&dVcQ, (size_t)req_ring * chunk_q_stride));
            VEGA_CK(hipMalloc(&dKcS, (size_t)req_ring * chunk_s_stride * 2));
            VEGA_CK(hipMalloc(&dVcS, (size_t)req_ring * chunk_s_stride * 2));
            VEGA_CK(hipMalloc(&d_ring_L, (size_t)req_ring * 4));
            cap_ring = req_ring;
        }
        if (req_b_self > cap_b_self || req_m_dec > cap_m_dec) {
            int new_b = std::max(cap_b_self, req_b_self);
            int new_m = std::max(cap_m_dec, req_m_dec);
            free_dec_workspace();
            VEGA_CK(hipMalloc(&dX_d, (size_t)new_m * dec_D * 2));
            VEGA_CK(hipMalloc(&dQKV_d, (size_t)new_m * 3 * dec_D * 2));
            VEGA_CK(hipMalloc(&dQc, (size_t)new_m * dec_D * 2));
            VEGA_CK(hipMalloc(&dO_d, (size_t)new_m * dec_D * 2));
            VEGA_CK(hipMalloc(&dY_d, (size_t)new_m * F * 2));
            VEGA_CK(hipMalloc(&dLogits, (size_t)new_m * Vp * 2));
            VEGA_CK(hipMalloc(&dA1_d, (size_t)new_m * dec_D * 2 + 1024)); VEGA_CK(hipMemset(dA1_d, 0, (size_t)new_m * dec_D * 2 + 1024));
            VEGA_CK(hipMalloc(&dA3_d, (size_t)new_m * F * 2 + 1024)); VEGA_CK(hipMemset(dA3_d, 0, (size_t)new_m * F * 2 + 1024));
            self_layer = (size_t)new_b * 20 * S_self * 64;
            VEGA_CK(hipMalloc(&dKself, (size_t)dec_nl * self_layer * 2));
            VEGA_CK(hipMalloc(&dVself, (size_t)dec_nl * self_layer * 2));
            VEGA_CK(hipMalloc(&dTok, (size_t)new_m * 4)); VEGA_CK(hipMalloc(&dPos, (size_t)new_m * 4));
            VEGA_CK(hipMalloc(&dCslot, (size_t)new_m * 4)); VEGA_CK(hipMalloc(&dChunk, (size_t)new_m * 4));
            VEGA_CK(hipMalloc(&dTs, (size_t)new_m * 4)); VEGA_CK(hipMalloc(&dFin, (size_t)new_m));
            VEGA_CK(hipMalloc(&dOutId, (size_t)new_m * 4)); VEGA_CK(hipMalloc(&dOutTid, (size_t)new_m * 4));
            cap_b_self = new_b;
            cap_m_dec = new_m;
        }
        double alloc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        std::fprintf(stderr, "[Wispher-Custom] Vega workspace alloc: ewin=%d ring=%d b_self=%d m_dec=%d (%.1f мс)\n",
                     cap_ewin, cap_ring, cap_b_self, cap_m_dec, alloc_ms);
        return true;
    }

    bool ensure_vad(const char* vad_path) {
        if (!vad_path || !vad_path[0]) return vad_loaded;
        if (vad_loaded && loaded_vad_path == vad_path) return true;
        if (vad.load(vad_path)) {
            vad_loaded = true;
            loaded_vad_path = vad_path;
            return true;
        }
        return false;
    }

    bool init(const VegaInitDesc& desc, double* out_init_ms = nullptr) {
        if (initialized) return true;
        auto t0 = std::chrono::steady_clock::now();

        if (desc.filters && desc.id_to_tok) {
            if (!meta.load_from_desc(desc)) return false;
        } else if (desc.meta_path && desc.meta_path[0]) {
            if (!meta.load_from_ggml(desc.meta_path)) return false;
        } else {
            return false;
        }

        if (desc.vad_path && desc.vad_path[0]) {
            if (!vad.load(desc.vad_path)) {
                std::fprintf(stderr, "[Wispher-Custom] ошибка чтения VAD %s\n", desc.vad_path);
                return false;
            }
            vad_loaded = true;
            loaded_vad_path = desc.vad_path;
        }

        FILE* fe = std::fopen(desc.enc_path, "rb");
        if (!fe) { std::fprintf(stderr, "[Wispher-Custom] нет VEG2: %s\n", desc.enc_path ? desc.enc_path : "null"); return false; }
        char emagic[4]; uint32_t ehdr[6];
        if (std::fread(emagic, 1, 4, fe) != 4 || std::memcmp(emagic, "VEG2", 4) != 0 || std::fread(ehdr, 4, 6, fe) != 6) {
            std::fclose(fe); std::fprintf(stderr, "[Wispher-Custom] битый VEG2\n"); return false;
        }
        enc_nl = (int)ehdr[0]; D = (int)ehdr[1]; N1 = (int)ehdr[2]; K4 = (int)ehdr[3]; K8 = (int)ehdr[4]; K2 = K4 + K8;
        std::vector<char> bw1, bb1, bpe_e, blnw, blnb;
        if (!vega_rd_arr(fe, bw1) || !vega_rd_arr(fe, bb1) ||
            !vega_gpu_up<__half>(bw1, dW1) || !vega_gpu_up<float>(bb1, db1) ||
            !vega_rd_gemm(fe, conv2, D, 3840) ||
            !vega_rd_arr(fe, bpe_e) || !vega_rd_arr(fe, blnw) || !vega_rd_arr(fe, blnb) ||
            !vega_gpu_up<float>(bpe_e, dPE_e) || !vega_gpu_up<float>(blnw, dLnW) || !vega_gpu_up<float>(blnb, dLnB)) {
            std::fclose(fe); free(); return false;
        }
        enc_layers.resize(enc_nl);
        for (int i = 0; i < enc_nl; ++i) {
            if (!vega_rd_gemm(fe, enc_layers[i].qkv, 3 * D, D) ||
                !vega_rd_gemm(fe, enc_layers[i].out, D, D) ||
                !vega_rd_gemm(fe, enc_layers[i].fc1, N1, D) ||
                !vega_rd_gemm(fe, enc_layers[i].fc2, D, K4, K8)) {
                std::fclose(fe); free(); return false;
            }
        }
        std::fclose(fe);

        FILE* fd = std::fopen(desc.dec_path, "rb");
        if (!fd) { std::fprintf(stderr, "[Wispher-Custom] нет VGD1: %s\n", desc.dec_path ? desc.dec_path : "null"); free(); return false; }
        char dmagic[4]; uint32_t dhdr[6];
        if (std::fread(dmagic, 1, 4, fd) != 4 || std::memcmp(dmagic, "VGD1", 4) != 0 || std::fread(dhdr, 4, 6, fd) != 6) {
            std::fclose(fd); std::fprintf(stderr, "[Wispher-Custom] битый VGD1\n"); free(); return false;
        }
        dec_nl = (int)dhdr[0]; dec_D = (int)dhdr[1]; F = (int)dhdr[2]; V = (int)dhdr[3]; Vp = (int)dhdr[4]; nctx = (int)dhdr[5];
        dec_layers.resize(dec_nl);
        for (int i = 0; i < dec_nl; ++i) {
            if (!vega_rd_gemm(fd, dec_layers[i].qkv, 3 * dec_D, dec_D) ||
                !vega_rd_gemm(fd, dec_layers[i].o,   dec_D, dec_D) ||
                !vega_rd_gemm(fd, dec_layers[i].cq,  dec_D, dec_D) ||
                !vega_rd_gemm(fd, dec_layers[i].co,  dec_D, dec_D) ||
                !vega_rd_gemm(fd, dec_layers[i].f1,  F, dec_D) ||
                !vega_rd_gemm(fd, dec_layers[i].f2,  dec_D, F)) {
                std::fclose(fd); free(); return false;
            }
        }
        if (!vega_rd_gemm(fd, logits_node, Vp, dec_D)) { std::fclose(fd); free(); return false; }
        xkv.resize(dec_nl);
        for (int i = 0; i < dec_nl; ++i) {
            if (!vega_rd_gemm(fd, xkv[i], 2 * dec_D, dec_D)) { std::fclose(fd); free(); return false; }
        }
        std::vector<char> bte, bpe_d;
        if (!vega_rd_arr(fd, bte) || !vega_rd_arr(fd, bpe_d) ||
            !vega_gpu_up<__half>(bte, dTE) || !vega_gpu_up<float>(bpe_d, dPE_d)) {
            std::fclose(fd); free(); return false;
        }
        std::fclose(fd);

        std::vector<float> hann(400);
        for (int j = 0; j < 400; ++j) hann[j] = 0.5f * (1.0f - std::cos(2.0f * (float)M_PI * j / 400.0f));
        VEGA_CK(hipMemcpyToSymbol(HIP_SYMBOL(c_mel_hann), hann.data(), 400 * sizeof(float)));
        VEGA_CK(hipMalloc(&d_filt, meta.filters.size() * sizeof(float)));
        VEGA_CK(hipMemcpy(d_filt, meta.filters.data(), meta.filters.size() * sizeof(float), hipMemcpyHostToDevice));
        VEGA_CK(hipMalloc(&d_lohi, meta.n_mel * sizeof(int2)));
        VEGA_CK(hipMalloc(&d_mel_max, sizeof(float)));
        vega_mel_filter_ranges_kernel<<<(meta.n_mel + 127) / 128, 128>>>(d_filt, meta.n_mel, meta.n_fft, d_lohi);
        VEGA_CK_K();

        VEGA_CK(hipMalloc(&d_sup, meta.base_suppressed.size()));
        VEGA_CK(hipMemcpy(d_sup, meta.base_suppressed.data(), meta.base_suppressed.size(), hipMemcpyHostToDevice));
        VEGA_CK(hipMalloc(&d_sup_nst, meta.nst_suppressed.size()));
        VEGA_CK(hipMemcpy(d_sup_nst, meta.nst_suppressed.data(), meta.nst_suppressed.size(), hipMemcpyHostToDevice));

        lq_stride = (size_t)20 * S_cpad * 64; ls_stride = (size_t)20 * S_cpad;
        chunk_q_stride = (size_t)dec_nl * lq_stride; chunk_s_stride = (size_t)dec_nl * ls_stride;

        VEGA_CK(hipHostMalloc(&h_out_id, B_MAX * 4));
        VEGA_CK(hipHostMalloc(&h_out_tid, B_MAX * 4));
        VEGA_CK(hipEventCreate(&ev0)); VEGA_CK(hipEventCreate(&ev1)); VEGA_CK(hipEventCreate(&ev2));
        VEGA_CK(hipEventCreate(&ev3)); VEGA_CK(hipEventCreate(&ev4));

        // Рабочие GPU-буферы выделяются лениво под размер запроса в run_internal()
        VEGA_CK(hipDeviceSynchronize());
        if (out_init_ms) *out_init_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        initialized = true;
        return true;
    }

    void free() {
        free_workspace();
        auto hf = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        hf(dW1); hf(db1); hf(dPE_e); hf(dLnW); hf(dLnB);
        vega_free_gemm(conv2);
        for (auto& l : enc_layers) { vega_free_gemm(l.qkv); vega_free_gemm(l.out); vega_free_gemm(l.fc1); vega_free_gemm(l.fc2); }
        enc_layers.clear();
        for (auto& l : dec_layers) { vega_free_gemm(l.qkv); vega_free_gemm(l.o); vega_free_gemm(l.cq); vega_free_gemm(l.co); vega_free_gemm(l.f1); vega_free_gemm(l.f2); }
        dec_layers.clear();
        vega_free_gemm(logits_node);
        for (auto& x : xkv) vega_free_gemm(x);
        xkv.clear();
        hf(dTE); hf(dPE_d);
        hf(d_filt); hf(d_lohi); hf(d_mel_max); hf(d_sup); hf(d_sup_nst);
        if (h_out_id)  { (void)hipHostFree(h_out_id);  h_out_id  = nullptr; }
        if (h_out_tid) { (void)hipHostFree(h_out_tid); h_out_tid = nullptr; }
        if (ev0) { (void)hipEventDestroy(ev0); ev0 = nullptr; }
        if (ev1) { (void)hipEventDestroy(ev1); ev1 = nullptr; }
        if (ev2) { (void)hipEventDestroy(ev2); ev2 = nullptr; }
        if (ev3) { (void)hipEventDestroy(ev3); ev3 = nullptr; }
        if (ev4) { (void)hipEventDestroy(ev4); ev4 = nullptr; }
        initialized = false;
    }

    struct RunStats {
        double ms_e2e = 0, ms_vad = 0, ms_mel = 0, ms_enc_conv = 0, ms_enc_lay = 0, ms_enc_ln = 0, ms_w4x1 = 0, ms_dec = 0, ms_h2d = 0, ms_post = 0;
        int n_chunks_vad = 0, n_filt_samples = 0, total_steps = 0, total_toks_out = 0;
        int n_end_eot = 0, n_end_max = 0, n_end_loop = 0, n_loop_retry = 0, n_cand_reject = 0;
        int max_tokens = 384;
        std::vector<int> lang_hist;
        std::string sclk_enc = "n/a", sclk_dec = "n/a";
        double mem_used_mb = 0, mem_tot_mb = 0;
    };

    bool run_internal(const float* samples_f32, const int16_t* pcm16_opt, int n_samples_in,
                      const VegaRunParams& params, VegaRunResult& out, RunStats& st,
                      float ov_s = 0.0f, bool use_bfd = false, int dyn_l = 0, int vad_gap_ms = 0,
                      bool valley_split = false, bool skip_if_vad_empty = true)
    {
        auto t_e2e_0 = std::chrono::steady_clock::now();
        out = VegaRunResult{};
        out.lang_probs.assign(meta.num_lang, 0.0f);
        st = RunStats{};
        st.lang_hist.assign(std::max(1, meta.num_lang), 0);

        if (params.vad_model_path && params.vad_model_path[0]) ensure_vad(params.vad_model_path);

        int s_off = (params.offset_ms > 0) ? std::min(n_samples_in, (int)((int64_t)params.offset_ms * 16)) : 0;
        int n_samples = n_samples_in - s_off;
        if (params.duration_ms > 0) n_samples = std::min(n_samples, (int)((int64_t)params.duration_ms * 16));
        const int64_t offset_cs = (int64_t)s_off / 160;
        if (n_samples < 1600) {
            out.ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_e2e_0).count();
            return true;
        }
        const float* f_ptr = samples_f32 ? (samples_f32 + s_off) : nullptr;
        const int16_t* i16_ptr = pcm16_opt ? (pcm16_opt + s_off) : nullptr;
        std::vector<float> tmp_f32;
        if (!f_ptr && i16_ptr) {
            tmp_f32.resize(n_samples);
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n_samples; ++i) tmp_f32[i] = i16_ptr[i] * (1.0f / 32768.0f);
            f_ptr = tmp_f32.data();
        }
        if (!f_ptr) return false;

        // Стадия 2: Silero VAD (или прямое хронологическое разбиение, если VAD выключен)
        auto tv0 = std::chrono::steady_clock::now();
        std::vector<int> seg3, win_speech_cs, bin_used_samples;
        std::vector<std::vector<BinSegMap>> bin_maps;
        const int win_samples = 30 * 16000;
        std::vector<VegaVadSegment> vsegs;
        if (params.use_vad && vad_loaded) {
            VegaVadParams vpar;
            vpar.threshold = params.vad_threshold;
            vpar.speech_pad_ms = params.vad_pad_ms;
            vpar.min_speech_duration_ms = params.vad_min_speech_ms;
            vpar.min_silence_duration_ms = params.vad_min_sil_ms;
            vpar.max_gap_ms = vad_gap_ms;
            vpar.samples_overlap = ov_s;
            auto probs = vad.detect_probs(f_ptr, n_samples);
            vsegs = VegaSileroVad::segments_from_probs(probs, vad.n_window, vpar);
            if (vsegs.empty() && skip_if_vad_empty) {
                st.ms_vad = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                out.ms_vad = st.ms_vad;
                out.ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_e2e_0).count();
                return true;
            }
        }

        const int overlap_samples = (int)(ov_s * 16000.0f);
        const int silence_samples = (int)(params.vad_sil_sec * 16000.0f);
        auto to_samples = [](int64_t cs) -> int { return (int)((cs / 100.0) * 16000.0 + 0.5); };
        auto to_cs = [](int sm) -> int64_t { return (int64_t)((sm / 16000.0) * 100.0 + 0.5); };
        auto mark_speech = [&](int a, int b) {
            if (b <= a) return;
            const int w1 = (b - 1) / win_samples;
            if ((int)win_speech_cs.size() <= w1) win_speech_cs.resize(w1 + 1, 0);
            for (int w = a / win_samples; w <= w1; ++w) {
                int e = std::min(b - w * win_samples, win_samples);
                win_speech_cs[w] = std::max(win_speech_cs[w], (int)to_cs(e));
            }
        };

        int offset = 0;
        if (!vsegs.empty()) {
            seg3.reserve(vsegs.size() * 3 + 3);
            if (use_bfd) {
                struct SegInfo { int idx, ss, orig_len, slen; int64_t cs0, cs1; };
                std::vector<SegInfo> normals, oversized;
                normals.reserve(vsegs.size());
                for (int i = 0; i < (int)vsegs.size(); ++i) {
                    int ss = std::min(to_samples(vsegs[i].start_cs), n_samples - 1);
                    int se = std::min(to_samples(vsegs[i].end_cs), n_samples - 1);
                    int orig_len = se - ss;
                    if (i + 1 < (int)vsegs.size() && overlap_samples > 0) se = std::min(se + overlap_samples, n_samples - 1);
                    int slen = se - ss;
                    if (slen <= 0) continue;
                    SegInfo info{i, ss, orig_len, slen, vsegs[i].start_cs, vsegs[i].end_cs};
                    if (slen > win_samples) oversized.push_back(info); else normals.push_back(info);
                }
                std::sort(normals.begin(), normals.end(), [](const SegInfo& a, const SegInfo& b) {
                    return (a.slen != b.slen) ? (a.slen > b.slen) : (a.ss < b.ss);
                });
                struct Bin { std::vector<SegInfo> items; int used = 0; };
                std::vector<Bin> bins;
                for (const auto& s : normals) {
                    int best_b = -1, best_rem = win_samples + 1;
                    for (int b = 0; b < (int)bins.size(); ++b) {
                        int need = s.slen + (bins[b].items.empty() ? 0 : silence_samples);
                        int rem = win_samples - (bins[b].used + need);
                        if (rem >= 0 && rem < best_rem) { best_rem = rem; best_b = b; if (rem == 0) break; }
                    }
                    if (best_b < 0) { bins.push_back(Bin{}); best_b = (int)bins.size() - 1; }
                    bins[best_b].used += (bins[best_b].items.empty() ? 0 : silence_samples) + s.slen;
                    bins[best_b].items.push_back(s);
                }
                bin_maps.resize(bins.size() + 8);
                int cur_bin = 0;
                for (auto& bin : bins) {
                    std::sort(bin.items.begin(), bin.items.end(), [](const SegInfo& a, const SegInfo& b) { return a.ss < b.ss; });
                    int pos_in_bin = 0;
                    for (size_t k = 0; k < bin.items.size(); ++k) {
                        if (k > 0) pos_in_bin += silence_samples;
                        const auto& s = bin.items[k];
                        int off = cur_bin * win_samples + pos_in_bin;
                        seg3.push_back(s.ss); seg3.push_back(s.slen); seg3.push_back(off);
                        bin_maps[cur_bin].push_back({to_cs(pos_in_bin), to_cs(pos_in_bin + s.orig_len), to_cs(pos_in_bin + s.slen), s.cs0, s.cs1});
                        mark_speech(off, off + s.slen);
                        pos_in_bin += s.slen;
                    }
                    offset = cur_bin * win_samples + pos_in_bin;
                    cur_bin++;
                }
                if (!oversized.empty()) {
                    std::sort(oversized.begin(), oversized.end(), [](const SegInfo& a, const SegInfo& b) { return a.ss < b.ss; });
                    offset = cur_bin * win_samples;
                    for (size_t k = 0; k < oversized.size(); ++k) {
                        const auto& s = oversized[k];
                        int cur_ss = s.ss, s_end = s.ss + s.slen, s_oend = s.ss + s.orig_len, s_tot = std::max(1, s.orig_len);
                        while (cur_ss < s_end) {
                            int rem_w = win_samples - (offset % win_samples);
                            int chunk_len = std::min(s_end - cur_ss, rem_w);
                            int b = offset / win_samples;
                            if (b >= (int)bin_maps.size()) bin_maps.resize(b + 8);
                            if (b >= (int)bin_used_samples.size()) bin_used_samples.resize(b + 8, 0);
                            int p0 = offset - b * win_samples, oend = std::min(cur_ss + chunk_len, s_oend);
                            int64_t cs_a = s.cs0 + (int64_t)std::llround((double)(cur_ss - s.ss) / s_tot * (double)(s.cs1 - s.cs0));
                            int64_t cs_b = s.cs0 + (int64_t)std::llround((double)(std::max(cur_ss, oend) - s.ss) / s_tot * (double)(s.cs1 - s.cs0));
                            bin_used_samples[b] = std::max(bin_used_samples[b], p0 + chunk_len);
                            bin_maps[b].push_back({to_cs(p0), to_cs(p0 + std::max(0, oend - cur_ss)), to_cs(p0 + chunk_len), cs_a, cs_b});
                            seg3.push_back(cur_ss); seg3.push_back(chunk_len); seg3.push_back(offset);
                            mark_speech(offset, offset + chunk_len);
                            offset += chunk_len; cur_ss += chunk_len;
                        }
                        if (k + 1 < oversized.size()) offset += silence_samples;
                    }
                }
                if (!bins.empty() && oversized.empty()) offset = std::max(offset, ((int)bins.size() - 1) * win_samples + 16400);
            } else {
                for (int i = 0; i < (int)vsegs.size(); ++i) {
                    int ss0 = std::min(to_samples(vsegs[i].start_cs), n_samples - 1);
                    int se0 = std::min(to_samples(vsegs[i].end_cs), n_samples - 1);
                    int orig_tot = std::max(1, se0 - ss0);
                    int se = (i + 1 < (int)vsegs.size() && overlap_samples > 0) ? std::min(se0 + overlap_samples, n_samples - 1) : se0;
                    int ss = ss0;
                    while (ss < se) {
                        int slen = se - ss, used = offset % win_samples, rem = win_samples - used;
                        if (slen > rem) {
                            if (valley_split && rem >= 8000 && slen - rem >= 8000) {
                                int lo = ss + std::max(8000, rem - 24000), hi = ss + rem - 480, best_pos = -1; double best_e = 1e30;
                                for (int p = lo; p <= hi; p += 160) {
                                    double e = 0.0; for (int j = 0; j < 480; ++j) { double v = f_ptr[p + j]; e += v * v; }
                                    if (e < best_e) { best_e = e; best_pos = p + 240; }
                                }
                                if (best_pos > ss + 4000 && se - best_pos > 4000) {
                                    int plen = best_pos - ss, b = offset / win_samples;
                                    if (b >= (int)bin_maps.size()) bin_maps.resize(b + 8);
                                    if (b >= (int)bin_used_samples.size()) bin_used_samples.resize(b + 8, 0);
                                    int p0 = offset - b * win_samples, oend = std::min(best_pos, se0);
                                    int64_t cs_a = vsegs[i].start_cs + (int64_t)std::llround((double)(ss - ss0) / orig_tot * (double)(vsegs[i].end_cs - vsegs[i].start_cs));
                                    int64_t cs_b = vsegs[i].start_cs + (int64_t)std::llround((double)(oend - ss0) / orig_tot * (double)(vsegs[i].end_cs - vsegs[i].start_cs));
                                    bin_used_samples[b] = std::max(bin_used_samples[b], p0 + plen);
                                    bin_maps[b].push_back({to_cs(p0), to_cs(p0 + std::max(0, oend - ss)), to_cs(p0 + plen), cs_a, cs_b});
                                    seg3.push_back(ss); seg3.push_back(plen); seg3.push_back(offset);
                                    mark_speech(offset, offset + plen);
                                    offset += rem; ss = best_pos; continue;
                                }
                            }
                            if (slen <= win_samples && used > 0) { offset += rem; continue; }
                        }
                        int chunk_len = std::min(slen, win_samples - (offset % win_samples));
                        int b = offset / win_samples;
                        if (b >= (int)bin_maps.size()) bin_maps.resize(b + 8);
                        if (b >= (int)bin_used_samples.size()) bin_used_samples.resize(b + 8, 0);
                        int p0 = offset - b * win_samples, seg_end = ss + chunk_len, oend = std::min(seg_end, se0);
                        int64_t cs_a = vsegs[i].start_cs + (int64_t)std::llround((double)(ss - ss0) / orig_tot * (double)(vsegs[i].end_cs - vsegs[i].start_cs));
                        int64_t cs_b = vsegs[i].start_cs + (int64_t)std::llround((double)(std::max(ss, oend) - ss0) / orig_tot * (double)(vsegs[i].end_cs - vsegs[i].start_cs));
                        bin_used_samples[b] = std::max(bin_used_samples[b], p0 + chunk_len);
                        bin_maps[b].push_back({to_cs(p0), to_cs(p0 + std::max(0, oend - ss)), to_cs(p0 + chunk_len), cs_a, cs_b});
                        seg3.push_back(ss); seg3.push_back(chunk_len); seg3.push_back(offset);
                        mark_speech(offset, offset + chunk_len);
                        offset += chunk_len; ss = seg_end;
                    }
                    if (i + 1 < (int)vsegs.size()) offset += silence_samples;
                }
            }
        }
        const int n_filt_samples = vsegs.empty() ? n_samples : offset;
        st.n_filt_samples = n_filt_samples;
        if (vsegs.empty()) seg3 = {0, n_samples, 0};
        const int n_seg = (int)seg3.size() / 3;
        st.ms_vad = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        out.ms_vad = st.ms_vad;

        if (params.abort_cb && params.abort_cb(params.abort_data)) return false;

        // Стадия 3: H2D аудио + GPU Mel (в переиспользуемом пуле)
        auto tm0 = std::chrono::steady_clock::now();
        if (!ensure_raw((size_t)n_samples) || !ensure_seg((size_t)std::max(1, n_seg) * 3)) return false;
        auto th0 = std::chrono::steady_clock::now();
        if (i16_ptr) {
            if (!ensure_pcm16((size_t)n_samples)) return false;
            VEGA_CK(hipMemcpy(d_pcm16_pool, i16_ptr, (size_t)n_samples * sizeof(int16_t), hipMemcpyHostToDevice));
            VEGA_CK(hipMemcpy(d_seg_pool, seg3.data(), seg3.size() * 4, hipMemcpyHostToDevice));
            pcm16_to_f32_kernel<<<(n_samples + 255) / 256, 256>>>(d_pcm16_pool, d_raw_pool, (size_t)n_samples);
            VEGA_CK_K();
        } else {
            VEGA_CK(hipMemcpy(d_raw_pool, f_ptr, (size_t)n_samples * sizeof(float), hipMemcpyHostToDevice));
            VEGA_CK(hipMemcpy(d_seg_pool, seg3.data(), seg3.size() * 4, hipMemcpyHostToDevice));
        }
        st.ms_h2d += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();

        const int n_len_org = std::max(0, 1 + (n_filt_samples + 200 - 400) / 160);
        const int n_len = n_len_org + 3000;
        const int n_chunks = (n_len_org <= 0) ? 0 : ((n_len_org <= 100) ? 1 : (n_len_org - 100) / 3000 + 1);
        st.n_chunks_vad = n_chunks;
        out.n_windows = n_chunks;
        if (n_chunks == 0) {
            out.ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_e2e_0).count();
            return true;
        }
        if (!ensure_mel((size_t)128 * n_len)) return false;
        float init_max = -1e30f;
        VEGA_CK(hipMemcpy(d_mel_max, &init_max, 4, hipMemcpyHostToDevice));
        const int n_groups = (n_len + MELF_F - 1) / MELF_F;
        vega_mel_fft_kernel<<<std::min(n_groups, 16), MELF_T>>>(nullptr, d_raw_pool, d_seg_pool, std::max(1, n_seg), n_filt_samples, d_filt, d_lohi, d_mel_pool, n_len, 128);
        vega_mel_find_max_kernel<<<128, 256>>>(d_mel_pool, (size_t)128 * n_len, d_mel_max);
        vega_mel_norm_kernel<<<((size_t)128 * n_len + 255) / 256, 256>>>(d_mel_pool, (size_t)128 * n_len, d_mel_max);
        VEGA_CK_K();
        VEGA_CK(hipDeviceSynchronize());
        st.ms_mel = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
        out.ms_mel = st.ms_mel;

        if (params.abort_cb && params.abort_cb(params.abort_data)) return false;

        // Стадия 4+5: Непрерывное кодирование в динамическом Ring (<=72) + декодирование B<=64
        const int EWIN_EFF = (dyn_l || n_chunks <= 1 || params.detect_language) ? 1 : MAX_EWIN;
        const int ring_req = params.detect_language ? 1 : ((n_chunks <= 64) ? std::max(1, n_chunks) : RING_CAP);
        const int B_eff = params.detect_language ? 1 : std::min(B_MAX, std::max(1, n_chunks));
        const int bself_req = (B_eff <= 8) ? 8 : (B_eff <= 32 ? 32 : B_MAX);
        if (!ensure_workspace(EWIN_EFF, ring_req, bself_req)) return false;

        const int ring_use = cap_ring;
        std::vector<int> free_ring(ring_use);
        for (int r = 0; r < ring_use; ++r) free_ring[r] = ring_use - 1 - r;
        std::vector<int> chunk_ring(n_chunks, -1);
        std::vector<int> h_ring_L(ring_use, L);
        int next_to_encode = 0, next_to_assign = 0, finished_chunks = 0;

        auto encode_batch = [&](int nwin) -> bool {
            if (nwin <= 0) return true;
            if (params.abort_cb && params.abort_cb(params.abort_data)) return false;
            int offs[MAX_EWIN];
            std::vector<int> rids(nwin);
            int L_b = dyn_l ? 128 : L;
            for (int w = 0; w < nwin; ++w) {
                int c = next_to_encode + w;
                offs[w] = c * 3000;
                rids[w] = free_ring.back();
                free_ring.pop_back();
                chunk_ring[c] = rids[w];
                if (dyn_l) {
                    int bs = (c < (int)bin_used_samples.size() && bin_used_samples[c] > 0)
                             ? bin_used_samples[c] : (vsegs.empty() ? std::min(win_samples, n_samples) : win_samples);
                    int Ta = 1 + std::max(0, bs + 200 - 400) / 160;
                    int Lc = std::min(1500, std::max(128, (Ta + 1) / 2 + 16));
                    L_b = std::max(L_b, Lc);
                }
            }
            const int Mwin_b = dyn_l ? std::min(1536, ((L_b + 127) / 128) * 128) : Mwin;
            const int T_conv1 = dyn_l ? std::min(3000, L_b * 2 + 8) : 3000;
            for (int w = 0; w < nwin; ++w) h_ring_L[rids[w]] = L_b;
            VEGA_CK(hipMemcpyAsync(d_ring_L, h_ring_L.data(), (size_t)ring_use * 4, hipMemcpyHostToDevice));
            next_to_encode += nwin;
            const int Mtot = nwin * Mwin_b;
            VEGA_CK(hipMemcpy(d_win_offs, offs, nwin * 4, hipMemcpyHostToDevice));
            VEGA_CK(hipMemsetAsync(dAc2, 0, (size_t)Mtot * 3840 * 2 + 1024));
            VEGA_CK(hipMemsetAsync(dA1_e, 0, (size_t)Mtot * D * 2 + 1024));
            VEGA_CK(hipMemsetAsync(dA2_e, 0, (size_t)Mtot * D * 2 + 1024));
            VEGA_CK(hipMemsetAsync(dA3_e, 0, (size_t)Mtot * K2 * 2 + 1024));
            VEGA_CK(hipMemsetAsync(dAenc, 0, (size_t)nwin * (Mwin_b / 8) * (D / 2) * 8 * 4 + 1024));

            gather_mel_windows_kernel<<<((size_t)nwin * 128 * 3000 + 255) / 256, 256>>>(d_mel_pool, n_len, d_win_offs, nwin, dMelBatch);
            VEGA_CK(hipEventRecord(ev0));
            conv1_gelu<<<dim3(D / 64, (T_conv1 + 63) / 64, nwin), 256>>>(dMelBatch, dW1, db1, dH1);
            conv2_im2col_fwht_pack<<<Mtot / 8, 512>>>(dH1, dAc2, Mwin_b, L_b);
            gemm_b<<<dim3(D / 256, Mtot / 64), 512>>>(dAc2, conv2.W, conv2.S, dX_e, conv2.b, D, 3840);
            gelu_add_pe<<<(unsigned)(((size_t)Mtot * D + 255) / 256), 256>>>(dX_e, dPE_e, Mwin_b, nwin, L_b);
            VEGA_CK(hipEventRecord(ev1));
            for (int il = 0; il < enc_nl; ++il) {
                ln_fwht_pack<true><<<Mtot / 8, 512>>>(dX_e, dA1_e, Mtot, 1e-5f);
                gemm_b_qkv_contig<<<dim3(3 * D / 256, Mtot / 64), 512>>>(dA1_e, enc_layers[il].qkv.W, enc_layers[il].qkv.S, dQKV_e, enc_layers[il].qkv.b, 3 * D, D, Mwin_b, nwin);
                enc_attn<<<dim3(Mwin_b / 128, 20, nwin), 128>>>(dQKV_e, dO_e, Mwin_b, L_b, 0.125f);
                ln_fwht_pack<false><<<Mtot / 8, 512>>>(dO_e, dA2_e, Mtot, 1e-5f);
                gemm_b_res_nf<<<dim3(D / 256, Mtot / 64), 512>>>(dA2_e, enc_layers[il].out.W, enc_layers[il].out.S, dX_e, enc_layers[il].out.b, D, D);
                ln_fwht_pack<true><<<Mtot / 8, 512>>>(dX_e, dA1_e, Mtot, 1e-5f);
                gemm_b_gelu_fc2pack5<<<dim3(N1 / 256, Mtot / 64), 512>>>(dA1_e, enc_layers[il].fc1.W, enc_layers[il].fc1.S, dA3_e, enc_layers[il].fc1.b, N1, D);
                gemm_b_res_fc2_i8<<<dim3(D / 256, Mtot / 64), 512>>>(dA3_e, enc_layers[il].fc2.W, enc_layers[il].fc2.S, enc_layers[il].fc2.W8, enc_layers[il].fc2.S8, dX_e, enc_layers[il].fc2.b, D, K4, K8);
            }
            VEGA_CK(hipEventRecord(ev2));
            ln_post_f32<<<(nwin * L_b + 7) / 8, 512>>>(dX_e, dLnW, dLnB, dEncOut, Mwin_b, nwin, L_b);
            VEGA_CK(hipEventRecord(ev3));

            const size_t aenc_win_words = (size_t)(Mwin_b / 8) * (D / 2) * 8;
            for (int w = 0; w < nwin; ++w) {
                dec_enc_h256_pack<<<Mwin_b / 8, 512>>>(dEncOut + (size_t)w * L_b * D, dAenc + (size_t)w * aenc_win_words, L_b, Mwin_b);
            }
            for (int il = 0; il < dec_nl; ++il) {
                gemm_b<<<dim3(2 * dec_D / 256, (nwin * Mwin_b) / 64), 512>>>(dAenc, xkv[il].W, xkv[il].S, dKVtmp, xkv[il].b, 2 * dec_D, dec_D);
                for (int w = 0; w < nwin; ++w) {
                    const size_t rq = (size_t)rids[w] * chunk_q_stride, rs = (size_t)rids[w] * chunk_s_stride;
                    dec_cross_kv_quant<<<dim3(L_b, 20), 64>>>(
                        dKVtmp + (size_t)w * Mwin_b * 2 * dec_D, dKcQ + rq + il * lq_stride, dKcS + rs + il * ls_stride,
                        dVcQ + rq + il * lq_stride, dVcS + rs + il * ls_stride, L_b, S_cpad);
                }
            }
            VEGA_CK(hipEventRecord(ev4));
            VEGA_CK_K();
            VEGA_CK(hipEventSynchronize(ev4));
            st.sclk_enc = vega_read_sclk_mhz();
            float a, b, c, d;
            VEGA_CK(hipEventElapsedTime(&a, ev0, ev1)); VEGA_CK(hipEventElapsedTime(&b, ev1, ev2));
            VEGA_CK(hipEventElapsedTime(&c, ev2, ev3)); VEGA_CK(hipEventElapsedTime(&d, ev3, ev4));
            st.ms_enc_conv += a; st.ms_enc_lay += b; st.ms_enc_ln += c; st.ms_w4x1 += d;
            return true;
        };

        struct Slot {
            int chunk_idx = -1, ring_slot = -1, pos = 0, prompt_idx = 0, last_token = 0, win_cs = 3000, temp_lvl = 0, seed_retry = 0;
            int prompt[3] = {0, 0, 0};
            bool in_prompt = true, finished = true, need_lang = false;
            std::vector<VegaTokDat> tokens;
            std::vector<VegaTokDat> greedy_fallback;
        };

        std::vector<Slot> slots(B_eff);
        std::vector<std::vector<VegaTokDat>> all_toks(n_chunks);
        const bool is_auto_lang = (params.forced_lang_idx < 0 || params.detect_language);
        const int forced_idx = (params.forced_lang_idx >= 0 && params.forced_lang_idx < meta.num_lang) ? params.forced_lang_idx : 4;
        const int lang_tok = meta.token_sot + 1 + forced_idx;
        const int task_tok = params.translate ? meta.token_translate : meta.token_transcribe;
        const int base_temp_lvl = std::max(0, std::min(5, (int)std::lround(params.temperature / VGS_TS_TEMP_STEP)));
        const int loop_temp_max = (params.temperature_inc <= 0.0f) ? base_temp_lvl : 5;
        const int max_tokens = 384, max_initial_tid = 50, EOT_GUARD_CS = 200, max_seed_retries = 3;
        const bool has_vad = !vsegs.empty();
        const uint8_t* d_sup_active = params.suppress_nst ? d_sup_nst : d_sup;
        bool captured_chunk0_probs = false;

        if (!is_auto_lang) {
            out.detected_lang_idx = forced_idx;
            if (forced_idx >= 0 && forced_idx < (int)out.lang_probs.size()) out.lang_probs[forced_idx] = 1.0f;
        }

        // Пролог энкодера
        int prolog_target = params.detect_language ? 1 : std::min(B_MAX, n_chunks);
        while (next_to_encode < prolog_target) {
            if (!encode_batch(std::min(EWIN_EFF, prolog_target - next_to_encode))) return false;
        }

        auto assign_slot = [&](int b, int c) {
            slots[b].chunk_idx = c;
            slots[b].ring_slot = chunk_ring[c];
            slots[b].pos = 0;
            slots[b].prompt_idx = 0;
            slots[b].in_prompt = true;
            slots[b].finished = false;
            slots[b].need_lang = is_auto_lang;
            slots[b].prompt[0] = meta.token_sot;
            slots[b].prompt[1] = is_auto_lang ? 0 : lang_tok;
            slots[b].prompt[2] = task_tok;
            slots[b].last_token = slots[b].prompt[0];
            slots[b].temp_lvl = base_temp_lvl;
            slots[b].seed_retry = 0;
            slots[b].win_cs = (c < (int)win_speech_cs.size() && win_speech_cs[c] > 0) ? win_speech_cs[c] : 3000;
            slots[b].tokens.clear();
            slots[b].greedy_fallback.clear();
        };
        auto recycle_slot = [&](int b) {
            int cd = slots[b].chunk_idx;
            if (cd >= 0) {
                if (slots[b].tokens.empty() && !slots[b].greedy_fallback.empty()) {
                    slots[b].tokens = std::move(slots[b].greedy_fallback);
                }
                all_toks[cd] = std::move(slots[b].tokens);
                free_ring.push_back(slots[b].ring_slot);
                finished_chunks++;
            }
            slots[b].chunk_idx = -1; slots[b].ring_slot = -1; slots[b].finished = true;
            slots[b].greedy_fallback.clear();
        };

        std::vector<int> row_tok(B_MAX), row_pos(B_MAX), row_cs(B_MAX), row_cid(B_MAX), row_ts(B_MAX);
        std::vector<uint8_t> row_fin(B_MAX);
        std::vector<int> slot_row(B_eff, -1), slot_take(B_eff, 0);
        std::vector<char> slot_stepped(B_eff, 0);
        uint32_t seed = 0x5EEDu;
        const int max_steps = std::max(1, n_chunks) * 448;
        int dec_step = 0;

        while (finished_chunks < n_chunks && dec_step < max_steps) {
            if (params.abort_cb && params.abort_cb(params.abort_data)) return false;
            if (!params.detect_language) {
                while (next_to_encode < n_chunks && (int)free_ring.size() >= EWIN_EFF && (next_to_encode - next_to_assign) < 8) {
                    if (!encode_batch(std::min(EWIN_EFF, n_chunks - next_to_encode))) return false;
                }
                if (next_to_encode < n_chunks && (n_chunks - next_to_encode) < EWIN_EFF && (int)free_ring.size() >= (n_chunks - next_to_encode) && (next_to_encode - next_to_assign) < 8) {
                    if (!encode_batch(n_chunks - next_to_encode)) return false;
                }
            }

            for (int b = 0; b < B_eff && next_to_assign < next_to_encode; ++b) {
                if (slots[b].finished) assign_slot(b, next_to_assign++);
            }

            int n_act = 0;
            for (int b = 0; b < B_eff; ++b) n_act += !slots[b].finished;
            if (n_act == 0) {
                if (finished_chunks >= n_chunks) break;
                if (!params.detect_language && next_to_encode < n_chunks && !free_ring.empty()) {
                    if (!encode_batch(std::min({EWIN_EFF, n_chunks - next_to_encode, (int)free_ring.size()}))) return false;
                    continue;
                }
                break;
            }
            const int target = std::min(B_eff, std::max(8, (n_act + 7) & ~7));
            int lo = 0;
            for (int j = target; j < B_eff; ++j) {
                if (slots[j].finished) continue;
                while (!slots[lo].finished) ++lo;
                vega_move_slot_kernel<<<dim3(20, dec_nl), 256>>>(dKself, dVself, self_layer, dec_nl, j, lo, slots[j].pos, S_self);
                VEGA_CK_K();
                slots[lo] = std::move(slots[j]);
                slots[j].finished = true; slots[j].chunk_idx = -1; slots[j].ring_slot = -1;
                slots[j].tokens.clear(); slots[j].greedy_fallback.clear();
            }

            const int init_state = vega_ts_state({}, meta.token_beg, true);
            auto dec_state = [&](int b) {
                int s = vega_ts_state(slots[b].tokens, meta.token_beg, false);
                int last_cs = (s & VGS_TS_HAS) ? 2 * ((s >> 8) & VGS_TS_IDX_MASK) : 0;
                if (has_vad && last_cs < slots[b].win_cs - EOT_GUARD_CS) s |= VGS_TS_NOEOT;
                return s | (slots[b].temp_lvl << VGS_TS_TEMP_SHIFT) | ((slots[b].seed_retry & 15) << VGS_TS_SEED_SHIFT);
            };
            auto put_row = [&](int r, int b, int tok, int pos, int st_flags) {
                row_tok[r] = tok; row_pos[r] = pos; row_cs[r] = b; row_cid[r] = slots[b].ring_slot; row_fin[r] = 0; row_ts[r] = st_flags;
            };
            auto put_idle = [&](int r) {
                row_tok[r] = meta.token_eot; row_pos[r] = -1; row_cs[r] = 0; row_cid[r] = 0; row_fin[r] = 1; row_ts[r] = 0;
            };
            auto put_prompt_row = [&](int r, int b, int k) {
                int idx = slots[b].prompt_idx + k;
                int sflags = slots[b].need_lang ? VGS_TS_LANG_DET : ((idx == 2) ? init_state : 0);
                put_row(r, b, slots[b].prompt[idx], slots[b].pos + k, sflags);
                if (slots[b].need_lang || idx == 2) slot_row[b] = r;
            };

            int n_rows = 0;
            for (int b = 0; b < B_eff; ++b) { slot_row[b] = -1; slot_take[b] = 0; slot_stepped[b] = !slots[b].finished; }
            for (int b = 0; b < B_eff; ++b) {
                if (slots[b].finished) continue;
                int r = n_rows++;
                if (slots[b].in_prompt) { put_prompt_row(r, b, 0); slot_take[b] = 1; }
                else { put_row(r, b, slots[b].last_token, slots[b].pos, dec_state(b)); slot_row[b] = r; }
            }
            for (int b = 0; b < B_eff && n_rows < B_MAX; ++b) {
                if (slots[b].finished || !slots[b].in_prompt || slots[b].need_lang) continue;
                while (n_rows < B_MAX && slots[b].prompt_idx + slot_take[b] < 3) put_prompt_row(n_rows++, b, slot_take[b]++);
            }
            const int B_run = std::min(B_MAX, std::max(8, (n_rows + 7) & ~7));
            for (int r = n_rows; r < B_run; ++r) put_idle(r);
            const int M = (B_run <= 32) ? 32 : ((B_run + 63) / 64) * 64;

            auto td0 = std::chrono::steady_clock::now();
            auto th1 = std::chrono::steady_clock::now();
            VEGA_CK(hipMemcpyAsync(dTok, row_tok.data(), B_run * 4, hipMemcpyHostToDevice));
            VEGA_CK(hipMemcpyAsync(dPos, row_pos.data(), B_run * 4, hipMemcpyHostToDevice));
            VEGA_CK(hipMemcpyAsync(dCslot, row_cs.data(), B_run * 4, hipMemcpyHostToDevice));
            VEGA_CK(hipMemcpyAsync(dChunk, row_cid.data(), B_run * 4, hipMemcpyHostToDevice));
            VEGA_CK(hipMemcpyAsync(dTs, row_ts.data(), B_run * 4, hipMemcpyHostToDevice));
            VEGA_CK(hipMemcpyAsync(dFin, row_fin.data(), B_run, hipMemcpyHostToDevice));
            st.ms_h2d += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th1).count();

            dec_embed_ln_fwht_pack<<<M / 8, 512>>>(dTE, dPE_d, dTok, dPos, dX_d, dA1_d, n_rows, M, nctx, 1e-5f);
            for (int il = 0; il < dec_nl; ++il) {
                __half *ks = dKself + (size_t)il * self_layer, *vs = dVself + (size_t)il * self_layer;
                const int8_t *kcq = dKcQ + (size_t)il * lq_stride, *vcq = dVcQ + (size_t)il * lq_stride;
                const __half *kcs = dKcS + (size_t)il * ls_stride, *vcs = dVcS + (size_t)il * ls_stride;
                if (M == 32) gemm_b_m32<<<dim3(3 * dec_D / 128, 1), 256>>>(dA1_d, dec_layers[il].qkv.W, dec_layers[il].qkv.S, dQKV_d, dec_layers[il].qkv.b, 3 * dec_D, dec_D);
                else         gemm_b<<<dim3(3 * dec_D / 256, M / 64), 512>>>(dA1_d, dec_layers[il].qkv.W, dec_layers[il].qkv.S, dQKV_d, dec_layers[il].qkv.b, 3 * dec_D, dec_D);
                dec_kv_self_store<<<dim3(20, B_run), 64>>>(dQKV_d, dPos, dCslot, ks, vs, S_self, 3 * dec_D);
                dec_attn_self<<<dim3(20, B_run), 256>>>(dQKV_d, ks, vs, dPos, dCslot, dO_d, S_self, 1.0f, 3 * dec_D);
                ln_fwht_pack<false><<<M / 8, 512>>>(dO_d, dA1_d, M, 1e-5f);
                if (M == 32) gemm_b_res_nf_m32<<<dim3(dec_D / 128, 1), 256>>>(dA1_d, dec_layers[il].o.W, dec_layers[il].o.S, dX_d, dec_layers[il].o.b, dec_D, dec_D);
                else         gemm_b_res_nf<<<dim3(dec_D / 256, M / 64), 512>>>(dA1_d, dec_layers[il].o.W, dec_layers[il].o.S, dX_d, dec_layers[il].o.b, dec_D, dec_D);
                ln_fwht_pack<true><<<M / 8, 512>>>(dX_d, dA1_d, M, 1e-5f);
                if (M == 32) gemm_b_m32<<<dim3(dec_D / 128, 1), 256>>>(dA1_d, dec_layers[il].cq.W, dec_layers[il].cq.S, dQc, dec_layers[il].cq.b, dec_D, dec_D);
                else         gemm_b<<<dim3(dec_D / 256, M / 64), 512>>>(dA1_d, dec_layers[il].cq.W, dec_layers[il].cq.S, dQc, dec_layers[il].cq.b, dec_D, dec_D);
                dec_attn_cross_sparse<<<dim3(B_run, 20), 256>>>(dQc, kcq, kcs, vcq, vcs, dChunk, dO_d, L, S_cpad, chunk_q_stride, chunk_s_stride, 0.125f, 1e-3f, nullptr, dyn_l ? d_ring_L : nullptr);
                ln_fwht_pack<false><<<M / 8, 512>>>(dO_d, dA1_d, M, 1e-5f);
                if (M == 32) gemm_b_res_nf_m32<<<dim3(dec_D / 128, 1), 256>>>(dA1_d, dec_layers[il].co.W, dec_layers[il].co.S, dX_d, dec_layers[il].co.b, dec_D, dec_D);
                else         gemm_b_res_nf<<<dim3(dec_D / 256, M / 64), 512>>>(dA1_d, dec_layers[il].co.W, dec_layers[il].co.S, dX_d, dec_layers[il].co.b, dec_D, dec_D);
                ln_fwht_pack<true><<<M / 8, 512>>>(dX_d, dA1_d, M, 1e-5f);
                if (M == 32) gemm_b_m32<<<dim3(F / 128, 1), 256>>>(dA1_d, dec_layers[il].f1.W, dec_layers[il].f1.S, dY_d, dec_layers[il].f1.b, F, dec_D);
                else         gemm_b<<<dim3(F / 256, M / 64), 512>>>(dA1_d, dec_layers[il].f1.W, dec_layers[il].f1.S, dY_d, dec_layers[il].f1.b, F, dec_D);
                dec_gelu_h256_pack<<<dim3(M / 8, 4), 512>>>(dY_d, dA3_d, M);
                if (M == 32) gemm_b_res_m32<<<dim3(dec_D / 128, 1), 256>>>(dA3_d, dec_layers[il].f2.W, dec_layers[il].f2.S, dX_d, dec_layers[il].f2.b, dec_D, F);
                else         gemm_b_res<<<dim3(dec_D / 256, M / 64), 512>>>(dA3_d, dec_layers[il].f2.W, dec_layers[il].f2.S, dX_d, dec_layers[il].f2.b, dec_D, F);
                ln_fwht_pack<true><<<M / 8, 512>>>(dX_d, dA1_d, M, 1e-5f);
            }
            if (M == 32) gemm_b_m32<<<dim3(Vp / 128, 1), 256>>>(dA1_d, logits_node.W, logits_node.S, dLogits, logits_node.b, Vp, dec_D);
            else         gemm_b<<<dim3(Vp / 256, M / 64), 512>>>(dA1_d, logits_node.W, logits_node.S, dLogits, logits_node.b, Vp, dec_D);
            vega_greedy_sample_rules_kernel<<<B_run, 512>>>(
                dLogits, Vp, d_sup_active, dFin, dTs, V, meta.token_beg, true, meta.token_eot, meta.token_blank,
                max_initial_tid, meta.token_sot + 1, meta.num_lang, seed++, dOutId, dOutTid);
            VEGA_CK_K();
            VEGA_CK(hipMemcpyAsync(h_out_id, dOutId, B_run * 4, hipMemcpyDeviceToHost));
            VEGA_CK(hipMemcpyAsync(h_out_tid, dOutTid, B_run * 4, hipMemcpyDeviceToHost));
            VEGA_CK(hipDeviceSynchronize());
            if (st.sclk_dec == "n/a" || (dec_step % 50 == 0)) st.sclk_dec = vega_read_sclk_mhz();
            st.ms_dec += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            st.total_steps++;

            for (int b = 0; b < B_eff; ++b) {
                if (!slot_stepped[b] || slots[b].finished) continue;
                if (slots[b].in_prompt) {
                    if (slots[b].need_lang) {
                        int lt = h_out_id[slot_row[b]];
                        slots[b].prompt[1] = lt;
                        slots[b].need_lang = false;
                        slots[b].prompt_idx = 1;
                        slots[b].pos = 1;
                        int li = lt - (meta.token_sot + 1);
                        if (li >= 0 && li < (int)st.lang_hist.size()) st.lang_hist[li]++;
                        if (!captured_chunk0_probs && slots[b].chunk_idx == 0) {
                            captured_chunk0_probs = true;
                            std::vector<__half> hl(meta.num_lang);
                            VEGA_CK(hipMemcpy(hl.data(), dLogits + (size_t)slot_row[b] * Vp + (meta.token_sot + 1),
                                              (size_t)meta.num_lang * sizeof(__half), hipMemcpyDeviceToHost));
                            float max_v = -1e30f;
                            std::vector<float> vals(meta.num_lang);
                            for (int k = 0; k < meta.num_lang; ++k) { vals[k] = __half2float(hl[k]); max_v = std::max(max_v, vals[k]); }
                            double sum_e = 0.0;
                            for (int k = 0; k < meta.num_lang; ++k) { out.lang_probs[k] = std::exp(vals[k] - max_v); sum_e += out.lang_probs[k]; }
                            if (sum_e > 0.0) for (int k = 0; k < meta.num_lang; ++k) out.lang_probs[k] = (float)(out.lang_probs[k] / sum_e);
                            out.detected_lang_idx = (li >= 0 && li < meta.num_lang) ? li : 4;
                        }
                        if (params.detect_language && slots[b].chunk_idx == 0) {
                            out.ms_enc = st.ms_enc_conv + st.ms_enc_lay + st.ms_enc_ln + st.ms_w4x1;
                            out.ms_dec = st.ms_dec;
                            out.ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_e2e_0).count();
                            return true;
                        }
                    } else {
                        slots[b].prompt_idx += slot_take[b];
                        slots[b].pos += slot_take[b];
                        if (slots[b].prompt_idx >= 3) {
                            VegaTokDat tk{h_out_id[slot_row[b]], h_out_tid[slot_row[b]]};
                            slots[b].tokens.push_back(tk);
                            slots[b].last_token = tk.id;
                            slots[b].in_prompt = false;
                            st.total_toks_out++;
                            if (tk.id == meta.token_eot) recycle_slot(b);
                        }
                    }
                } else {
                    VegaTokDat tk{h_out_id[slot_row[b]], h_out_tid[slot_row[b]]};
                    slots[b].tokens.push_back(tk);
                    slots[b].last_token = tk.id;
                    slots[b].pos++;
                    st.total_toks_out++;
                    bool done = (tk.id == meta.token_eot || slots[b].pos >= 3 + max_tokens);
                    if (done) { if (tk.id == meta.token_eot) st.n_end_eot++; else st.n_end_max++; }
                    if (!done) {
                        int cut = vega_tail_loop_cut(slots[b].tokens, meta.token_beg, meta.token_eot, 16);
                        if (cut >= 0) {
                            cut = vega_snap_cut_utf8(slots[b].tokens, cut, meta);
                            auto keep_min_one = [&](const std::vector<VegaTokDat>& src, int cut_val) {
                                int k = cut_val;
                                if (k <= 0 && !src.empty()) {
                                    k = 1;
                                    while (k < (int)src.size()) {
                                        std::string s;
                                        for (int ii = 0; ii < k; ++ii) {
                                            int tid_i = src[ii].id;
                                            if (tid_i >= 0 && tid_i < meta.token_eot && tid_i < (int)meta.id_to_tok.size()) s += meta.id_to_tok[tid_i];
                                        }
                                        if (s.empty() || vega_utf8_incomplete_tail_bytes(s) == 0) break;
                                        k++;
                                    }
                                }
                                return std::vector<VegaTokDat>(src.begin(), src.begin() + std::min<int>(k, (int)src.size()));
                            };
                            if (slots[b].temp_lvl == base_temp_lvl && slots[b].greedy_fallback.empty()) {
                                slots[b].greedy_fallback = keep_min_one(slots[b].tokens, cut);
                            }
                            if (cut > 0 && slots[b].temp_lvl < loop_temp_max) {
                                slots[b].tokens.resize(cut);
                                slots[b].temp_lvl++;
                                slots[b].last_token = slots[b].tokens.back().id;
                                slots[b].pos = 3 + cut - 1;
                                st.n_loop_retry++;
                            } else {
                                if (cut > 0 && (size_t)cut >= slots[b].greedy_fallback.size()) {
                                    slots[b].tokens.resize(cut);
                                } else if (!slots[b].greedy_fallback.empty()) {
                                    slots[b].tokens = slots[b].greedy_fallback;
                                } else {
                                    slots[b].tokens = keep_min_one(slots[b].tokens, cut);
                                }
                                done = true;
                                st.n_end_loop++;
                            }
                        }
                    }
                    if (done && slots[b].temp_lvl > base_temp_lvl) {
                        int rb_idx = -1; const char* rb_reason = nullptr;
                        if (!vega_validate_window_candidate(slots[b].tokens, meta, slots[b].temp_lvl, rb_idx, rb_reason)) {
                            if (slots[b].seed_retry < max_seed_retries) {
                                int cut_pos = (rb_idx > 0) ? rb_idx : 0;
                                while (cut_pos > 0 && slots[b].tokens[cut_pos - 1].id <= meta.token_beg && (rb_idx - cut_pos) < 16) cut_pos--;
                                cut_pos = vega_snap_cut_utf8(slots[b].tokens, cut_pos, meta);
                                slots[b].seed_retry++;
                                slots[b].temp_lvl = std::max(base_temp_lvl + 1, std::min(loop_temp_max, slots[b].temp_lvl));
                                st.n_cand_reject++;
                                if (cut_pos > 0) {
                                    slots[b].tokens.resize(cut_pos);
                                    slots[b].last_token = slots[b].tokens.back().id;
                                    slots[b].pos = 3 + cut_pos - 1;
                                } else {
                                    slots[b].tokens.clear();
                                    slots[b].in_prompt = true;
                                    slots[b].prompt_idx = 0;
                                    slots[b].pos = 0;
                                    slots[b].last_token = slots[b].prompt[0];
                                }
                                done = false;
                            } else if (!slots[b].greedy_fallback.empty()) {
                                slots[b].tokens = slots[b].greedy_fallback;
                            }
                        }
                    }
                    if (done) {
                        if (slots[b].tokens.empty() && !slots[b].greedy_fallback.empty()) slots[b].tokens = slots[b].greedy_fallback;
                        recycle_slot(b);
                    }
                }
            }
            if (n_chunks > 8 && (dec_step % 100 == 0 || finished_chunks == n_chunks)) {
                std::fprintf(stderr, "[VEGA] step %4d: B_run=%2d (act=%2d), enc=%d/%d, done=%d/%d\n",
                             dec_step, B_run, n_act, next_to_encode, n_chunks, finished_chunks, n_chunks);
            }
            dec_step++;
        }

        // Сборка сегментов и маппинг таймкодов VAD (с токенами для verbose_json)
        auto tp0 = std::chrono::steady_clock::now();
        for (int b = 0; b < B_eff; ++b) {
            if (slots[b].chunk_idx >= 0 && all_toks[slots[b].chunk_idx].empty()) {
                if (slots[b].tokens.empty() && !slots[b].greedy_fallback.empty()) slots[b].tokens = std::move(slots[b].greedy_fallback);
                all_toks[slots[b].chunk_idx] = std::move(slots[b].tokens);
            }
        }
        const std::vector<BinSegMap> empty_bmap;
        for (int c = 0; c < n_chunks; ++c) {
            const auto& toks = all_toks[c];
            if (toks.empty()) continue;
            const auto& bmap = (c < (int)bin_maps.size()) ? bin_maps[c] : empty_bmap;
            const int64_t seek = (int64_t)c * 3000;
            const int64_t loc_end = std::min<int64_t>(3000, n_len_org - seek);
            int64_t t0 = (toks.front().tid > meta.token_beg) ? (2 * (toks.front().tid - meta.token_beg)) : 0;
            std::string txt, carry;
            std::vector<VegaTokenOut> seg_toks;
            auto push_seg = [&](int64_t a_cs, int64_t b_cs, const std::string& s_txt, std::vector<VegaTokenOut>& vtoks) {
                std::string clean = vega_sanitize_utf8_lossy(s_txt);
                if (clean.empty()) { vtoks.clear(); return; }
                int64_t ga = map_bin_vad_time(a_cs, bmap) + offset_cs;
                int64_t gb = map_bin_vad_time(b_cs, bmap) + offset_cs;
                if (gb <= ga && !out.segments.empty() && out.segments.back().text == clean) { vtoks.clear(); return; }
                for (auto& vt : vtoks) { vt.t0 = ga; vt.t1 = gb; }
                out.segments.push_back({ga, gb, std::move(clean), std::move(vtoks)});
            };
            for (int i = 0; i < (int)toks.size(); ++i) {
                if (toks[i].id < meta.token_eot && toks[i].id >= 0 && toks[i].id < (int)meta.id_to_tok.size()) {
                    if (!carry.empty()) { txt += carry; carry.clear(); }
                    txt += meta.id_to_tok[toks[i].id];
                    seg_toks.push_back({toks[i].id, 0, 0, toks[i].tid, 1.0f});
                }
                if (toks[i].id > meta.token_beg) {
                    int64_t t1 = 2 * (toks[i].tid - meta.token_beg);
                    if (!txt.empty()) {
                        size_t rem_b = vega_utf8_incomplete_tail_bytes(txt);
                        if (rem_b > 0 && rem_b < txt.size()) {
                            carry = txt.substr(txt.size() - rem_b);
                            txt.resize(txt.size() - rem_b);
                        }
                        push_seg(t0, std::min(t1, loc_end), txt, seg_toks);
                    } else {
                        seg_toks.clear();
                    }
                    txt.clear(); t0 = t1;
                    while (i + 1 < (int)toks.size() && toks[i + 1].id > meta.token_beg) { i++; t0 = 2 * (toks[i].tid - meta.token_beg); }
                }
            }
            if (!carry.empty()) { txt += carry; carry.clear(); }
            if (!txt.empty()) push_seg(t0, loc_end, txt, seg_toks);
        }
        std::stable_sort(out.segments.begin(), out.segments.end(), [](const VegaSegmentOut& a, const VegaSegmentOut& b) {
            if (a.t0 != b.t0) return a.t0 < b.t0;
            return a.t1 < b.t1;
        });
        st.ms_post = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        st.ms_e2e  = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_e2e_0).count();
        out.ms_enc = st.ms_enc_conv + st.ms_enc_lay + st.ms_enc_ln + st.ms_w4x1;
        out.ms_dec = st.ms_dec;
        out.ms_total = st.ms_e2e;

        size_t mem_free = 0, mem_tot = 0;
        if (hipMemGetInfo(&mem_free, &mem_tot) == hipSuccess) {
            st.mem_used_mb = (mem_tot - mem_free) / (1024.0 * 1024.0);
            st.mem_tot_mb  = mem_tot / (1024.0 * 1024.0);
        }
        return true;
    }
};
