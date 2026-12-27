// src/batched/sampling.cpp
// [Wispher-Custom] Жадная CPU-выборка токена пакетного пути и состояние слота для правил таймкодов whisper.
// Правила те же, что в GPU-ядре whisper_greedy_sample_kernel (ggml-cuda.cu): пары таймкодов, монотонность, предел
// первого таймкода, без EOT/пустого токена первым, logsumexp(таймкоды) > лучший текст -> таймкод.

#include "session.h"
#include "ggml-cuda.h"   // флаги WGS_TS_* (общие с GPU-сэмплером)

#include <cmath>

int batched_ts_state(const std::vector<whisper_token_data> & toks, const whisper_vocab & vocab, bool initial) {
    const int n = (int) toks.size();
    int st = initial ? WGS_TS_INITIAL : 0;
    if (n > 0 && toks[n - 1].id >= vocab.token_beg) st |= WGS_TS_LAST;
    if (n < 2 || toks[n - 2].id >= vocab.token_beg) st |= WGS_TS_PENULT;
    for (int i = n - 1; i >= 0; --i) {
        if (toks[i].id >= vocab.token_beg) {   // таймкоды не убывают: не раньше последнего
            st |= WGS_TS_HAS | (((toks[i].id - vocab.token_beg) & WGS_TS_IDX_MASK) << 8);
            break;
        }
    }
    return st;
}

whisper_token_data batched_fast_sample(const BatchedSession & s, int b, int ts_state, int max_initial_tid) {
    const auto * state = s.state;
    const auto & vocab = s.ctx->vocab;
    const int n_vocab = s.n_vocab, beg = vocab.token_beg;
    const auto & sup = s.base_suppressed;
    const bool initial = ts_state & WGS_TS_INITIAL;
    const bool no_text = (ts_state & WGS_TS_LAST) && !(ts_state & WGS_TS_PENULT);
    const bool no_ts   = (ts_state & WGS_TS_LAST) && (ts_state & WGS_TS_PENULT);
    const int  ts_lo   = beg + ((ts_state & WGS_TS_HAS) ? ((ts_state >> 8) & WGS_TS_IDX_MASK) : 0);
    const float temp   = WGS_TS_TEMP_STEP * ((ts_state >> WGS_TS_TEMP_SHIFT) & 15);
    static uint32_t s_seed = 0x5EEDu;   // как на GPU: новое зерно на каждый вызов
    const uint32_t seed = s_seed++;
    auto noisy = [&](float l, int i) {
        if (temp <= 0.f) return l;
        const float u = (wgs_hash(seed, b, i) >> 8) * (1.0f / 16777216.0f) + (0.5f / 16777216.0f);
        return l - temp * logf(-logf(u));
    };
    const int  ts_hi   = (initial && max_initial_tid >= 0) ? std::min(n_vocab - 1, beg + max_initial_tid) : n_vocab - 1;
    const bool sup_bl  = initial && s.params.suppress_blank;
    const bool no_eot  = (ts_state & WGS_TS_NOEOT) != 0;
    const float * lg = state->logits.data() + (size_t) b * n_vocab;

    float xv = -1e30f, tv = -1e30f;   // с шумом при T > 0
    float xr = -1e30f, tr = -1e30f;   // без шума — для правила logsumexp
    int   xi = 0,      ti = beg;
    for (int i = 0; i < beg; ++i) {
        if (sup[i] || (no_text && i < vocab.token_eot) || ((sup_bl || no_eot) && i == vocab.token_eot) ||
            (sup_bl && i == s.token_blank_id)) continue;
        xr = std::max(xr, lg[i]);
        const float n = noisy(lg[i], i);
        if (n > xv) { xv = n; xi = i; }
    }
    if (!no_ts) {
        for (int i = ts_lo; i <= ts_hi; ++i) {
            if (sup[i]) continue;
            tr = std::max(tr, lg[i]);
            const float n = noisy(lg[i], i);
            if (n > tv) { tv = n; ti = i; }
        }
    }
    bool take_ts = false;
    if (tr > -1e29f) {
        float sum = 0.f;
        for (int i = ts_lo; i <= ts_hi; ++i) {
            if (sup[i]) continue;
            const float d = lg[i] - tr;
            if (d > -16.f) sum += expf(d);
        }
        take_ts = sum > 0.f && logf(sum) + tr > xr;
    }
    const int id = (take_ts || tv > xv) ? ti : xi;

    whisper_token_data result = {};
    result.id    = id;
    result.tid   = id >= beg ? id : ti;
    result.p     = 1.0f;
    result.pt    = 1.0f;
    result.ptsum = id >= beg ? 1.0f : 0.0f;
    return result;
}
