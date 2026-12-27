// src/batched/loop_cutoff.cpp
// [Wispher-Custom] Детектор зацикливания хвоста токенов слота (единственная копия) и обрезка повторов.

#include "session.h"

int batched_tail_loop_cut(const std::vector<whisper_token_data> & seq_toks, const whisper_vocab & vocab, int req_l1) {
    // Хвост из последних текстовых токенов (без таймкодов и EOT), новейшие первыми; pos — их индексы в seq_toks.
    constexpr int TAIL_MAX = 256;
    constexpr int L_SHORT  = 4;    // короткий период: как раньше (L=1 — req_l1 повторов, иначе L*6 токенов)
    constexpr int L_LONG   = 16;   // длинный период (фраза через таймкоды): 3 полных повтора
    std::vector<whisper_token> tail;
    std::vector<int> pos;
    tail.reserve(TAIL_MAX);
    pos.reserve(TAIL_MAX);
    for (int i = (int) seq_toks.size() - 1; i >= 0 && (int) tail.size() < TAIL_MAX; --i) {
        if (seq_toks[i].id < vocab.token_beg && seq_toks[i].id != vocab.token_eot) {
            tail.push_back(seq_toks[i].id);
            pos.push_back(i);
        }
    }
    const int n_tail = (int) tail.size();

    for (int L = 1; L <= L_LONG; ++L) {
        const int req = (L == 1) ? req_l1 : (L <= L_SHORT ? L * 6 : L * 3);
        if (n_tail < req) {
            continue;
        }
        bool loop_match = true;
        for (int i = L; i < req; ++i) {
            if (tail[i] != tail[i - L]) { loop_match = false; break; }
        }
        if (!loop_match) {
            continue;
        }
        // длина периодического участка m (вглубь, пока совпадает); оставить самое старое вхождение периода,
        // всё новее — отрезать: обрезка на позиции первого текстового токена после него (таймкоды между ними остаются)
        int m = req;
        while (m < n_tail && tail[m] == tail[m - L]) ++m;
        return pos[m - L - 1];
    }
    return -1;
}
