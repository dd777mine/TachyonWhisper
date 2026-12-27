#pragma once
// [Wispher-Custom] BatchedSession — общее состояние непрерывного пакетного пайплайна.
// Заменяет ~20 локальных переменных, которые раньше захватывались лямбдами в whisper_full_batched.

#include "../whisper-internal.h"

struct BatchedSession {
    whisper_context      * ctx;
    whisper_state        * state;       // состояние декодера (владеет kv_self/kv_cross)
    whisper_state        * state_enc;   // лёгкое состояние энкодера (пишет в state->kv_cross)
    whisper_full_params  & params;

    std::vector<whisper_token> prompt_init;   // SOT [+ язык + задача + notimestamps]

    int  B;             // число слотов декодера
    int  n_chunks;      // число 30-секундных чанков
    int  seek_start;    // кадры mel, с которых начинается аудио
    int  seek_end;

    bool             vad_sort_enabled;
    std::vector<int> chunk_order;        // порядок чанков (VAD SORT) либо тождественный

    int                  n_vocab;
    std::vector<uint8_t> base_suppressed;  // базовая маска подавления токенов
    int                  token_blank_id;
    bool                 can_fast_sample;

    // [Wispher-Custom] контекст прошлого окна: предшественник окна в глобальном порядке (-1 — начало потока) и число
    // токенов контекста в подсказке (0 — без контекста)
    std::vector<int>     chunk_pred;
    int                  ctx_tokens = 0;
};

// chunk_order.cpp — порядок чанков по спектральной энергии (VAD SORT)
std::vector<int> batched_chunk_order(whisper_state * state, int seek_start, int n_chunks, bool vad_sort_enabled);

// kv_setup.cpp — размеры kv_self (B слотов) и kv_cross (кольцо WHISPER_MAX_CHUNKS); 0 = ок, -7 = ошибка
int batched_prepare_kv(whisper_context * ctx, whisper_state * state, int B);

// suppress.cpp — базовая маска подавляемых токенов и id пробела
std::vector<uint8_t> batched_build_suppressed(whisper_context * ctx, const whisper_full_params & params);
int batched_blank_token(whisper_context * ctx);

// sampling.cpp — жадная выборка на CPU по готовым логитам слота b
whisper_token_data batched_fast_sample(const BatchedSession & s, int b, int ts_state, int max_initial_tid);
// состояние слота для правил таймкодов (WGS_TS_* из ggml-cuda.h) по уже выбранным токенам окна
int batched_ts_state(const std::vector<whisper_token_data> & toks, const whisper_vocab & vocab, bool initial);

// loop_cutoff.cpp — хвост слота зациклился (текстовый период 1..16, через таймкоды): индекс в seq_toks, с которого
// отрезать повторы (остаётся одно вхождение); -1 — петли нет
int batched_tail_loop_cut(const std::vector<whisper_token_data> & seq_toks, const whisper_vocab & vocab, int req_l1);

// segments.cpp — сегменты из токенов одного чанка в глобальном порядке
void batched_extract_segments(BatchedSession & s, int c_global, const std::vector<whisper_token_data> & tokens_cur);

// continuous.cpp — непрерывный декодер: пролог энкодера + фоновый поток + B слотов; true = успех
bool batched_decode_continuous(BatchedSession & s);
