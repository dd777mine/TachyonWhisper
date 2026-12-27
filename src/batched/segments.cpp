// src/batched/segments.cpp
// [Wispher-Custom] Сборка сегментов из токенов чанка (с учётом VAD-перестановки).
// Вынесено из full_batched.cpp (шаг 6b): логика функций не менялась.

#include "session.h"

void batched_extract_segments(BatchedSession & s, int c_global, const std::vector<whisper_token_data> & tokens_cur) {
    auto * ctx = s.ctx;
    auto * state = s.state;
    auto & params = s.params;
    auto & result_all = state->result_all;
    const bool vad_sort_enabled = s.vad_sort_enabled;
    const auto & chunk_order = s.chunk_order;
    const int seek_start = s.seek_start;
    const int seek_end = s.seek_end;
        const int chunk_idx = vad_sort_enabled ? chunk_order[c_global] : c_global;
        const int64_t seek = (int64_t)(seek_start + chunk_idx * 3000);
        const int64_t seek_chunk_end = std::min<int64_t>(seek_end, seek + 3000);

        if (tokens_cur.empty()) return;

        // [Wispher-Custom] отладка: WHISPER_BATCH_DUMP=1 — окно, позиция (упакованное время), токены, текст с таймкодами
        static const bool s_dump = getenv("WHISPER_BATCH_DUMP") != nullptr;
        if (s_dump) {
            std::string d;
            for (const auto & tk : tokens_cur) {
                if (tk.id > whisper_token_beg(ctx)) d += "<" + std::to_string(2 * (tk.id - whisper_token_beg(ctx))) + ">";
                else if (tk.id < whisper_token_eot(ctx)) d += whisper_token_to_str(ctx, tk.id);
                else if (tk.id == whisper_token_eot(ctx)) d += "<EOT>";
            }
            fprintf(stderr, "[Wispher-Custom] окно %d seek %.2f с, токенов %d: %s\n", chunk_idx, seek / 100.0, (int)tokens_cur.size(), d.c_str());
        }

        int i0 = 0;
        int64_t t0 = seek;
        if (tokens_cur.front().tid > whisper_token_beg(ctx)) {
            t0 = seek + 2 * (tokens_cur.front().tid - whisper_token_beg(ctx));
        }

        std::string text;
        for (int i = 0; i < (int) tokens_cur.size(); ++i) {
            if (params.print_special || tokens_cur[i].id < whisper_token_eot(ctx)) {
                text += whisper_token_to_str(ctx, tokens_cur[i].id);
            }

            if (tokens_cur[i].id > whisper_token_beg(ctx) && !params.single_segment) {
                const int64_t t1 = seek + 2 * (tokens_cur[i].tid - whisper_token_beg(ctx));
                if (!text.empty()) {
                    const auto tt0 = t0;
                    const auto tt1 = std::min(t1, seek_chunk_end);
                    if (params.print_realtime) {
                        if (params.print_timestamps) {
                            printf("[%s --> %s]  %s\n", to_timestamp(tt0).c_str(), to_timestamp(tt1).c_str(), text.c_str());
                        } else {
                            printf("%s", text.c_str());
                            fflush(stdout);
                        }
                    }
                    result_all.push_back({ tt0, tt1, text, 0.0f, {}, false });
                    for (int j = i0; j <= i; ++j) {
                        result_all.back().tokens.push_back(tokens_cur[j]);
                    }
                    if (!vad_sort_enabled && params.new_segment_callback) {
                        params.new_segment_callback(ctx, state, 1, params.new_segment_callback_user_data);
                    }
                }
                text = "";
                t0 = t1;
                while (i + 1 < (int) tokens_cur.size() && tokens_cur[i + 1].id > whisper_token_beg(ctx)) {
                    i++;
                    t0 = seek + 2 * (tokens_cur[i].tid - whisper_token_beg(ctx));
                }
                i0 = i + 1;
            }
        }

        if (!text.empty()) {
            const int64_t t1 = seek_chunk_end;
            const auto tt0 = t0;
            const auto tt1 = t1;
            if (params.print_realtime) {
                if (params.print_timestamps) {
                    printf("[%s --> %s]  %s\n", to_timestamp(tt0).c_str(), to_timestamp(tt1).c_str(), text.c_str());
                } else {
                    printf("%s", text.c_str());
                    fflush(stdout);
                }
            }
            result_all.push_back({ tt0, tt1, text, 0.0f, {}, false });
            for (int j = i0; j < (int) tokens_cur.size(); ++j) {
                result_all.back().tokens.push_back(tokens_cur[j]);
            }
            if (!vad_sort_enabled && params.new_segment_callback) {
                params.new_segment_callback(ctx, state, 1, params.new_segment_callback_user_data);
            }
        }
}
