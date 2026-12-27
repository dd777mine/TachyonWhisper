// src/batched/chunk_order.cpp
// [Wispher-Custom] Порядок чанков (VAD SORT по спектральной энергии).
// Вынесено из full_batched.cpp (шаг 6b): логика функций не менялась.

#include "session.h"

std::vector<int> batched_chunk_order(whisper_state * state, int seek_start, int n_chunks, bool vad_sort_enabled) {
    std::vector<int> chunk_order(n_chunks);
    for (int i = 0; i < n_chunks; ++i) {
        chunk_order[i] = i;
    }

    if (vad_sort_enabled && n_chunks > 1) {
        const int64_t t_vad0 = ggml_time_us();
        std::vector<std::pair<float, int>> chunk_scores(n_chunks);

        whisper_mel_ensure_host(state->mel);   // [Wispher-Custom] mel мог остаться на GPU
        const int n_mel = state->mel.n_mel;
        const int n_len = state->mel.n_len;
        const float * mel_data = state->mel.data.data();

        #pragma omp parallel for schedule(static)
        for (int c = 0; c < n_chunks; ++c) {
            const int mel_offset = seek_start + c * 3000;
            const int i0 = std::min(mel_offset, n_len);
            const int i1 = std::min(mel_offset + 3000, n_len);

            float chunk_energy = 0.0f;
            if (i1 > i0) {
                for (int i = i0; i < i1; i += 4) {
                    float sum = 0.0f;
                    for (int j = 0; j < n_mel; ++j) {
                        sum += mel_data[j * n_len + i];
                    }
                    chunk_energy += sum;
                }
            }
            chunk_scores[c] = { chunk_energy, c };
        }

        std::sort(chunk_scores.begin(), chunk_scores.end());
        for (int i = 0; i < n_chunks; ++i) {
            chunk_order[i] = chunk_scores[i].second;
        }

        fprintf(stderr, "[VAD SORT] %d chunks sorted by spectral energy in %.2f ms (range %.1f .. %.1f)\n",
            n_chunks, (ggml_time_us() - t_vad0) * 1e-3,
            chunk_scores.front().first, chunk_scores.back().first);
    }
    return chunk_order;
}
