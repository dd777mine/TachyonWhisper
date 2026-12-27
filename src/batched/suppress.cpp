// src/batched/suppress.cpp
// [Wispher-Custom] Базовая маска подавляемых токенов (спец-токены, языки, non-speech, regex).
// Вынесено из full_batched.cpp (шаг 6b): логика функций не менялась.

#include "session.h"

std::vector<uint8_t> batched_build_suppressed(whisper_context * ctx, const whisper_full_params & params) {
    const int n_vocab = ctx->vocab.n_vocab;
    const auto & vocab = ctx->vocab;
    std::vector<uint8_t> base_suppressed(n_vocab, 0);

    if (vocab.token_not < n_vocab) base_suppressed[vocab.token_not] = 1;
    if (params.no_timestamps) {
        for (int i = vocab.token_beg; i < n_vocab; ++i) {
            base_suppressed[i] = 1;
        }
    }

    if (vocab.token_sot < n_vocab)  base_suppressed[vocab.token_sot]  = 1;
    if (vocab.token_nosp < n_vocab) base_suppressed[vocab.token_nosp] = 1;

    if (!params.tdrz_enable && vocab.token_solm < n_vocab) {
        base_suppressed[vocab.token_solm] = 1;
    }

    if (vocab.token_translate < n_vocab)  base_suppressed[vocab.token_translate]  = 1;
    if (vocab.token_transcribe < n_vocab) base_suppressed[vocab.token_transcribe] = 1;
    if (vocab.token_prev < n_vocab)       base_suppressed[vocab.token_prev]       = 1;

    for (size_t i = 0; i < g_lang.size(); ++i) {
        const int lang_tok = whisper_token_lang(ctx, (int)i);
        if (lang_tok < n_vocab) base_suppressed[lang_tok] = 1;
    }

    if (params.suppress_nst) {
        for (const std::string & token : non_speech_tokens) {
            const std::string suppress_tokens[] = {token, " " + token};
            for (const std::string & suppress_token : suppress_tokens) {
                auto it = vocab.token_to_id.find(suppress_token);
                if (it != vocab.token_to_id.end() && it->second < n_vocab) {
                    base_suppressed[it->second] = 1;
                }
            }
        }
        auto it_dash = vocab.token_to_id.find(" -");
        if (it_dash != vocab.token_to_id.end() && it_dash->second < n_vocab) {
            base_suppressed[it_dash->second] = 1;
        }
        auto it_sq = vocab.token_to_id.find(" '");
        if (it_sq != vocab.token_to_id.end() && it_sq->second < n_vocab) {
            base_suppressed[it_sq->second] = 1;
        }
    }

    if (params.suppress_regex != nullptr) {
        std::regex re(params.suppress_regex);
        for (const auto & token_id : vocab.token_to_id) {
            if (std::regex_match(token_id.first, re) && token_id.second < n_vocab) {
                base_suppressed[token_id.second] = 1;
            }
        }
    }
    return base_suppressed;
}

int batched_blank_token(whisper_context * ctx) {
    const auto & vocab = ctx->vocab;
    int token_blank_id = -1;
    auto it_space = vocab.token_to_id.find(" ");
    if (it_space != vocab.token_to_id.end()) {
        token_blank_id = it_space->second;
    }
    return token_blank_id;
}
