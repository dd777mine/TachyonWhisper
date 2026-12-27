// src/batched/kv_setup.cpp
// [Wispher-Custom] Подготовка KV-кэшей: kv_self на B слотов, kv_cross — кольцо WHISPER_MAX_CHUNKS.
// Вынесено из full_batched.cpp (шаг 6b): логика функций не менялась.

#include "session.h"

#include "../whisper-env.h"

int batched_prepare_kv(whisper_context * ctx, whisper_state * state, int B) {
    // ensure KV caches are sized for B slots
    const int n_ctx_slot = GGML_PAD(ctx->model.hparams.n_text_ctx, 256);
    if (state->kv_self_n_dec != B || state->kv_self.size < (size_t)(n_ctx_slot * B)) {
        whisper_kv_cache_free(state->kv_self);
        const bool use_q8_kv = (whisper_env().kv_q8) && ctx->params.flash_attn && ctx->params.use_gpu;
        const ggml_type kv_self_type = use_q8_kv ? GGML_TYPE_Q8_0 : ctx->itype;
        if (!whisper_kv_cache_init(state->kv_self, state->backends[0], kv_self_type,
                    ctx->model.hparams.n_text_state,
                    ctx->model.hparams.n_text_layer,
                    n_ctx_slot * B)) {
            WHISPER_LOG_ERROR("%s: failed to init kv_self for %d slots\n", __func__, B);
            return -7;
        }
        state->kv_self_n_dec = B;
    }

    const int n_audio_ctx_slot = GGML_PAD(ctx->model.hparams.n_audio_ctx, 256);
    const bool use_q4_cross = whisper_env().kv_cross_q4 && ctx->params.flash_attn && ctx->params.use_gpu;
    const bool use_q8_cross = (whisper_env().kv_cross_q8 >= 0 ? whisper_env().kv_cross_q8 != 0 : !use_q4_cross) && ctx->params.flash_attn && ctx->params.use_gpu;
    const ggml_type kv_cross_type = (use_q4_cross ? GGML_TYPE_Q4_0 : (use_q8_cross ? GGML_TYPE_Q8_0 : ctx->itype));

    if (state->kv_cross.size < (size_t)(n_audio_ctx_slot * WHISPER_MAX_CHUNKS) || (state->kv_cross.k && state->kv_cross.k->type != kv_cross_type)) {
        whisper_kv_cache_free(state->kv_cross);
        if (!whisper_kv_cache_init(state->kv_cross, state->backends[0], kv_cross_type,
                    ctx->model.hparams.n_text_state,
                    ctx->model.hparams.n_text_layer,
                    n_audio_ctx_slot * WHISPER_MAX_CHUNKS,
                    getenv("WHISPER_KV_CROSS_CLEAR") != nullptr, /*with_cells =*/ false)) {   // см. whisper_init_state
            WHISPER_LOG_ERROR("%s: failed to init kv_cross for %d slots\n", __func__, WHISPER_MAX_CHUNKS);
            return -7;
        }
    }
    return 0;
}
