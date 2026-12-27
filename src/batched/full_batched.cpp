// src/batched/full_batched.cpp
// [Wispher-Custom] whisper_full_batched: непрерывный пакетный конвейер (mel → VAD-сортировка → энкодер-поток → декодер B слотов → сегменты).
// Вынесено из whisper.cpp (шаг 6): код не менялся.

#include "../whisper-internal.h"
#include "../whisper-vram-audit.h"
#include "../whisper-env.h"
#include "session.h"

int whisper_full_batched(
        struct whisper_context * ctx,
          struct whisper_state * state,
    struct whisper_full_params   params,
                   const float * samples,
                           int   n_samples,
                           int   batch_size) {
    // [Wispher-Custom] -nt (no_timestamps) в пакетном декодере разрушает текст (WER 26% -> 93%, «I.M.A.D.C.E...» после фразы):
    // декодер и веса QAT рассчитаны на режим с метками. Метки всё равно нужны окнам VAD; печать без них — дело вызывающего.
    // Обход WHISPER_BATCH_NT=1 возвращает прежнее поведение (для исследований).
    if (params.no_timestamps && !getenv("WHISPER_BATCH_NT")) {
        fprintf(stderr, "[Wispher-Custom] no_timestamps в пакетном режиме не поддерживается — декодирую с метками (текст не пострадает)\n");
        params.no_timestamps = false;
    }
    auto & result_all = state->result_all;
    result_all.clear();
    state->auto_lang_id = -1;
    state->auto_lang_probs.clear();

    if (n_samples > 0) {
#if defined(GGML_USE_CUDA)
        // [Wispher-Custom] mel остаётся на GPU, окна conv собираются оттуда (без 400 МБ копии на хост и обратно по окнам)
        state->mel_keep_device = ctx->params.use_gpu && !state->backends.empty() && ggml_backend_is_cuda(state->backends[0]);
#endif
        const int n_mel_threads = (params.n_threads > 4) ? params.n_threads : std::max(params.n_threads, (int)std::thread::hardware_concurrency());
        if (whisper_pcm_to_mel_with_state(ctx, state, samples, n_samples, n_mel_threads) != 0) {
            WHISPER_LOG_ERROR("%s: failed to compute log mel spectrogram\n", __func__);
            state->mel_keep_device = false;
            return -2;
        }
        state->mel_keep_device = false;
    }
    whisper_timeline("mel готов");
#if defined(GGML_USE_CUDA)
    // mel на GPU освобождается на выходе (все пути возврата ниже)
    struct mel_dev_guard { whisper_state * st; ~mel_dev_guard() {
        if (st->mel.d_data) { whisper_cuda_mel_free_scratch(); st->mel.d_data = nullptr; }
        whisper_cuda_vad_release_samples();   // копия аудио VAD держалась до конца (см. whisper_pcm_to_mel)
    } } mel_guard{state};
#endif

    const int n_len = whisper_n_len_from_state(state);
    const int seek_start = params.offset_ms/10;
    const int seek_end = params.duration_ms == 0 ? n_len : std::min(n_len, seek_start + params.duration_ms/10);
    const int total_frames = std::max(0, seek_end - seek_start);
    const int n_chunks = (total_frames <= 100) ? 0 : (total_frames - 100) / 3000 + 1;
    const int B = std::min(std::max(1, batch_size), WHISPER_MAX_DECODERS);

    // auto-detect language if not specified
    if (params.language == nullptr || strlen(params.language) == 0 || strcmp(params.language, "auto") == 0 || params.detect_language) {
        if (const int rc = batched_prepare_kv(ctx, state, B)) {
            return rc;
        }
        std::vector<float> probs(whisper_lang_max_id() + 1, 0.0f);
        const auto lang_id = whisper_lang_auto_detect_internal(ctx, state, 0, params.n_threads, probs.data(), params.abort_callback, params.abort_callback_user_data);
        if (lang_id < 0) {
            WHISPER_LOG_ERROR("%s: failed to auto-detect language\n", __func__);
            return -3;
        }
        state->lang_id = lang_id;
        params.language = whisper_lang_str(lang_id);

        WHISPER_LOG_INFO("%s: auto-detected language: %s (p = %f)\n", __func__, params.language, probs[whisper_lang_id(params.language)]);
        if (params.detect_language) {
            return 0;
        }
    }

    std::vector<whisper_token> prompt_init = { whisper_token_sot(ctx), };
    if (whisper_is_multilingual(ctx)) {
        const int lang_id = whisper_lang_id(params.language);
        state->lang_id = lang_id;
        prompt_init.push_back(whisper_token_lang(ctx, lang_id));
        if (params.translate) {
            prompt_init.push_back(whisper_token_translate(ctx));
        } else {
            prompt_init.push_back(whisper_token_transcribe(ctx));
        }
    }
    if (params.no_timestamps) {
        prompt_init.push_back(whisper_token_not(ctx));
    }

    if (seek_end <= seek_start) {
        return 0;
    }

    // Step 4: VAD / Speech Chunk Length Sorting
    bool vad_sort_enabled = whisper_env().enable_vad_sort;
    std::vector<int> chunk_order = batched_chunk_order(state, seek_start, n_chunks, vad_sort_enabled);

    // [Wispher-Custom] контекст прошлого окна (как prompt_past whisper): лента делится на S непрерывных потоков, окна идут
    // в порядке «раунд j, поток k» (окно k*M + j), декодер берёт окно, когда предыдущее окно его потока готово — его текст
    // уходит в подсказку. WHISPER_CTX_TOKENS — токенов контекста (0 — выкл.; не больше -mc / n_max_text_ctx),
    // WHISPER_CTX_STREAMS — потоков (по умолчанию = слотов). С VAD SORT контекст не используется.
    static const int s_ctx_tok = getenv("WHISPER_CTX_TOKENS") ? atoi(getenv("WHISPER_CTX_TOKENS")) : 0;   // по умолчанию выкл.: +11% времени за -0.6 п. WER (A/B 2026-11-23)
    const int ctx_tokens = std::max(0, std::min(s_ctx_tok, params.n_max_text_ctx));
    std::vector<int> chunk_pred(n_chunks, -1);
    if (ctx_tokens > 0 && !vad_sort_enabled && n_chunks > 1) {
        static const int s_streams = getenv("WHISPER_CTX_STREAMS") ? atoi(getenv("WHISPER_CTX_STREAMS")) : 0;
        const int S = std::max(1, std::min(s_streams > 0 ? s_streams : B, n_chunks));
        const int M = (n_chunks + S - 1) / S;
        std::vector<int> glob_of(n_chunks, -1);
        int g = 0;
        for (int j = 0; j < M; ++j) {
            for (int k = 0; k < S; ++k) {
                const int r = k * M + j;
                if (r >= n_chunks) continue;
                chunk_order[g] = r;
                glob_of[r] = g;
                chunk_pred[g] = j > 0 ? glob_of[r - 1] : -1;
                ++g;
            }
        }
        GGML_ASSERT(g == n_chunks);
        vad_sort_enabled = true;   // порядок переставлен: сегменты сортируются по времени в конце
        fprintf(stderr, "[Wispher-Custom] контекст прошлого окна: %d токенов, потоков %d по %d окон\n", ctx_tokens, S, M);
    }

    // KV-кэши под B слотов
    if (const int rc = batched_prepare_kv(ctx, state, B)) {
        return rc;
    }


    // Initialize dedicated lightweight encoder state (state_enc, zero decode/kv VRAM allocation!)
    struct whisper_state * state_enc = whisper_init_state_encoder_only(ctx);
    if (!state_enc) {
        WHISPER_LOG_ERROR("%s: failed to init state_enc for pipeline\n", __func__);
        return -10;
    }

#if defined(GGML_USE_CUDA)
    const int dec_prio = whisper_env().stream_prio;
    if (!state->backends.empty() && ggml_backend_is_cuda(state->backends[0])) {
        ggml_backend_cuda_set_stream_priority(state->backends[0], dec_prio);
    }
    if (!state_enc->backends.empty() && ggml_backend_is_cuda(state_enc->backends[0])) {
        ggml_backend_cuda_set_stream_priority(state_enc->backends[0], 0);
    }
#endif

#if defined(GGML_USE_CUDA)
    const bool enc_fuse_off = whisper_env().enc_fuse_off;
    if (!enc_fuse_off && whisper_cuda_enc_supported() && state_enc->sched_encode.sched) {
        ggml_backend_sched_free(state_enc->sched_encode.sched);
        state_enc->sched_encode.sched = nullptr;
    }
#endif

    // Free unused encode compute buffer in state to eliminate VRAM duplication (~1291 MB saved!)
    const bool enc_fuse_off_state = whisper_env().enc_fuse_off;
    if (!enc_fuse_off_state && state->sched_encode.sched) {
        ggml_backend_sched_free(state->sched_encode.sched);
        state->sched_encode.sched = nullptr;
    }

    // [Wispher-Custom] Legacy staged-пайплайн удалён (решение 2026-11-11): batched-путь только непрерывный.
    if (!(ctx->params.flash_attn && ctx->params.use_gpu)) {
        WHISPER_LOG_ERROR("%s: batched pipeline requires flash_attn && use_gpu\n", __func__);
        whisper_free_state(state_enc);
        return -7;
    }

    // state_enc пишет прямо в кольцевой буфер state->kv_cross (0 байт лишней VRAM)
    // [Wispher-Custom] только тензоры и буфер: копия структуры целиком тянула вектор ячеек (~20 мс на старте)
    whisper_kv_cache_free(state_enc->kv_cross);
    state_enc->kv_cross.head   = state->kv_cross.head;
    state_enc->kv_cross.size   = state->kv_cross.size;
    state_enc->kv_cross.k      = state->kv_cross.k;
    state_enc->kv_cross.v      = state->kv_cross.v;
    state_enc->kv_cross.buffer = state->kv_cross.buffer;

    const bool can_fast_sample = (params.temperature == 0.0f && params.logits_filter_callback == nullptr && params.n_grammar_rules == 0);
    for (int j = 0; j < B; ++j) {
        auto & decoder = state->decoders[j];
        decoder.sequence.tokens.reserve(ctx->model.hparams.n_text_ctx);
        // [Wispher-Custom] векторы словаря нужны только медленной выборке на хосте (whisper_process_logits): 64 x 3 x 207 КБ
        // обнулялись на старте ~15 мс
        if (!can_fast_sample) {
            decoder.probs.resize(ctx->vocab.n_vocab);
            decoder.logits.resize(ctx->vocab.n_vocab);
            decoder.logprobs.resize(ctx->vocab.n_vocab);
        }
        decoder.rng = std::mt19937(j);
    }


    const int n_vocab = ctx->vocab.n_vocab;
    const auto & vocab = ctx->vocab;
    std::vector<uint8_t> base_suppressed = batched_build_suppressed(ctx, params);
    const int token_blank_id = batched_blank_token(ctx);


#ifdef GGML_USE_CUDA
    if (can_fast_sample && ggml_backend_is_cuda(state->backends[0])) {
        ggml_cuda_set_base_suppressed(base_suppressed.data(), base_suppressed.size());
    }
#endif

    BatchedSession session{ctx, state, state_enc, params, prompt_init, B, n_chunks, seek_start, seek_end,
                           vad_sort_enabled, chunk_order, n_vocab, base_suppressed, token_blank_id, can_fast_sample};
    session.chunk_pred = std::move(chunk_pred);
    session.ctx_tokens = vad_sort_enabled && !whisper_env().enable_vad_sort ? ctx_tokens : 0;

    auto cleanup_state_enc = [&]() {
        state_enc->kv_cross = {}; // общий кольцевой буфер принадлежит state, не освобождаем
        whisper_free_state(state_enc);
    };

    whisper_timeline("подготовка пакетного конвейера готова");
    if (n_chunks > 0) {
        if (!batched_decode_continuous(session)) {
            WHISPER_LOG_ERROR("%s: streaming continuous pipeline failed\n", __func__);
            cleanup_state_enc();
            return -8;
        }

        // Accumulate profiling timings from state_enc into state:
        state->t_encode_conv_us  += state_enc->t_encode_conv_us;
        state->t_encode_enc_us   += state_enc->t_encode_enc_us;
        state->t_encode_cross_us += state_enc->t_encode_cross_us;
        state->t_encode_us       += state_enc->t_encode_us;
        state->n_encode          += state_enc->n_encode;
    }

    whisper_timeline("конвейер завершён");
    cleanup_state_enc();
    whisper_timeline("состояние энкодера освобождено");
#if defined(GGML_USE_CUDA)
    whisper_cuda_preload_wait();   // фоновая предзагрузка блобов обязана закончиться до выхода
#endif

    if (vad_sort_enabled) {
        std::sort(result_all.begin(), result_all.end(), [](const whisper_segment & a, const whisper_segment & b) {
            if (a.t0 != b.t0) return a.t0 < b.t0;
            return a.t1 < b.t1;
        });
        if (params.new_segment_callback && !result_all.empty()) {
            params.new_segment_callback(ctx, state, (int)result_all.size(), params.new_segment_callback_user_data);
        }
        whisper_timeline("сегменты отсортированы и выведены");
    }

    if (params.progress_callback) {
        params.progress_callback(ctx, state, 100, params.progress_callback_user_data);
    }

    return 0;
}
