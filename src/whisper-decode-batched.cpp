// src/whisper-decode-batched.cpp
// [Wispher-Custom] Пакетный декодер: граф B слотов и шаг декодирования с GPU-сэмплером.
// Вынесено из whisper.cpp (шаг 5): код не менялся, кроме снятия static.

#include "whisper-internal.h"
#include "whisper-vram-audit.h"
#include "whisper-env.h"

struct ggml_cgraph * whisper_build_graph_decoder_batched(
         whisper_context & wctx,
         whisper_state   & wstate,
             const int     B,
             const int     n_past,
   struct ggml_context   * custom_ctx) {
    const auto & model   = wctx.model;
    const auto & hparams = model.hparams;

    auto & kv_self = wstate.kv_self;
    WHISPER_ASSERT(!!kv_self.buffer);

    const int n_state      = hparams.n_text_state;
    const int n_head       = hparams.n_text_head;
    const int n_layer      = hparams.n_text_layer;
    const int n_state_head = n_state / n_head;

    const int n_ctx_slot   = GGML_PAD(hparams.n_text_ctx, 256);
    const int n_ctx_total  = n_ctx_slot * B;

    const int n_audio_ctx     = wstate.exp_n_audio_ctx > 0 ? wstate.exp_n_audio_ctx : hparams.n_audio_ctx;
    const int n_audio_ctx_pad = GGML_PAD(n_audio_ctx, 256);

    struct ggml_context * ctx0 = custom_ctx;
    if (!ctx0) {
        struct ggml_init_params params = {
            /*.mem_size   =*/ wstate.sched_decode.meta.size(),
            /*.mem_buffer =*/ wstate.sched_decode.meta.data(),
            /*.no_alloc   =*/ true,
        };
        ctx0 = ggml_init(params);
    }

    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, WHISPER_MAX_NODES, false);
    const uint64_t k_buf_tag = (wstate.kv_cross.k && wstate.kv_cross.k->data) ?
        (((uint64_t)(uintptr_t)wstate.kv_cross.k->data >> 12) & 0xFFFFFFFFULL) : 0ULL;
    ggml_graph_set_uid(gf, 0xDECD000000000000ULL ^ (k_buf_tag << 16) ^ (uint64_t)B);

    struct ggml_tensor * embd = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, B);
    ggml_set_name(embd, "embd");
    ggml_set_input(embd);

    struct ggml_tensor * position = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, B);
    ggml_set_name(position, "position");
    ggml_set_input(position);

    const int n_text_ctx = hparams.n_text_ctx;
    struct ggml_tensor * KQ_mask = ggml_new_tensor_4d(ctx0, GGML_TYPE_F16, n_text_ctx, 1, 1, B);
    ggml_set_name(KQ_mask, "KQ_mask");
    ggml_set_input(KQ_mask);

    struct ggml_tensor * kv_row_indices = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, B);
    ggml_set_name(kv_row_indices, "kv_row_indices");
    ggml_set_input(kv_row_indices);

    const float KQscale = pow(float(n_state_head), -0.25);

    // token encoding + position encoding -> [n_state, B]
    struct ggml_tensor * cur =
        ggml_add(ctx0,
                ggml_get_rows(ctx0, model.d_te, embd),
                ggml_get_rows(ctx0, model.d_pe, position));

    struct ggml_tensor * inpL = cur;

    const size_t row_size_state = ggml_row_size(kv_self.k->type, n_state);
    const size_t row_size_head  = ggml_row_size(kv_self.k->type, n_state_head);
    const size_t slot_stride    = (size_t)n_ctx_slot * row_size_state;

    const size_t cross_row_size_state = ggml_row_size(wstate.kv_cross.k->type, n_state);
    const size_t cross_row_size_head  = ggml_row_size(wstate.kv_cross.k->type, n_state_head);
    const size_t cross_slot_stride    = (size_t)n_audio_ctx_pad * cross_row_size_state;

    const int n_kv = n_past + 1;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers_decoder[il];

        // norm
        {
            cur = ggml_norm(ctx0, inpL, hparams.eps);

            cur = ggml_add(ctx0,
                    ggml_mul(ctx0,
                        cur,
                        layer.attn_ln_0_w),
                    layer.attn_ln_0_b);
        }

        // self-attention
        {
            struct ggml_tensor * Qcur = ggml_mul_mat(ctx0,
                    layer.attn_q_w,
                    cur);

            Qcur = ggml_add(ctx0,
                        Qcur,
                        layer.attn_q_b);

            Qcur = ggml_scale(ctx0, Qcur, KQscale);

            struct ggml_tensor * Kcur = ggml_mul_mat(ctx0,
                    layer.attn_k_w,
                    cur);

            Kcur = ggml_scale(ctx0, Kcur, KQscale);

            struct ggml_tensor * Vcur = ggml_mul_mat(ctx0,
                    layer.attn_v_w,
                    cur);

            Vcur = ggml_add(ctx0,
                        Vcur,
                        layer.attn_v_b);

            const size_t layer_offset = (size_t)il * n_ctx_total * row_size_state;

            // store key and value to multi-slot memory via static set_rows
            {
                struct ggml_tensor * k_cache_l = ggml_view_2d(ctx0, kv_self.k, n_state, n_ctx_total, row_size_state, layer_offset);
                struct ggml_tensor * v_cache_l = ggml_view_2d(ctx0, kv_self.v, n_state, n_ctx_total, row_size_state, layer_offset);

                ggml_build_forward_expand(gf, ggml_set_rows(ctx0, k_cache_l, Kcur, kv_row_indices));
                ggml_build_forward_expand(gf, ggml_set_rows(ctx0, v_cache_l, Vcur, kv_row_indices));
            }

            // Q: permute [n_state_head, n_head, 1, B] -> [n_state_head, 1, n_head, B]
            struct ggml_tensor * Q =
                ggml_permute(ctx0,
                        ggml_reshape_4d(ctx0, Qcur, n_state_head, n_head, 1, B),
                        0, 2, 1, 3);

            // K, V: static full-context view [n_state_head, n_text_ctx, n_head, B]
            struct ggml_tensor * K =
                ggml_view_4d(ctx0, kv_self.k,
                        n_state_head, n_text_ctx, n_head, B,
                        row_size_state,
                        row_size_head,
                        slot_stride,
                        layer_offset);

            struct ggml_tensor * V =
                ggml_view_4d(ctx0, kv_self.v,
                        n_state_head, n_text_ctx, n_head, B,
                        row_size_state,
                        row_size_head,
                        slot_stride,
                        layer_offset);

            // Flash attention with static sequence dimension n_text_ctx and causal KQ_mask
            cur = ggml_flash_attn_ext(ctx0, Q, K, V, KQ_mask, 1.0f, 0.0f, 0.0f);
            cur = ggml_reshape_2d(ctx0, cur, n_state, B);
        }

        // projection
        {
            cur = ggml_mul_mat(ctx0,
                    layer.attn_ln_1_w,
                    cur);

            cur = ggml_add(ctx0,
                    cur,
                    layer.attn_ln_1_b);
        }

        // add input
        struct ggml_tensor * inpCA = ggml_add(ctx0, cur, inpL);

        // norm
        {
            cur = ggml_norm(ctx0, inpCA, hparams.eps);

            cur = ggml_add(ctx0,
                    ggml_mul(ctx0,
                        cur,
                        layer.cross_attn_ln_0_w),
                    layer.cross_attn_ln_0_b);
        }

        // cross-attention
        {
            struct ggml_tensor * Qcur = ggml_mul_mat(ctx0,
                    layer.cross_attn_q_w,
                    cur);

            Qcur = ggml_add(ctx0,
                        Qcur,
                        layer.cross_attn_q_b);

            struct ggml_tensor * Q =
                ggml_permute(ctx0,
                        ggml_reshape_4d(ctx0, Qcur, n_state_head, n_head, 1, B),
                        0, 2, 1, 3);

            const size_t cross_layer_offset = (size_t)il * WHISPER_MAX_CHUNKS * cross_slot_stride;

            struct ggml_tensor * Kcross =
                ggml_view_4d(ctx0, wstate.kv_cross.k,
                        n_state_head, n_audio_ctx_pad, n_head, B,
                        cross_row_size_head,
                        cross_row_size_head * n_audio_ctx_pad,
                        cross_slot_stride,
                        cross_layer_offset);

            struct ggml_tensor * Vcross =
                ggml_view_4d(ctx0, wstate.kv_cross.v,
                        n_state_head, n_audio_ctx_pad, n_head, B,
                        cross_row_size_head,
                        cross_row_size_head * n_audio_ctx_pad,
                        cross_slot_stride,
                        cross_layer_offset);

            cur = ggml_flash_attn_ext(ctx0, Q, Kcross, Vcross, nullptr, KQscale, 0.0f, 0.0f);
            cur = ggml_reshape_2d(ctx0, cur, n_state, B);
        }

        // projection
        {
            cur = ggml_mul_mat(ctx0,
                    layer.cross_attn_ln_1_w,
                    cur);

            cur = ggml_add(ctx0,
                    cur,
                    layer.cross_attn_ln_1_b);
        }

        // add input
        cur = ggml_add(ctx0, cur, inpCA);

        struct ggml_tensor * inpFF = cur;

        // feed-forward network
        {
            // norm
            {
                cur = ggml_norm(ctx0, inpFF, hparams.eps);

                cur = ggml_add(ctx0,
                        ggml_mul(ctx0,
                            cur,
                            layer.mlp_ln_w),
                        layer.mlp_ln_b);
            }

            // fully connected
            cur = ggml_mul_mat(ctx0,
                    layer.mlp_0_w,
                    cur);

            cur = ggml_add(ctx0,
                    cur,
                    layer.mlp_0_b);

            // GELU activation
            cur = ggml_gelu(ctx0, cur);

            // projection
            cur = ggml_mul_mat(ctx0,
                    layer.mlp_1_w,
                    cur);

            cur = ggml_add(ctx0,
                    cur,
                    layer.mlp_1_b);
        }

        inpL = ggml_add(ctx0, cur, inpFF);
    }

    cur = inpL;

    // norm
    {
        cur = ggml_norm(ctx0, cur, hparams.eps);

        cur = ggml_add(ctx0,
                ggml_mul(ctx0,
                    cur,
                    model.d_ln_w),
                model.d_ln_b);
    }

    // logits for all B sequences: [n_vocab, B]
    struct ggml_tensor * logits = ggml_mul_mat(ctx0, model.d_te, cur);

    ggml_build_forward_expand(gf, logits);

    ggml_free(ctx0);

    return gf;
}

#ifdef GGML_USE_CUDA
// [Wispher-Custom] число слотов кэша self своего декодера (0 — путь WDEC не активен: уплотнение слотов недоступно)
static int wdec_cache_slots(const whisper_context & wctx, const whisper_state & wstate) {
    static const char * f = getenv("WDEC_FILE");
    if (!f || !*f || !ggml_backend_is_cuda(wstate.backends[0]) || wstate.kv_self.k == nullptr || wstate.kv_cross.k == nullptr ||
        wstate.kv_self.k->type != GGML_TYPE_Q8_0 || wstate.kv_cross.k->type != GGML_TYPE_Q4_0) return 0;
    const auto & hp = wctx.model.hparams;
    const size_t slot = (size_t) GGML_PAD(hp.n_text_ctx, 256) * ggml_row_size(GGML_TYPE_Q8_0, hp.n_text_state);
    return (int) (ggml_nbytes(wstate.kv_self.k) / ((size_t) hp.n_text_layer * slot));
}
#endif

int whisper_batched_slot_compact_cap(whisper_context & wctx, whisper_state & wstate) {
#ifdef GGML_USE_CUDA
    static const bool off = getenv("WDEC_COMPACT") && atoi(getenv("WDEC_COMPACT")) == 0;
    return off ? 0 : wdec_cache_slots(wctx, wstate);
#else
    (void) wctx; (void) wstate;
    return 0;
#endif
}

void whisper_batched_move_slot(whisper_context & wctx, whisper_state & wstate, int src, int dst, int n_rows) {
#ifdef GGML_USE_CUDA
    const auto & hp = wctx.model.hparams;
    whisper_cuda_dec_move_slot(wstate.kv_self.k->data, wstate.kv_self.v->data, GGML_PAD(hp.n_text_ctx, 256),
                               wdec_cache_slots(wctx, wstate), hp.n_text_layer, src, dst, n_rows,
                               ggml_backend_cuda_get_stream(wstate.backends[0]));
#else
    (void) wctx; (void) wstate; (void) src; (void) dst; (void) n_rows;
#endif
}

bool whisper_decode_internal_batched(
        whisper_context     & wctx,
          whisper_state     & wstate,
    const whisper_token     * tokens,
              const int       B,
              const int       step_pos,
              const int       n_threads,
    ggml_abort_callback       abort_callback,
                       void * abort_callback_data,
              whisper_token * out_sampled,
              whisper_token * out_sampled_tid,
        const uint8_t       * slot_finished,
        const int32_t       * slot_positions,
        const int32_t       * slot_chunk_ids,
        const int32_t       * slot_ts_state,
        int                   max_initial_tid,
        int                   token_blank_id,
        const int32_t       * row_cslot) {
    const int64_t t_start_us = ggml_time_us();

    const auto & model   = wctx.model;
    const auto & hparams = model.hparams;
    const int n_vocab    = hparams.n_vocab;

    auto & sched = wstate.sched_decode.sched;

#ifdef GGML_USE_CUDA
    // [Wispher-Custom] свой шаг декодера W4A8 (WDEC_FILE=<блоб WD41>); WDEC_CHECK=<n> — первые n шагов считать оба пути и сверять логиты
    static const char * s_wdec_file  = getenv("WDEC_FILE");
    static const int    s_wdec_check = getenv("WDEC_CHECK") ? atoi(getenv("WDEC_CHECK")) : 0;
    static int          s_wdec_steps = 0;
    const bool wdec_on = s_wdec_file && *s_wdec_file && B <= 64 && ggml_backend_is_cuda(wstate.backends[0]) &&
                         wstate.kv_self.k->type == GGML_TYPE_Q8_0 && wstate.kv_cross.k->type == GGML_TYPE_Q4_0;
    auto wdec_run = [&](void * stream) -> const float * {
        static thread_local std::vector<int32_t> tok, pos;
        tok.resize(B); pos.resize(B);
        for (int b = 0; b < B; ++b) {
            tok[b] = (int32_t) tokens[b];
            pos[b] = slot_positions ? slot_positions[b] : step_pos;
        }
        const int n_audio_ctx     = wstate.exp_n_audio_ctx > 0 ? wstate.exp_n_audio_ctx : hparams.n_audio_ctx;
        const int n_audio_ctx_pad = GGML_PAD(n_audio_ctx, 256);
        whisper_cuda_dec_args a = {};
        a.B = B; a.tokens = tok.data(); a.positions = pos.data(); a.cslots = row_cslot;
        a.k_self = wstate.kv_self.k->data; a.v_self = wstate.kv_self.v->data;
        a.n_ctx_slot = GGML_PAD(hparams.n_text_ctx, 256);
        a.B_cache = wdec_cache_slots(wctx, wstate);
        a.k_cross = wstate.kv_cross.k->data; a.v_cross = wstate.kv_cross.v->data;
        a.cross_slot_stride = (size_t) n_audio_ctx_pad * ggml_row_size(wstate.kv_cross.k->type, hparams.n_text_state);
        a.n_audio_ctx_pad = n_audio_ctx_pad; a.S_cross = std::min(n_audio_ctx_pad, 1500);
        a.kq_scale = powf(float(hparams.n_text_state / hparams.n_text_head), -0.25f);
        a.eps = hparams.eps;
        a.stream = stream;
        return whisper_cuda_dec_step(s_wdec_file, &a);
    };
    if (wdec_on && s_wdec_check == 0) {
        void * st = ggml_backend_cuda_get_stream(wstate.backends[0]);
        if (slot_finished != nullptr)  ggml_cuda_set_slot_finished(slot_finished, B, st);
        if (slot_chunk_ids != nullptr) ggml_cuda_set_slot_chunk_id(slot_chunk_ids, B, st);
        const int64_t t_c0 = ggml_time_us();
        const float * lg = wdec_run(st);
        if (lg != nullptr) {
            if (out_sampled != nullptr) {
                ggml_cuda_fast_sample(lg, n_vocab, B, wctx.vocab.token_beg, token_blank_id >= 0, wctx.vocab.token_eot, token_blank_id,
                                      (int *) out_sampled, (int *) out_sampled_tid, st, slot_ts_state, max_initial_tid);
            } else {
                // Для автодетекта языка и других вызовов без сэмплера копируем логиты на хост
                wstate.logits.resize((size_t) B * n_vocab);
                whisper_cuda_d2h(wstate.logits.data(), lg, (size_t) B * n_vocab * sizeof(float), st);
            }
            wstate.t_dec_compute_us += ggml_time_us() - t_c0;
            wstate.t_decode_us += ggml_time_us() - t_start_us;
            wstate.n_decode += B;
            return !(abort_callback && abort_callback(abort_callback_data));
        }
    }
#endif

    const int64_t t_b0 = ggml_time_us();
    ggml_cgraph * gf = whisper_build_graph_decoder_batched(wctx, wstate, B, step_pos);
    const int64_t t_b1 = ggml_time_us();

    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        WHISPER_LOG_ERROR("%s: failed to allocate batched decoder graph\n", __func__);
        return false;
    }
    const int64_t t_a1 = ggml_time_us();

    // set the inputs asynchronously if on CUDA device buffer, otherwise fallback to standard set
    ggml_backend_t backend0 = wstate.backends[0];
    const bool is_cuda = ggml_backend_is_cuda(backend0);

#ifdef GGML_USE_CUDA
    void * dec_stream = is_cuda ? ggml_backend_cuda_get_stream(backend0) : nullptr;
    if (is_cuda && slot_finished != nullptr) {
        ggml_cuda_set_slot_finished(slot_finished, B, dec_stream);
    }
    if (is_cuda && slot_chunk_ids != nullptr) {
        ggml_cuda_set_slot_chunk_id(slot_chunk_ids, B, dec_stream);
    }
#endif

    auto set_tensor_fast = [&](struct ggml_tensor * t, const void * data, size_t size) {
        if (t == nullptr) return;
        ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
        ggml_backend_buffer_type_t buft = buf ? ggml_backend_buffer_get_type(buf) : nullptr;
        if (is_cuda && buft == ggml_backend_cuda_buffer_type(0)) {
            ggml_backend_tensor_set_async(backend0, t, data, 0, size);
        } else {
            ggml_backend_tensor_set(t, data, 0, size);
        }
    };

    {
        struct ggml_tensor * embd = ggml_graph_get_tensor(gf, "embd");
        WHISPER_ASSERT(embd != nullptr);
        static thread_local std::vector<int32_t> s_tok_data;
        s_tok_data.resize(B);
        for (int i = 0; i < B; ++i) {
            s_tok_data[i] = (int32_t) tokens[i];
        }
        set_tensor_fast(embd, s_tok_data.data(), B * sizeof(int32_t));
    }

    {
        struct ggml_tensor * position = ggml_graph_get_tensor(gf, "position");
        WHISPER_ASSERT(position != nullptr);
        static thread_local std::vector<int32_t> s_pos_data;
        s_pos_data.resize(B);
        if (slot_positions != nullptr) {
            memcpy(s_pos_data.data(), slot_positions, B * sizeof(int32_t));
        } else {
            s_pos_data.assign(B, (int32_t) step_pos);
        }
        set_tensor_fast(position, s_pos_data.data(), B * sizeof(int32_t));
    }

    {
        struct ggml_tensor * kv_row_indices = ggml_graph_get_tensor(gf, "kv_row_indices");
        if (kv_row_indices != nullptr) {
            const int n_ctx_slot = GGML_PAD(hparams.n_text_ctx, 256);
            static thread_local std::vector<int32_t> s_row_indices;
            s_row_indices.resize(B);
            if (slot_positions != nullptr) {
                for (int b = 0; b < B; ++b) {
                    s_row_indices[b] = b * n_ctx_slot + slot_positions[b];
                }
            } else {
                for (int b = 0; b < B; ++b) {
                    s_row_indices[b] = b * n_ctx_slot + step_pos;
                }
            }
            set_tensor_fast(kv_row_indices, s_row_indices.data(), B * sizeof(int32_t));
        }
    }

    {
        struct ggml_tensor * KQ_mask = ggml_graph_get_tensor(gf, "KQ_mask");
        if (KQ_mask != nullptr) {
            const int n_text_ctx = hparams.n_text_ctx;
            static thread_local std::vector<ggml_fp16_t> s_mask_data;
            const size_t total_mask_elems = (size_t)n_text_ctx * B;
            const ggml_fp16_t h_zero = ggml_fp32_to_fp16(0.0f);
            const ggml_fp16_t h_ninf = ggml_fp32_to_fp16(-65504.0f);

            if (s_mask_data.size() != total_mask_elems) {
                s_mask_data.assign(total_mask_elems, h_ninf);
            }

            if (slot_positions != nullptr) {
                for (int b = 0; b < B; ++b) {
                    const int pos_b = slot_positions[b];
                    if (pos_b == 0) {
                        for (int j = 0; j < n_text_ctx; ++j) {
                            s_mask_data[b * n_text_ctx + j] = (j == 0) ? h_zero : h_ninf;
                        }
                    } else if (pos_b < n_text_ctx) {
                        s_mask_data[b * n_text_ctx + pos_b] = h_zero;
                    }
                }
            } else {
                if (step_pos == 0) {
                    s_mask_data.assign(total_mask_elems, h_ninf);
                    for (int b = 0; b < B; ++b) {
                        s_mask_data[b * n_text_ctx + 0] = h_zero;
                    }
                } else {
                    for (int b = 0; b < B; ++b) {
                        if (step_pos < n_text_ctx) {
                            s_mask_data[b * n_text_ctx + step_pos] = h_zero;
                        }
                    }
                }
            }
            set_tensor_fast(KQ_mask, s_mask_data.data(), total_mask_elems * sizeof(ggml_fp16_t));
        }
    }

    struct ggml_tensor * logits = ggml_graph_node(gf, -1);

    const int64_t t_c0 = ggml_time_us();
    if (!ggml_graph_compute_helper(sched, gf, n_threads)) {
        WHISPER_LOG_ERROR("%s: failed to compute batched decoder graph\n", __func__);
        return false;
    }
    const int64_t t_c1 = ggml_time_us();

#ifdef GGML_USE_CUDA
    if (wdec_on && s_wdec_check > 0 && s_wdec_steps < s_wdec_check) {   // сверка логитов своего пути с ggml-путём
        void * st = ggml_backend_cuda_get_stream(wstate.backends[0]);
        const float * lg = wdec_run(st);
        if (lg != nullptr) {
            std::vector<float> ref((size_t) B * n_vocab), our((size_t) B * n_vocab);
            ggml_backend_tensor_get(logits, ref.data(), 0, ref.size() * sizeof(float));
            whisper_cuda_d2h(our.data(), lg, our.size() * sizeof(float), st);
            double rel_sum = 0.0, rel_max = 0.0; int agree = 0, live = 0;
            for (int b = 0; b < B; ++b) {
                if (slot_finished && slot_finished[b]) continue;
                const float * r = ref.data() + (size_t) b * n_vocab, * o = our.data() + (size_t) b * n_vocab;
                double num = 0.0, den = 0.0, mr = 0.0, mo = 0.0; int ar = 0, ao = 0;
                for (int v = 0; v < n_vocab; ++v) { mr += r[v]; mo += o[v]; }
                mr /= n_vocab; mo /= n_vocab;   // сдвиг логитов на константу не меняет softmax — сверяем центрированные
                for (int v = 0; v < n_vocab; ++v) {
                    const double d = ((double) o[v] - mo) - ((double) r[v] - mr);
                    num += d * d; den += ((double) r[v] - mr) * ((double) r[v] - mr);
                    if (r[v] > r[ar]) ar = v;
                    if (o[v] > o[ao]) ao = v;
                }
                const double rel = std::sqrt(num / std::max(den, 1e-30));
                rel_sum += rel; rel_max = std::max(rel_max, rel); agree += ar == ao; ++live;
            }
            fprintf(stderr, "[Wispher-Custom] WDEC_CHECK шаг %d (B=%d, живых %d): отн. RMS логитов ср %.4f макс %.4f, argmax совпал %d/%d\n",
                    s_wdec_steps, B, live, live ? rel_sum / live : 0.0, rel_max, agree, live);
        }
        ++s_wdec_steps;
    }
#endif

    const int64_t t_g0 = ggml_time_us();
#ifdef GGML_USE_CUDA
    if (out_sampled != nullptr && ggml_backend_is_cuda(wstate.backends[0])) {
        void * dec_stream = ggml_backend_cuda_get_stream(wstate.backends[0]);
        ggml_cuda_fast_sample((const float *)logits->data, n_vocab, B, wctx.vocab.token_beg, token_blank_id >= 0,
                              wctx.vocab.token_eot, token_blank_id, (int *)out_sampled, (int *)out_sampled_tid, dec_stream,
                              slot_ts_state, max_initial_tid);
    } else
#endif
    {
        // copy logits for all B sequences into wstate.logits in one unified transfer
        wstate.logits.resize(B * n_vocab);
        ggml_backend_tensor_get(logits, wstate.logits.data(), 0, B * n_vocab * sizeof(float));
    }
    const int64_t t_g1 = ggml_time_us();

    wstate.t_dec_build_us   += (t_b1 - t_b0);
    wstate.t_dec_alloc_us   += (t_a1 - t_b1);
    wstate.t_dec_compute_us += (t_c1 - t_c0);
    wstate.t_dec_get_us     += (t_g1 - t_g0);

    wstate.t_decode_us += ggml_time_us() - t_start_us;
    wstate.n_decode += B;

    return !(abort_callback && abort_callback(abort_callback_data));
}
