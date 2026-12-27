// src/whisper-encode-batched.cpp
// [Wispher-Custom] Пакетное кодирование чанков: свёртка + fused INT8/W4 энкодер + cross-проекция в кольцевой kv_cross.
// Вынесено из whisper.cpp (шаг 5): код не менялся, кроме снятия static.

#include "whisper-internal.h"
#include "whisper-vram-audit.h"
#include "whisper-env.h"

bool whisper_encode_internal_batch(
        whisper_context   & wctx,
          whisper_state   & wstate,
    const whisper_mel     & mel_inp,
              const int     seek_start,
              const int     c_start,
              const int     B_chunk,
              const int     n_threads,
    ggml_abort_callback     abort_callback,
                   void   * abort_callback_data,
                    int     slot_base = 0,
            const int   * chunk_order = nullptr) {
    const int64_t t_start_us = ggml_time_us();

    const int n_ctx = wstate.exp_n_audio_ctx > 0 ? wstate.exp_n_audio_ctx : wctx.model.hparams.n_audio_ctx;
    const int n_state = wctx.model.hparams.n_audio_state;
    const size_t chunk_bytes = (size_t)n_ctx * n_state * sizeof(float);

    const bool use_cuda_fused_pipe = whisper_conv_cuda_fusable(wctx, wstate)
#if defined(GGML_USE_CUDA)
        && (!whisper_env().enc_fuse_off) && whisper_cuda_enc_supported()
#endif
        ;

    void * enc_stream = (wstate.backends.empty() ? nullptr : ggml_backend_cuda_get_stream(wstate.backends[0]));
    float * d_conv_ptr = nullptr;
    float * d_enc_ptr  = nullptr;
    ggml_cgraph * gf_enc = nullptr;
    auto & sched_enc = wstate.sched_encode.sched;

#if defined(GGML_USE_CUDA)
    if (use_cuda_fused_pipe) {
        if (!whisper_cuda_enc_get_io_buffers(B_chunk, &d_conv_ptr, &d_enc_ptr, enc_stream)) {
            return false;
        }
    } else
#endif
    {
        gf_enc = whisper_build_graph_encoder(wctx, wstate, B_chunk, /*input_tensor=*/true);
        if (!sched_enc || !ggml_backend_sched_alloc_graph(sched_enc, gf_enc)) {
            WHISPER_LOG_ERROR("%s: failed to alloc encoder graph for B=%d\n", __func__, B_chunk);
            return false;
        }
        struct ggml_tensor * embd_conv_inp = ggml_graph_get_tensor(gf_enc, "embd_conv");
        WHISPER_ASSERT(embd_conv_inp != nullptr);
        d_conv_ptr = (float *)embd_conv_inp->data;
        d_enc_ptr  = (float *)wstate.embd_enc->data;
    }

    // 2. Conv: compute Conv1D for each of the B_chunk chunks
    const int64_t t_c0 = ggml_time_us();
    const bool use_cuda_conv = whisper_conv_cuda_fusable(wctx, wstate);

    if (use_cuda_conv && mel_inp.d_data && B_chunk <= 128) {
        // [Wispher-Custom] mel на GPU: окна собираются ядром прямо из него
        const auto & model = wctx.model;
        int offs[128];
        for (int b = 0; b < B_chunk; ++b) {
            const int chunk_idx = chunk_order ? chunk_order[c_start + b] : (c_start + b);
            offs[b] = seek_start + chunk_idx * 3000;
        }
        if (!whisper_cuda_conv1d_fused_dev(mel_inp.d_data, mel_inp.n_len, offs,
                model.e_conv_1_w->data, (const float *)model.e_conv_1_b->data,
                model.e_conv_2_w->data, (const float *)model.e_conv_2_b->data,
                d_conv_ptr, n_ctx, B_chunk, enc_stream)) {
            return false;
        }
    } else if (use_cuda_conv) {
        whisper_mel_ensure_host(const_cast<whisper_mel &>(mel_inp));
        const auto & model = wctx.model;

        const size_t chunk_mel_elems = (size_t)mel_inp.n_mel * 2 * n_ctx;
        float * pinned_all = whisper_cuda_conv1d_mel_staging((size_t)WHISPER_MAX_CHUNKS * chunk_mel_elems * sizeof(float));
        float * dst_all    = pinned_all ? (pinned_all + (size_t)slot_base * chunk_mel_elems) : nullptr;
        if (!dst_all) {
            wstate.inp_mel.resize((size_t)B_chunk * chunk_mel_elems);
            dst_all = wstate.inp_mel.data();
        }

        #pragma omp parallel for schedule(static)
        for (int b = 0; b < B_chunk; ++b) {
            const int chunk_idx = chunk_order ? chunk_order[c_start + b] : (c_start + b);
            const int mel_offset = seek_start + chunk_idx * 3000;
            const int i0 = std::min(mel_offset,           mel_inp.n_len);
            const int i1 = std::min(mel_offset + 2*n_ctx, mel_inp.n_len);

            float * dst_b = dst_all + (size_t)b * chunk_mel_elems;
            memset(dst_b, 0, chunk_mel_elems * sizeof(float));

            if (i1 > i0) {
                const size_t copy_bytes = (size_t)(i1 - i0) * sizeof(float);
                for (int j = 0; j < mel_inp.n_mel; ++j) {
                    memcpy(dst_b + j * 2 * n_ctx, &mel_inp.data[j * mel_inp.n_len + i0], copy_bytes);
                }
            }
        }

        whisper_cuda_conv1d_fused(
            dst_all,
            model.e_conv_1_w->data,
            (const float *)model.e_conv_1_b->data,
            model.e_conv_2_w->data,
            (const float *)model.e_conv_2_b->data,
            d_conv_ptr,
            n_ctx,
            B_chunk,
            enc_stream);
    } else {
        whisper_mel_ensure_host(const_cast<whisper_mel &>(mel_inp));   // [Wispher-Custom] mel мог остаться на GPU
        for (int b = 0; b < B_chunk; ++b) {
            if (abort_callback && abort_callback(abort_callback_data)) {
                return false;
            }
            const int chunk_idx = chunk_order ? chunk_order[c_start + b] : (c_start + b);
            const int mel_offset = seek_start + chunk_idx * 3000;

            auto & sched_c = wstate.sched_conv.sched;
            ggml_cgraph * gf_conv = whisper_build_graph_conv(wctx, wstate, 1);

            if (!ggml_backend_sched_alloc_graph(sched_c, gf_conv)) {
                return false;
            }

            struct ggml_tensor * mel = ggml_graph_get_tensor(gf_conv, "mel");

            wstate.inp_mel.resize(ggml_nelements(mel));
            float * dst = wstate.inp_mel.data();
            memset(dst, 0, ggml_nbytes(mel));

            const int i0 = std::min(mel_offset, mel_inp.n_len);
            const int i1 = std::min(mel_offset + 2 * n_ctx, mel_inp.n_len);

            if (i1 > i0) {
                const size_t copy_bytes = (size_t)(i1 - i0) * sizeof(float);
                for (int j = 0; j < mel_inp.n_mel; ++j) {
                    memcpy(dst + j * 2 * n_ctx, &mel_inp.data[j * mel_inp.n_len + i0], copy_bytes);
                }
            }

            ggml_backend_tensor_set(mel, wstate.inp_mel.data(), 0, ggml_nelements(mel) * sizeof(float));

            if (!ggml_graph_compute_helper(sched_c, gf_conv, n_threads)) {
                return false;
            }

            // Copy wstate.embd_conv to d_conv_ptr slice b
            char * dst_ptr = (char *)d_conv_ptr + b * chunk_bytes;
#if defined(GGML_USE_CUDA)
            ggml_cuda_memcpy_d2d(dst_ptr, wstate.embd_conv->data, chunk_bytes);
#else
            memcpy(dst_ptr, wstate.embd_conv->data, chunk_bytes);
#endif
        }
    }
    const int64_t t_c_done = ggml_time_us();
    wstate.t_encode_conv_us += t_c_done - t_c0;

    // 3. Encoder: compute all 32 layers for B_chunk
    const int64_t t_e0 = ggml_time_us();
#if defined(GGML_USE_CUDA)
    bool fused_enc_ok = false;
    static const bool enc_fuse_off = whisper_env().enc_fuse_off;
    if (use_cuda_conv && !enc_fuse_off && whisper_cuda_enc_supported()) {
        const auto & model = wctx.model;
        const int n_layers = model.hparams.n_audio_layer;

        const void *  layers_w_qkv[64] = {nullptr};
        const void *  layers_w_o[64]   = {nullptr};
        const void *  layers_w_0[64]   = {nullptr};
        const void *  layers_w_1[64]   = {nullptr};
        const float * layers_b_qkv[64] = {nullptr};
        const float * layers_b_o[64]   = {nullptr};
        const float * layers_b_0[64]   = {nullptr};
        const float * layers_b_1[64]   = {nullptr};
        const void *  layers_ln1_w[64] = {nullptr};
        const void *  layers_ln1_b[64] = {nullptr};
        const void *  layers_ln2_w[64] = {nullptr};
        const void *  layers_ln2_b[64] = {nullptr};

        for (int il = 0; il < n_layers; ++il) {
            const auto & layer = model.layers_encoder[il];
            layers_w_qkv[il] = layer.attn_qkv_w ? layer.attn_qkv_w->data : nullptr;
            layers_w_o[il]   = layer.attn_ln_1_w ? layer.attn_ln_1_w->data : nullptr;
            layers_w_0[il]   = layer.mlp_0_w ? layer.mlp_0_w->data : nullptr;
            layers_w_1[il]   = layer.mlp_1_w ? layer.mlp_1_w->data : nullptr;

            layers_b_qkv[il] = layer.attn_qkv_b ? (const float *)layer.attn_qkv_b->data : nullptr;
            layers_b_o[il]   = layer.attn_ln_1_b ? (const float *)layer.attn_ln_1_b->data : nullptr;
            layers_b_0[il]   = layer.mlp_0_b ? (const float *)layer.mlp_0_b->data : nullptr;
            layers_b_1[il]   = layer.mlp_1_b ? (const float *)layer.mlp_1_b->data : nullptr;

            layers_ln1_w[il] = layer.attn_ln_0_w ? layer.attn_ln_0_w->data : nullptr;
            layers_ln1_b[il] = layer.attn_ln_0_b ? layer.attn_ln_0_b->data : nullptr;
            layers_ln2_w[il] = layer.mlp_ln_w ? layer.mlp_ln_w->data : nullptr;
            layers_ln2_b[il] = layer.mlp_ln_b ? layer.mlp_ln_b->data : nullptr;
        }

        const int64_t t_enc0 = ggml_time_us();
        fused_enc_ok = whisper_cuda_encoder_fused_run(
            n_layers,
            layers_w_qkv, layers_w_o, layers_w_0, layers_w_1,
            layers_b_qkv, layers_b_o, layers_b_0, layers_b_1,
            layers_ln1_w, layers_ln1_b, layers_ln2_w, layers_ln2_b,
            d_conv_ptr,
            (const float *)model.e_pe->data,
            d_enc_ptr,
            (const float *)model.e_ln_w->data,
            (const float *)model.e_ln_b->data,
            model.hparams.eps,
            enc_stream,
            B_chunk);
        const int64_t t_enc1 = ggml_time_us();
        if (fused_enc_ok && (wstate.n_encode < 5 || wstate.n_encode % 50 == 0)) {
            WHISPER_LOG_INFO("%s: fused CUDA Encoder (batch %d, chunks %d..%d) executed in %.2f ms (%.2f ms/chunk)\n",
                __func__, B_chunk, wstate.n_encode, wstate.n_encode + B_chunk - 1,
                (t_enc1 - t_enc0) / 1000.0f, (t_enc1 - t_enc0) / 1000.0f / B_chunk);
        }
    }

    if (fused_enc_ok) {
        if (sched_enc) ggml_backend_sched_reset(sched_enc);
    } else {
        if (!gf_enc || !ggml_graph_compute_helper(sched_enc, gf_enc, n_threads)) {
            return false;
        }
    }
#else
    if (!ggml_graph_compute_helper(sched_enc, gf_enc, n_threads)) {
        return false;
    }
#endif
    const int64_t t_e_comp = ggml_time_us();
    wstate.t_encode_enc_us += t_e_comp - t_e0;

    // 4. Cross: compute cross projections for B_chunk
    {
        const int64_t t_x0 = ggml_time_us();
        bool fused_cross_ok = false;
#if defined(GGML_USE_CUDA)
        static const bool cross_fuse_off = whisper_env().cross_fuse_off;
        // [Wispher-Custom] fused cross-проекция обрабатывает ровно 4 слоя декодера (WHISPER_DIM_N_DEC_LAYER); иначе — штатный граф
        if (!cross_fuse_off && ggml_backend_is_cuda(wstate.backends[0]) && wctx.params.flash_attn && whisper_cuda_enc_supported() && wctx.model.hparams.n_text_layer <= 4) {
            const auto & model = wctx.model;
            const int n_layers = model.hparams.n_text_layer;
            const void *  cross_w_k[16] = {nullptr};
            const void *  cross_w_v[16] = {nullptr};
            const float * cross_b_v[16] = {nullptr};
            for (int il = 0; il < n_layers && il < 16; ++il) {
                cross_w_k[il] = model.layers_decoder[il].cross_attn_k_w ? model.layers_decoder[il].cross_attn_k_w->data : nullptr;
                cross_w_v[il] = model.layers_decoder[il].cross_attn_v_w ? model.layers_decoder[il].cross_attn_v_w->data : nullptr;
                cross_b_v[il] = model.layers_decoder[il].cross_attn_v_b ? (const float *)model.layers_decoder[il].cross_attn_v_b->data : nullptr;
            }
            fused_cross_ok = whisper_cuda_cross_proj_fused(
                d_enc_ptr,
                cross_w_k,
                cross_w_v,
                cross_b_v,
                wstate.kv_cross.k->data,
                wstate.kv_cross.v->data,
                B_chunk,
                slot_base,
                WHISPER_MAX_CHUNKS,
                enc_stream,
                (int)wstate.kv_cross.k->type);
            const int64_t t_x1 = ggml_time_us();
            if (fused_cross_ok) {
                wstate.t_encode_cross_us += t_x1 - t_x0;
                if (wstate.n_encode < 5 || wstate.n_encode % 50 == 0) {
                    WHISPER_LOG_INFO("%s: [CROSS FUSED] (batch %d, chunks %d..%d) executed in %.2f ms (%.2f ms/chunk)\n",
                        __func__, B_chunk, wstate.n_encode, wstate.n_encode + B_chunk - 1,
                        (t_x1 - t_x0) / 1000.0f, (t_x1 - t_x0) / 1000.0f / B_chunk);
                }
            }
        }
#endif
        if (!fused_cross_ok) {
            auto & sched_x = wstate.sched_cross.sched;
            const int64_t t_x0_sched = ggml_time_us();
            ggml_cgraph * gf_cross = whisper_build_graph_cross(wctx, wstate, slot_base, B_chunk);
            const int64_t t_x_b = ggml_time_us();

            if (!ggml_backend_sched_alloc_graph(sched_x, gf_cross)) {
                return false;
            }
            const int64_t t_x_a = ggml_time_us();

            if (!ggml_graph_compute_helper(sched_x, gf_cross, n_threads)) {
                return false;
            }
            const int64_t t_x_c = ggml_time_us();

#if defined(GGML_USE_CUDA)
            if (ggml_backend_is_cuda(wstate.backends[0]) && wctx.params.flash_attn) {
                for (int il = 0; il < wctx.model.hparams.n_text_layer; ++il) {
                    char k_name[32], v_name[32];
                    snprintf(k_name, sizeof(k_name), "Kcross_%d", il);
                    snprintf(v_name, sizeof(v_name), "Vcross_%d", il);
                    struct ggml_tensor * Kcross = ggml_graph_get_tensor(gf_cross, k_name);
                    struct ggml_tensor * Vcross = ggml_graph_get_tensor(gf_cross, v_name);
                    WHISPER_ASSERT(Kcross && Vcross);
                    whisper_cuda_cross_transpose_store(
                        (const float *)Kcross->data,
                        (const float *)Vcross->data,
                        wstate.kv_cross.k->data,
                        wstate.kv_cross.v->data,
                        B_chunk, slot_base, il, WHISPER_MAX_CHUNKS,
                        nullptr);
                }
            }
#endif
            const int64_t t_x_comp = ggml_time_us();
            WHISPER_LOG_INFO("[CROSS MICRO] build=%.2f ms, alloc=%.2f ms, compute=%.2f ms, transpose_store=%.2f ms (total=%.2f ms)\n",
                (t_x_b - t_x0_sched)/1e3, (t_x_a - t_x_b)/1e3, (t_x_c - t_x_a)/1e3, (t_x_comp - t_x_c)/1e3, (t_x_comp - t_x0_sched)/1e3);
            wstate.t_encode_cross_us += t_x_comp - t_x0_sched;
        }
    }

    const int64_t t_cross_done_us = ggml_time_us();

    if (wstate.n_encode < 16) {
        WHISPER_LOG_INFO("[ENC MICRO batch %d chunks %d..%d] graph_alloc=%.2f ms, conv=%.2f ms, enc=%.2f ms, cross=%.2f ms (total=%.2f ms)\n",
            B_chunk, c_start, c_start + B_chunk - 1,
            (t_c0 - t_start_us)/1000.0f,
            (t_c_done - t_c0)/1000.0f,
            (t_e_comp - t_e0)/1000.0f,
            (t_cross_done_us - t_e_comp)/1000.0f,
            (t_cross_done_us - t_start_us)/1000.0f);
    }

    wstate.t_encode_us += t_cross_done_us - t_start_us;
    wstate.n_encode += B_chunk;

    return !(abort_callback && abort_callback(abort_callback_data));
}

bool whisper_encode_internal_batched(
        whisper_context   & wctx,
          whisper_state   & wstate,
    const whisper_mel     & mel_inp,
              const int     seek_start,
              const int     c_start,
              const int     B_cur,
              const int     n_threads,
    ggml_abort_callback     abort_callback,
                   void   * abort_callback_data,
            const int   * chunk_order,
                  int     slot_base_offset) {
    const int64_t t_start_us = ggml_time_us();

    const int B_enc = whisper_env().enc_batch > 0 ? std::min((int) WHISPER_MAX_ENCODER_BATCH, whisper_env().enc_batch) : (int) WHISPER_MAX_ENCODER_BATCH;

    for (int b_start = 0; b_start < B_cur; b_start += B_enc) {
        if (abort_callback && abort_callback(abort_callback_data)) {
            return false;
        }
        const int K = std::min(B_enc, B_cur - b_start);
        if (!whisper_encode_internal_batch(wctx, wstate, mel_inp, seek_start, c_start + b_start, K, n_threads, abort_callback, abort_callback_data, slot_base_offset + b_start, chunk_order)) {
            WHISPER_LOG_ERROR("%s: failed to encode sub-batch at chunk %d (size %d, slot %d)\n", __func__, c_start + b_start, K, b_start);
            return false;
        }
    }

    WHISPER_LOG_INFO("%s: B=%d encoded in %.2f ms (%.2f ms/chunk, B_enc=%d)\n",
        __func__, B_cur, (ggml_time_us() - t_start_us) * 1e-3,
        (ggml_time_us() - t_start_us) * 1e-3 / std::max(1, B_cur), B_enc);

#if defined(GGML_USE_CUDA)
    if (!wstate.backends.empty() && ggml_backend_is_cuda(wstate.backends[0])) {
        void * enc_stream = ggml_backend_cuda_get_stream(wstate.backends[0]);
        if (enc_stream) {
            whisper_cuda_stream_sync(enc_stream);
        } else {
            ggml_backend_synchronize(wstate.backends[0]);
        }
    }
#endif

    return true;
}
