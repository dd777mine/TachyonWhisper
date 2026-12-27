#pragma once
// [Wispher-Custom] whisper/encoder/enc_layer.cuh — драйвер слоя: диспетчеризация GEMM/квантизации/attention, профилирование
// Включается ТОЛЬКО из whisper-encoder.cu (единая единица трансляции: тот же код ядер, что и до разбиения).

static double s_enc_prof_ln_ms    = 0.0;
static double s_enc_prof_quant_ms = 0.0;
static double s_enc_prof_gemm_ms  = 0.0;
static double s_enc_prof_gemm_qkv_ms = 0.0;
static double s_enc_prof_gemm_o_ms   = 0.0;
static double s_enc_prof_gemm_fc1_ms = 0.0;
static double s_enc_prof_gemm_fc2_ms = 0.0;
static double s_enc_prof_attn_ms  = 0.0;
static int    s_enc_prof_layers   = 0;

static cudaError_t wenc_layer(whisper_cuda_enc_ctx * c, const whisper_cuda_enc_layer_w * w,
                              float eps, cudaStream_t stream, int il)
{
    const int M = c->M, K = w->K;
    cudaError_t e;
    if (wenc_w4a4_on(il)) return wenc_layer_w4a4(c, w, eps, stream, il);   // [Wispher-Custom] боевой W4A4 (WENC_W4A4_FILE)

    static const bool s_enc_layer_prof = getenv("WHISPER_ENC_LAYER_PROF") != nullptr;
    cudaEvent_t ev[13];
    if (s_enc_layer_prof) {
        for (int i = 0; i < 13; ++i) cudaEventCreate(&ev[i]);
        cudaEventRecord(ev[0], stream);
    }

    const bool use_w4_qkv = (w->w4_qkv != nullptr);
    const bool use_w4_o   = (w->w4_o   != nullptr);
    const bool use_w4_fc1 = (w->w4_0   != nullptr);
    const bool use_w4_fc2 = (w->w4_1   != nullptr);
    const int B_chunk = M / 1500;
    static const bool s_norm_trace = (getenv("WHISPER_NORM_TRACE") != nullptr);
    if (s_norm_trace && (il == 0 || il == 1 || il == 8 || il == 16 || il == 31)) {
        cudaStreamSynchronize(stream);
        std::vector<half> hs(K);
        cudaMemcpy(hs.data(), c->s, K * sizeof(half), cudaMemcpyDeviceToHost);
        double l2 = 0.0;
        for (int k = 0; k < K; ++k) {
            double v = __half2float(hs[k]);
            l2 += v * v;
        }
        fprintf(stderr, "[NORM TRACE] Layer %2d S_norm = %8.3f (RMS=%.4f)\n", il, sqrt(l2), sqrt(l2 / K));
    }

    const int mt_cnt = (M + 7) / 8;
    dim3 ln_grid((M + 7) / 8);
    dim3 ln_blk(32, 8);

    // [Wispher-Custom] строчный GEMM (масштаб активаций на строку): QKV, Out, FC1. FC2 — групповой W4P (вход GELU требует групп).
    static const bool s_row = (getenv("WENC_NO_ROW") == nullptr);
    const size_t w4p_slot_k = (size_t)K * K / 256 * 144;

    // 1. QKV
    if (w->w4p_qkv && s_row) {
        wenc_ln_quant_act_fused_kernel<1280, 128><<<mt_cnt, dim3(32, 8), 0, stream>>>(
            c->s, nullptr, c->Af, nullptr, c->Ascale, w->ln1_w, w->ln1_b, w->ln_is_f16, eps, M, c->arow);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
        if (s_enc_layer_prof) { cudaEventRecord(ev[1], stream); cudaEventRecord(ev[2], stream); }
        const void * wq[3] = { (const char *)w->w_qkv, (const char *)w->w_qkv + w4p_slot_k, (const char *)w->w_qkv + 2 * w4p_slot_k };
        wenc_gemm_row_prep(wq, 3, K, K, c->w8, c->snb, stream);
        wenc_calib_act(il, 0, c->Af, c->arow, nullptr, M, K, stream);                       // [Wispher-Custom] калибровка GPTQ
        if (wenc_h4_mask() & 1)  wenc_h4_act(c->Af, c->arow, nullptr, M, K, stream);       // [Wispher-Custom] эмуляция W4A4
        if (wenc_h4w_mask() & 1) wenc_h4_w(c->w8, c->snb, 3 * K, K, stream);
        if (wenc_w4g_mask() & 1) { const int kq[3] = { 0, 1, 2 }; wenc_w4g_weights(il, kq, 3, c->w8, c->snb, stream); }   // W4A4 g128
        if (wenc_a4g_mask() & 1) wenc_w4g_act(c->Af, c->arow, nullptr, nullptr, M, K, true, stream);
        e = wenc_gemm_row_launch<WENC_MODE_ACT>(c->Af, c->arow, c->w8, c->snb, w->b_qkv, nullptr, c->qkv, M, 3 * K, K, 3 * K, stream);
        if (e != cudaSuccess) return e;
        if (wenc_h4_mask() & 16) wenc_h4_qkv(c->qkv, M, 3 * K, 0, 2 * K, stream);          // Q и K в 4 бита (H64)
        if (wenc_h4_mask() & 32) wenc_h4_qkv(c->qkv, M, 3 * K, 2 * K, K, stream);          // V
        if (s_enc_layer_prof) cudaEventRecord(ev[3], stream);
    } else if (w->w4p_qkv) {
        wenc_ln_quant_act_fused_kernel<1280, 128><<<mt_cnt, dim3(32, 8), 0, stream>>>(
            c->s, nullptr, c->Af, c->Asum, c->Ascale, w->ln1_w, w->ln1_b, w->ln_is_f16, eps, M);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
        if (wenc_rowscale_mask() & 1) wenc_rowscale_emul_kernel<<<M, 128, 0, stream>>>(c->Af, c->Ascale, M, K);
        if (s_enc_layer_prof) { cudaEventRecord(ev[1], stream); cudaEventRecord(ev[2], stream); }

        // три нагрузки W4P (Q, K, V), выход пишется в c->qkv со строкой 3K
        const size_t w4p_slot = (size_t)K * K / 256 * 144;
        for (int p = 0; p < 3; ++p) {
            e = wenc_gemm_w4p_launch<WENC_MODE_ACT>(
                c->Af, c->Ascale, (const char *)w->w_qkv + p * w4p_slot, c->w8, w->b_qkv + p * K, nullptr, c->qkv + p * K, M, K, K, 3 * K, stream);
            if (e != cudaSuccess) return e;
        }
        if (s_enc_layer_prof) cudaEventRecord(ev[3], stream);
    } else if (use_w4_qkv) {
        wenc_ln_fwht_quant4_kernel<1280><<<ln_grid, ln_blk, 0, stream>>>(
            c->s, w->ln1_w, w->ln1_b, c->Af4, c->Ascale4, c->Ay0_4, M, eps, w->ln_is_f16);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
        if (s_enc_layer_prof) { cudaEventRecord(ev[1], stream); cudaEventRecord(ev[2], stream); }

        e = wenc_gemm_w4a4_launch<WENC_MODE_ACT>(
            c->Af4, c->Ascale4, c->Ay0_4, w->w4_qkv, w->sw_qkv, w->w0_qkv, w->b_qkv, nullptr, c->qkv, M, 3 * K, K, stream);
        if (e != cudaSuccess) return e;
        if (s_enc_layer_prof) cudaEventRecord(ev[3], stream);
    } else {
        wenc_ln_quant_act_fused_kernel<1280, 128><<<mt_cnt, dim3(32, 8), 0, stream>>>(
            c->s, nullptr, c->Af, c->Asum, c->Ascale, w->ln1_w, w->ln1_b, w->ln_is_f16, eps, M);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
        if (s_enc_layer_prof) { cudaEventRecord(ev[1], stream); cudaEventRecord(ev[2], stream); }

        e = wenc_gemm_int8_q4k_launch<WENC_MODE_ACT>(
            c->Af, c->Asum, c->Ascale, (const block_q4_K *)w->w_qkv, w->b_qkv, nullptr, c->qkv, M, 3 * K, K, stream);
        if (e != cudaSuccess) return e;
        if (s_enc_layer_prof) cudaEventRecord(ev[3], stream);
    }

    // 2. FlashAttn
    // INT8-внимание (по умолчанию); WHISPER_ENC_ATTN_FP16=1 — прежнее FP16-ядро. Рабочая память — d_conv_buf/d_enc_buf
    // (на время внимания обе свободны: Af/Af4 между QKV-GEMM и Out-проекцией не живут).
    static const bool s_attn_fp16 = (getenv("WHISPER_ENC_ATTN_FP16") != nullptr);
    if (s_attn_fp16) {
        e = wenc_flash_launch(c->qkv, 3 * K, c->o, K, B_chunk, WENC_NH, 1.0f / sqrtf((float)WENC_DH), stream);
    } else {
        e = wenc_attn_int8_launch(c->qkv, 3 * K, c->o, K, B_chunk, 1.0f / sqrtf((float)WENC_DH),
                                  c->d_conv_buf, c->d_enc_buf, stream);
    }
    if (e != cudaSuccess) return e;
    if (s_enc_layer_prof) cudaEventRecord(ev[4], stream);

    // 3. Out Proj
    if (w->w4p_o && s_row) {
        wenc_quant_act_half_kernel<1280><<<mt_cnt, dim3(32, 8), 0, stream>>>(c->o, c->Af, nullptr, c->Ascale, M, c->arow);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
        if (s_enc_layer_prof) cudaEventRecord(ev[5], stream);
        const void * wo[1] = { w->w_o };
        wenc_gemm_row_prep(wo, 1, K, K, c->w8, c->snb, stream);
        wenc_calib_act(il, 1, c->Af, c->arow, nullptr, M, K, stream);
        if (wenc_h4_mask() & 2)  wenc_h4_act(c->Af, c->arow, nullptr, M, K, stream);
        if (wenc_h4w_mask() & 2) wenc_h4_w(c->w8, c->snb, K, K, stream);
        if (wenc_w4g_mask() & 2) { const int ko[1] = { 3 }; wenc_w4g_weights(il, ko, 1, c->w8, c->snb, stream); }
        if (wenc_a4g_mask() & 2) wenc_w4g_act(c->Af, c->arow, nullptr, nullptr, M, K, true, stream);
        e = wenc_gemm_row_launch<WENC_MODE_RESID>(c->Af, c->arow, c->w8, c->snb, w->b_o, c->s, c->s, M, K, K, K, stream);
        if (e != cudaSuccess) return e;
        if (s_enc_layer_prof) cudaEventRecord(ev[6], stream);
    } else if (w->w4p_o) {
        wenc_quant_act_launch<half>(c->o, c->Af, c->Asum, c->Ascale, M, K, 128, stream);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
        if (wenc_rowscale_mask() & 2) wenc_rowscale_emul_kernel<<<M, 128, 0, stream>>>(c->Af, c->Ascale, M, K);
        if (s_enc_layer_prof) cudaEventRecord(ev[5], stream);

        e = wenc_gemm_w4p_launch<WENC_MODE_RESID>(c->Af, c->Ascale, w->w_o, c->w8, w->b_o, c->s, c->s, M, K, K, K, stream);
        if (e != cudaSuccess) return e;
        if (s_enc_layer_prof) cudaEventRecord(ev[6], stream);
    } else if (use_w4_o) {
        wenc_fwht_quant4_kernel<1280><<<ln_grid, ln_blk, 0, stream>>>(c->o, c->Af4, c->Ascale4, c->Ay0_4, M);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
        if (s_enc_layer_prof) cudaEventRecord(ev[5], stream);

        e = wenc_gemm_w4a4_launch<WENC_MODE_RESID>(
            c->Af4, c->Ascale4, c->Ay0_4, w->w4_o, w->sw_o, w->w0_o, w->b_o, c->s, c->s, M, K, K, stream);
        if (e != cudaSuccess) return e;
        if (s_enc_layer_prof) cudaEventRecord(ev[6], stream);
    } else {
        wenc_quant_act_launch<half>(c->o, c->Af, c->Asum, c->Ascale, M, K, 128, stream);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
        if (s_enc_layer_prof) cudaEventRecord(ev[5], stream);

        e = wenc_gemm_int8_q4k_launch<WENC_MODE_RESID>(
            c->Af, c->Asum, c->Ascale, (const block_q4_K *)w->w_o, w->b_o, c->s, c->s, M, K, K, stream);
        if (e != cudaSuccess) return e;
        if (s_enc_layer_prof) cudaEventRecord(ev[6], stream);
    }

    // 4. FC1 (GELU)
    if (w->w4p_0 && s_row) {
        wenc_ln_quant_act_fused_kernel<1280, 128><<<mt_cnt, dim3(32, 8), 0, stream>>>(
            c->s, nullptr, c->Af, nullptr, c->Ascale, w->ln2_w, w->ln2_b, w->ln_is_f16, eps, M, c->arow);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
        if (s_enc_layer_prof) { cudaEventRecord(ev[7], stream); cudaEventRecord(ev[8], stream); }
        const void * w0[1] = { w->w_0 };
        wenc_gemm_row_prep(w0, 1, w->N1, K, c->w8, c->snb, stream);
        wenc_calib_act(il, 2, c->Af, c->arow, nullptr, M, K, stream);
        if (wenc_h4_mask() & 4)  wenc_h4_act(c->Af, c->arow, nullptr, M, K, stream);
        if (wenc_h4w_mask() & 4) wenc_h4_w(c->w8, c->snb, w->N1, K, stream);
        if (wenc_w4g_mask() & 4) { const int kf[1] = { 4 }; wenc_w4g_weights(il, kf, 1, c->w8, c->snb, stream); }
        if (wenc_a4g_mask() & 4) wenc_w4g_act(c->Af, c->arow, nullptr, nullptr, M, K, true, stream);
        e = wenc_gemm_row_launch<WENC_MODE_GELU_QUANT_INT8>(c->Af, c->arow, c->w8, c->snb, w->b_0, nullptr, nullptr, M, w->N1, K, w->N1, stream,
                                                            c->Af4, c->Asum2, c->Ascale2);
        if (e != cudaSuccess) return e;
        if (s_enc_layer_prof) cudaEventRecord(ev[9], stream);
    } else if (w->w4p_0) {
        wenc_ln_quant_act_fused_kernel<1280, 128><<<mt_cnt, dim3(32, 8), 0, stream>>>(
            c->s, nullptr, c->Af, c->Asum, c->Ascale, w->ln2_w, w->ln2_b, w->ln_is_f16, eps, M);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
        if (wenc_rowscale_mask() & 4) wenc_rowscale_emul_kernel<<<M, 128, 0, stream>>>(c->Af, c->Ascale, M, K);
        if (s_enc_layer_prof) { cudaEventRecord(ev[7], stream); cudaEventRecord(ev[8], stream); }

        // FC1 + GELU + INT8-квантование прямо в эпилоге: выход в c->Af4 / c->Asum2 / c->Ascale2 (читает FC2)
        e = wenc_gemm_w4p_launch<WENC_MODE_GELU_QUANT_INT8>(
            c->Af, c->Ascale, w->w_0, c->w8, w->b_0, nullptr, nullptr, M, w->N1, K, w->N1, stream, c->Af4, c->Asum2, c->Ascale2);
        if (e != cudaSuccess) return e;
        if (s_enc_layer_prof) cudaEventRecord(ev[9], stream);
    } else if (use_w4_fc1) {
        wenc_ln_fwht_quant4_kernel<1280><<<ln_grid, ln_blk, 0, stream>>>(
            c->s, w->ln2_w, w->ln2_b, c->Af4, c->Ascale4, c->Ay0_4, M, eps, w->ln_is_f16);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
        if (s_enc_layer_prof) { cudaEventRecord(ev[7], stream); cudaEventRecord(ev[8], stream); }

        if (use_w4_fc2) {
            // Fused W4 Epilogue: FC1 produces Af4_out, Ascale4_out, Ay0_out directly on-chip!
            e = wenc_gemm_w4a4_launch<WENC_MODE_GELU_QUANT_W4>(
                c->Af4, c->Ascale4, c->Ay0_4, w->w4_0, w->sw_0, w->w0_0, w->b_0, nullptr, nullptr, M, w->N1, K, stream,
                nullptr, nullptr, nullptr, c->Af4, c->Ascale4, c->Ay0_4);
        } else {
            // Fused INT8 Epilogue: FC1 produces Af, Asum, Ascale directly on-chip for FC2 INT8!
            e = wenc_gemm_w4a4_launch<WENC_MODE_GELU_QUANT_INT8>(
                c->Af4, c->Ascale4, c->Ay0_4, w->w4_0, w->sw_0, w->w0_0, w->b_0, nullptr, nullptr, M, w->N1, K, stream,
                c->Af, c->Asum, c->Ascale);
        }
        if (e != cudaSuccess) return e;
        if (s_enc_layer_prof) cudaEventRecord(ev[9], stream);
    } else {
        wenc_ln_quant_act_fused_kernel<1280, 128><<<mt_cnt, dim3(32, 8), 0, stream>>>(
            c->s, nullptr, c->Af, c->Asum, c->Ascale, w->ln2_w, w->ln2_b, w->ln_is_f16, eps, M);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
        if (s_enc_layer_prof) { cudaEventRecord(ev[7], stream); cudaEventRecord(ev[8], stream); }

        static const bool s_no_fused_fc1 = (getenv("WHISPER_NO_FUSED_FC1") != nullptr);
        if (s_no_fused_fc1) {
            e = wenc_gemm_int8_q4k_launch<WENC_MODE_GELU>(
                c->Af, c->Asum, c->Ascale, (const block_q4_K *)w->w_0, w->b_0, nullptr, c->y1, M, w->N1, K, stream);
        } else {
            // Stage 12: Fused Epilogue FC1 INT8 GEMM + GELU + INT8 QuantAct directly to c->Af4, c->Asum2, c->Ascale2 (0 DRAM roundtrips!)
            e = wenc_gemm_int8_q4k_launch<WENC_MODE_GELU_QUANT_INT8>(
                c->Af, c->Asum, c->Ascale, (const block_q4_K *)w->w_0, w->b_0, nullptr, nullptr, M, w->N1, K, stream,
                128, c->Af4, c->Asum2, c->Ascale2);
        }
        if (e != cudaSuccess) return e;
        if (s_enc_layer_prof) cudaEventRecord(ev[9], stream);
    }

    // 5. FC2 (Resid)
    if (w->w4p_1) {
        // вход FC2 — c->Af4 / c->Ascale2 (их заполнил эпилог FC1: W4P или штатный INT8 fused)
        wenc_calib_act(il, 3, c->Af4, nullptr, c->Ascale2, M, w->N1, stream);
        if (wenc_rowscale_mask() & 8) wenc_rowscale_emul_kernel<<<M, 128, 0, stream>>>(c->Af4, c->Ascale2, M, w->N1);
        if (wenc_h4_mask() & 8) wenc_h4_act(c->Af4, nullptr, c->Ascale2, M, w->N1, stream);
        if (s_enc_layer_prof) cudaEventRecord(ev[10], stream);
        if ((wenc_w4g_mask() | wenc_a4g_mask()) & 8) {
            // [Wispher-Custom] эмуляция W4A4 g128 для FC2: перевод на строчный INT8-GEMM (групповой вход -> масштаб на строку)
            wenc_w4g_act(c->Af4, c->arow, c->Ascale2, nullptr, M, w->N1, (wenc_a4g_mask() & 8) != 0, stream, wenc_w4g_node_hb(il, 5, w->N1),
                         wenc_fc2_g(), wenc_fc2_pow2(), wenc_fc2_omask(il, c->Af4, c->Ascale2, M, w->N1, stream), wenc_fc2_rot());
            if (wenc_w4g_mask() & 8) { const int k2[1] = { 5 }; wenc_w4g_weights(il, k2, 1, c->w8, c->snb, stream); }
            else { const void * w1[1] = { w->w_1 }; wenc_gemm_row_prep(w1, 1, w->N2, w->N1, c->w8, c->snb, stream); }
            e = wenc_gemm_row_launch<WENC_MODE_RESID>(c->Af4, c->arow, c->w8, c->snb, w->b_1, c->s, c->s, M, w->N2, w->N1, w->N2, stream);
        } else
        e = wenc_gemm_w4p_launch<WENC_MODE_RESID>(c->Af4, c->Ascale2, w->w_1, c->w8, w->b_1, c->s, c->s, M, w->N2, w->N1, w->N2, stream);
    } else if (use_w4_fc2) {
        if (!use_w4_fc1) {
            // If FC1 was not W4, quantize y1 to W4
            wenc_fwht_quant4_kernel<5120><<<ln_grid, ln_blk, 0, stream>>>(c->y1, c->Af4, c->Ascale4, c->Ay0_4, M);
            if ((e = cudaGetLastError()) != cudaSuccess) return e;
        }
        if (s_enc_layer_prof) cudaEventRecord(ev[10], stream);

        e = wenc_gemm_w4a4_launch<WENC_MODE_RESID>(
            c->Af4, c->Ascale4, c->Ay0_4, w->w4_1, w->sw_1, w->w0_1, w->b_1, c->s, c->s, M, w->N2, w->N1, stream);
    } else {
        static const bool s_no_fused_fc1 = (getenv("WHISPER_NO_FUSED_FC1") != nullptr);
        if (!use_w4_fc1) {
            if (s_no_fused_fc1) {
                wenc_quant_act_launch<half>(c->y1, c->Af, c->Asum, c->Ascale, M, w->N1, 128, stream);
                if ((e = cudaGetLastError()) != cudaSuccess) return e;
            }
        }
        if (s_enc_layer_prof) cudaEventRecord(ev[10], stream);

        if (!use_w4_fc1 && !s_no_fused_fc1) {
            // FC2 reads from fused epilogue buffers (c->Af4, c->Asum2, c->Ascale2)
            e = wenc_gemm_int8_q4k_launch<WENC_MODE_RESID>(
                c->Af4, c->Asum2, c->Ascale2, (const block_q4_K *)w->w_1, w->b_1, c->s, c->s, M, w->N2, w->N1, stream);
        } else {
            e = wenc_gemm_int8_q4k_launch<WENC_MODE_RESID>(
                c->Af, c->Asum, c->Ascale, (const block_q4_K *)w->w_1, w->b_1, c->s, c->s, M, w->N2, w->N1, stream);
        }
    }
    if (e != cudaSuccess) return e;
    if (s_enc_layer_prof) {
        cudaEventRecord(ev[11], stream);
        cudaEventSynchronize(ev[11]);

        float t_ln1 = 0.f, t_q1 = 0.f, t_gemm_qkv = 0.f, t_fa = 0.f, t_q2 = 0.f, t_gemm_o = 0.f;
        float t_ln2 = 0.f, t_q3 = 0.f, t_gemm_fc1 = 0.f, t_q4 = 0.f, t_gemm_fc2 = 0.f;

        cudaEventElapsedTime(&t_ln1,      ev[0],  ev[1]);
        cudaEventElapsedTime(&t_q1,       ev[1],  ev[2]);
        cudaEventElapsedTime(&t_gemm_qkv, ev[2],  ev[3]);
        cudaEventElapsedTime(&t_fa,       ev[3],  ev[4]);
        cudaEventElapsedTime(&t_q2,       ev[4],  ev[5]);
        cudaEventElapsedTime(&t_gemm_o,   ev[5],  ev[6]);
        cudaEventElapsedTime(&t_ln2,      ev[6],  ev[7]);
        cudaEventElapsedTime(&t_q3,       ev[7],  ev[8]);
        cudaEventElapsedTime(&t_gemm_fc1, ev[8],  ev[9]);
        cudaEventElapsedTime(&t_q4,       ev[9],  ev[10]);
        cudaEventElapsedTime(&t_gemm_fc2, ev[10], ev[11]);

        s_enc_prof_ln_ms    += (double)(t_ln1 + t_ln2);
        s_enc_prof_quant_ms += (double)(t_q1 + t_q2 + t_q3 + t_q4);
        s_enc_prof_gemm_ms  += (double)(t_gemm_qkv + t_gemm_o + t_gemm_fc1 + t_gemm_fc2);
        s_enc_prof_gemm_qkv_ms += (double)t_gemm_qkv;
        s_enc_prof_gemm_o_ms   += (double)t_gemm_o;
        s_enc_prof_gemm_fc1_ms += (double)t_gemm_fc1;
        s_enc_prof_gemm_fc2_ms += (double)t_gemm_fc2;
        s_enc_prof_attn_ms  += (double)t_fa;
        s_enc_prof_layers++;

        for (int i = 0; i < 13; ++i) cudaEventDestroy(ev[i]);

        if (il == 31) {
            double total_ms = s_enc_prof_ln_ms + s_enc_prof_quant_ms + s_enc_prof_gemm_ms + s_enc_prof_attn_ms;
            fprintf(stderr, "\n[WENC LAYER PROF] === Encoder 32 Layers Breakdown (M=%d, B_chunk=%d) ===\n", M, B_chunk);
            fprintf(stderr, "  LayerNorm (fused) : %7.2f ms (%5.1f%%)\n", s_enc_prof_ln_ms,    100.0 * s_enc_prof_ln_ms / total_ms);
            fprintf(stderr, "  QuantAct (INT8)   : %7.2f ms (%5.1f%%)\n", s_enc_prof_quant_ms, 100.0 * s_enc_prof_quant_ms / total_ms);
            fprintf(stderr, "  GEMM (INT8 sm_75) : %7.2f ms (%5.1f%%)\n", s_enc_prof_gemm_ms,  100.0 * s_enc_prof_gemm_ms / total_ms);
            fprintf(stderr, "    - GEMM QKV      : %7.2f ms (%5.1f%%)\n", s_enc_prof_gemm_qkv_ms, 100.0 * s_enc_prof_gemm_qkv_ms / total_ms);
            fprintf(stderr, "    - GEMM Out      : %7.2f ms (%5.1f%%)\n", s_enc_prof_gemm_o_ms,   100.0 * s_enc_prof_gemm_o_ms   / total_ms);
            fprintf(stderr, "    - GEMM FC1      : %7.2f ms (%5.1f%%)\n", s_enc_prof_gemm_fc1_ms, 100.0 * s_enc_prof_gemm_fc1_ms / total_ms);
            fprintf(stderr, "    - GEMM FC2      : %7.2f ms (%5.1f%%)\n", s_enc_prof_gemm_fc2_ms, 100.0 * s_enc_prof_gemm_fc2_ms / total_ms);
            fprintf(stderr, "  FlashAttn (FP16)  : %7.2f ms (%5.1f%%)\n", s_enc_prof_attn_ms,  100.0 * s_enc_prof_attn_ms / total_ms);
            fprintf(stderr, "  TOTAL GPU COMPUTE : %7.2f ms (100.0%%) [Avg %.2f ms/layer, %.2f ms/chunk]\n\n",
                    total_ms, total_ms / 32.0, total_ms / std::max(1, B_chunk));
            s_enc_prof_ln_ms = s_enc_prof_quant_ms = s_enc_prof_gemm_ms = s_enc_prof_attn_ms = 0.0;
            s_enc_prof_gemm_qkv_ms = s_enc_prof_gemm_o_ms = s_enc_prof_gemm_fc1_ms = s_enc_prof_gemm_fc2_ms = 0.0;
            s_enc_prof_layers = 0;
        }
    }

    return cudaSuccess;
}

// [Wispher-Custom] среднее по группам из f подряд идущих строк c->s (half [M][1280]), запись во все строки группы
// diff != nullptr: сохранить остаток кадра (x - среднее) для обхода в конце энкодера (WENC_MERGE_SKIP=1)
__global__ static void wenc_merge_rows_kernel(__half * __restrict__ s, int M, int f, __half * __restrict__ diff = nullptr) {
    const int g = blockIdx.x;
    for (int k = threadIdx.x; k < 1280; k += blockDim.x) {
        float a = 0.f;
        for (int r = 0; r < f; ++r) a += __half2float(s[(size_t)(g * f + r) * 1280 + k]);
        a /= f;
        const __half h = __float2half(a);
        for (int r = 0; r < f; ++r) {
            const size_t i = (size_t)(g * f + r) * 1280 + k;
            if (diff) diff[i] = __float2half(__half2float(s[i]) - a);
            s[i] = h;
        }
    }
}
__global__ static void wenc_add_rows_kernel(__half * __restrict__ s, const __half * __restrict__ d, size_t n, float w) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        s[i] = __float2half(__half2float(s[i]) + w * __half2float(d[i]));
}

static cudaError_t wenc_layers_eager(whisper_cuda_enc_ctx * c,
                                     const whisper_cuda_enc_layer_w ** layers,
                                     int nlayer, float eps, cudaStream_t stream)
{
    cudaError_t e = cudaSuccess;
    // Эксперимент прореживания слоёв: WHISPER_ENC_SKIP_LAYERS="3,7,11" — слои, которые пропускаются (остаточный поток их обходит).
    static const unsigned long long s_skip_mask = [] {
        unsigned long long m = 0;
        if (const char * v = getenv("WHISPER_ENC_SKIP_LAYERS")) {
            for (const char * p = v; *p; ) {
                char * end = nullptr; const long n = strtol(p, &end, 10);
                if (end == p) { ++p; continue; }
                if (n >= 0 && n < 64) m |= 1ull << n;
                p = end;
            }
        }
        return m;
    }();
    // [Wispher-Custom] Эмуляция сжатия последовательности: WENC_MERGE="L:f[,L2:f2]" — перед слоем L кадры группами по f
    // усредняются и среднее пишется во все кадры группы. Дубли ключей/запросов эквивалентны длине 1500/f (внимание, MLP,
    // cross-внимание декодера), поэтому качество измеряется точно, скорость — нет.
    static const std::vector<std::pair<int,int>> s_merge = [] {
        std::vector<std::pair<int,int>> v;
        if (const char * m = getenv("WENC_MERGE")) {
            for (const char * p = m; *p; ) {
                int L = 0, f = 0, n = 0;
                if (sscanf(p, "%d:%d%n", &L, &f, &n) == 2 && f > 1 && 1500 % f == 0) v.push_back({L, f});
                p += n > 0 ? n : 1;
                while (*p == ',' || *p == ' ') ++p;
            }
        }
        return v;
    }();
    static const float s_skip_w = getenv("WENC_MERGE_SKIP") ? (float)atof(getenv("WENC_MERGE_SKIP")) : 0.f;
    static __half * s_merge_diff = nullptr;
    for (int il = 0; il < nlayer; ++il) {
        if ((s_skip_mask >> il) & 1ull) continue;
        for (size_t mi = 0; mi < s_merge.size(); ++mi) {
            if (s_merge[mi].first != il) continue;
            __half * diff = nullptr;
            if (mi == 0 && s_skip_w != 0.f) {
                if (!s_merge_diff) cudaMalloc(&s_merge_diff, (size_t)c->max_M * 1280 * sizeof(__half));
                diff = s_merge_diff;
            }
            wenc_merge_rows_kernel<<<(c->M / s_merge[mi].second), 256, 0, stream>>>(c->s, c->M, s_merge[mi].second, diff);
        }
        e = wenc_layer(c, layers[il], eps, stream, il);
        if (e != cudaSuccess) return e;
        wenc_dump_s(c, il, stream);   // [Wispher-Custom] дамп для дообучения квантования (WENC_DUMP)
    }
    if (!s_merge.empty() && s_skip_w != 0.f && s_merge_diff) {
        wenc_add_rows_kernel<<<1024, 256, 0, stream>>>(c->s, s_merge_diff, (size_t)c->M * 1280, s_skip_w);
    }
    return e;
}

static cudaError_t wenc_encoder_run(whisper_cuda_enc_ctx * c,
                                    const whisper_cuda_enc_layer_w ** layers,
                                    int nlayer, float eps, cudaStream_t stream)
{
    if (nlayer <= 0) return cudaSuccess;
    // Eager layer launch enables WDDM interleaving with decoder steps
    return wenc_layers_eager(c, layers, nlayer, eps, stream);
}
