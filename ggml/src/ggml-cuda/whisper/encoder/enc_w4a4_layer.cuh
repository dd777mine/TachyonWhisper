#pragma once
// [Wispher-Custom] whisper/encoder/enc_w4a4_layer.cuh — слой энкодера на боевом W4A4 (веса блоба 'W4A1', см. enc_w4a4_weights.cuh).
// Включается ТОЛЬКО из whisper-encoder.cu (единая единица трансляции).
//
// LN1+FWHT+INT4 -> QKV (3b) -> INT8-внимание -> FWHT+INT4 -> Out (3b, +остаток) -> LN2+FWHT+INT4 -> FC1 (3b, GELU) ->
// INT4 G128 + INT8-выбросы -> FC2 (+остаток). Рабочая память активаций — d_conv_buf (свободен между слоями; во время
// внимания он — рабочая память внимания, но A/сдвиги QKV к этому моменту уже прочитаны). arow — c->arow (дополнен до 1024).
// WENC_W4A4_PROF=1 — время узлов по слоям (синхронизирует поток, только для замеров).

static void wenc_dump_mid(int il, const char * tag, const half * p, size_t cols, int M, cudaStream_t st);   // enc_dump.cuh
static cudaError_t wenc_layer_w4a4(whisper_cuda_enc_ctx * c, const whisper_cuda_enc_layer_w * w, float eps, cudaStream_t st, int il) {
    const int M = c->M, K = 1280, Mp = (M + W4K_BM - 1) / W4K_BM * W4K_BM, B_chunk = M / 1500;
    const wenc_w4a_node * nd = s_w4a[il];
    uint8_t * A = (uint8_t *)c->d_conv_buf;
    uint8_t * sap = A + (((size_t)(nd[WENC_W4A_FC2].K / 128) * Mp * 64 + 255) & ~(size_t)255);
    float * arow = c->arow;
    const dim3 qgrid(Mp / 8), qblk(32, 8);
    cudaError_t e;

    static const bool prof = getenv("WENC_W4A4_PROF") != nullptr;
    static double pt[9] = {};
    cudaEvent_t ev[10];
    if (prof) { for (int i = 0; i < 10; ++i) cudaEventCreate(&ev[i]); cudaEventRecord(ev[0], st); }
    auto mark = [&](int i) { if (prof) cudaEventRecord(ev[i], st); };

    // 1. LN1 + квантование -> QKV
    const bool lnf = (s_w4a_flags & 2) != 0;   // γ/β LN вшиты в веса QKV/FC1 — квантование только нормализует
    w4a_quant_h2_init();
    wenc_w4a_quant_k1280<true><<<qgrid, qblk, 0, st>>>(c->s, lnf ? nullptr : w->ln1_w, lnf ? nullptr : w->ln1_b, w->ln_is_f16, eps, M, Mp, A, sap, arow);
    mark(1);
    // Слитое INT4-внимание (по умолчанию): Q4/K4 и max|V| пишет эпилог QKV; WENC_ATTN_FUSE=0 — отдельные stats/quant.
    // Без эмуляций WENC_H4 по Q/K/V (им нужен fp16 Q/K).
    static const bool fuse_env = !(getenv("WENC_ATTN_FUSE") && atoi(getenv("WENC_ATTN_FUSE")) == 0);
    const bool fused = fuse_env && wenc_attn_int4_on() && !(wenc_h4_mask() & 48);
    const float ascale = 1.0f / sqrtf((float)WENC_DH);
    if (fused) {
        const wenc_ia4_bufs bf = wenc_ia4_bufs_at(c->d_enc_buf, B_chunk);
        cudaMemsetAsync(bf.vmax, 0, (size_t)B_chunk * WENC_NH * 64 * sizeof(float), st);
        w4a_qkv_dst qx;
        qx.q4 = bf.q4; qx.k4 = bf.k4; qx.sq = bf.sq; qx.sk = bf.sk; qx.vmax = bf.vmax;
        qx.rot = !(s_w4a_flags & 1);   // блоб с поворотом H64 в весах — эпилог без поворота
        if ((e = wenc_w4a_gemm<W4A_3B, W4A_QKV4>(A, sap, arow, nd[WENC_W4A_QKV], nullptr, c->qkv, M, Mp, st, qx)) != cudaSuccess) return e;
        mark(2);
        if ((e = wenc_attn_int4_fused_launch(c->qkv, 3 * K, c->o, K, B_chunk, ascale, bf, st)) != cudaSuccess) return e;
        // отладка: WENC_ATTN_CHECK=<слой> — сверка со слитым путём раздельного (нужен WIA4_MU=2: без сглаживания K)
        static const int chk = getenv("WENC_ATTN_CHECK") ? atoi(getenv("WENC_ATTN_CHECK")) : -1;
        if (il == chk) {
            const size_t nt = (size_t)M * WENC_NH, no = (size_t)M * K;
            std::vector<uint8_t> fq(nt * 32), fk(nt * 32), uq(nt * 32), uk(nt * 32);
            std::vector<float> fsq(nt), fsk(nt), usq(nt), usk(nt);
            std::vector<__half> fo(no), uo(no);
            cudaStreamSynchronize(st);
            cudaMemcpy(fq.data(), bf.q4, nt * 32, cudaMemcpyDeviceToHost); cudaMemcpy(fk.data(), bf.k4, nt * 32, cudaMemcpyDeviceToHost);
            cudaMemcpy(fsq.data(), bf.sq, nt * 4, cudaMemcpyDeviceToHost); cudaMemcpy(fsk.data(), bf.sk, nt * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(fo.data(), c->o, no * 2, cudaMemcpyDeviceToHost);
            wenc_w4a_gemm<W4A_3B, W4A_ACT>(A, sap, arow, nd[WENC_W4A_QKV], nullptr, c->qkv, M, Mp, st);
            wenc_attn_int4_launch(c->qkv, 3 * K, c->o, K, B_chunk, ascale, c->d_conv_buf, c->d_enc_buf, st, 1, il);
            cudaStreamSynchronize(st);
            const uint8_t * ua = (const uint8_t *)c->d_conv_buf;
            cudaMemcpy(uq.data(), ua, nt * 32, cudaMemcpyDeviceToHost); cudaMemcpy(uk.data(), ua + nt * 32, nt * 32, cudaMemcpyDeviceToHost);
            cudaMemcpy(usq.data(), ua + nt * 64, nt * 4, cudaMemcpyDeviceToHost); cudaMemcpy(usk.data(), ua + nt * 68, nt * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(uo.data(), c->o, no * 2, cudaMemcpyDeviceToHost);
            size_t dq = 0, dk = 0; double rsq = 0, rsk = 0, eo = 0, so = 0;
            for (size_t i = 0; i < nt * 32; ++i) { dq += fq[i] != uq[i]; dk += fk[i] != uk[i]; }
            for (size_t i = 0; i < nt; ++i) { rsq = std::max(rsq, (double)fabsf(fsq[i] - usq[i]) / (usq[i] + 1e-12)); rsk = std::max(rsk, (double)fabsf(fsk[i] - usk[i]) / (usk[i] + 1e-12)); }
            for (size_t i = 0; i < no; ++i) { const double a = __half2float(fo[i]), b = __half2float(uo[i]); eo += (a - b) * (a - b); so += b * b; }
            fprintf(stderr, "[Wispher-Custom] сверка внимания слой %d: байт Q4 разных %zu/%zu, K4 %zu, max отн. sq %.2e sk %.2e, отн. RMS выхода %.4f\n",
                    il, dq, nt * 32, dk, rsq, rsk, sqrt(eo / (so + 1e-30)));
            for (int i = 0; i < 4; ++i) fprintf(stderr, "  токен 0 голова %d: sq %g/%g sk %g/%g q4[0..3] %02x%02x%02x%02x/%02x%02x%02x%02x\n", i,
                    fsq[i], usq[i], fsk[i], usk[i], fq[i * 32], fq[i * 32 + 1], fq[i * 32 + 2], fq[i * 32 + 3], uq[i * 32], uq[i * 32 + 1], uq[i * 32 + 2], uq[i * 32 + 3]);
        }
    } else {
        if ((e = wenc_w4a_gemm<W4A_3B, W4A_ACT>(A, sap, arow, nd[WENC_W4A_QKV], nullptr, c->qkv, M, Mp, st)) != cudaSuccess) return e;
        if (wenc_h4_mask() & 16) wenc_h4_qkv(c->qkv, M, 3 * K, 0, 2 * K, st);   // эмуляция INT4 Q/K (H64 + s4 на токен-голову)
        if (wenc_h4_mask() & 32) wenc_h4_qkv(c->qkv, M, 3 * K, 2 * K, K, st);   // эмуляция INT4 V
        mark(2);
        // 2. внимание: QKᵀ в INT4 (WENC_ATTN_INT4=0 — INT8); P·V — INT8
        e = wenc_attn_int4_on()
            ? wenc_attn_int4_launch(c->qkv, 3 * K, c->o, K, B_chunk, ascale, c->d_conv_buf, c->d_enc_buf, st, !(s_w4a_flags & 1), il)
            : wenc_attn_int8_launch(c->qkv, 3 * K, c->o, K, B_chunk, ascale, c->d_conv_buf, c->d_enc_buf, st);
        if (e != cudaSuccess) return e;
    }
    mark(3);
    wenc_dump_mid(il, "qkv", c->qkv, (size_t)3 * K, M, st);   // [Wispher-Custom] WENC_DUMP + WENC_DUMP_LAYER: вход/выход внимания
    wenc_dump_mid(il, "o", c->o, (size_t)K, M, st);
    // 3. Out-проекция (+ остаток в c->s)
    wenc_w4a_quant_k1280<false><<<qgrid, qblk, 0, st>>>(c->o, nullptr, nullptr, 0, 0.f, M, Mp, A, sap, arow);
    mark(4);
    if ((e = wenc_w4a_gemm<W4A_3B, W4A_RESID>(A, sap, arow, nd[WENC_W4A_OUT], c->s, c->s, M, Mp, st)) != cudaSuccess) return e;
    mark(5);
    wenc_dump_mid(il, "s_attn", c->s, (size_t)K, M, st);   // поток остатка после Out-проекции
    // 4. LN2 + квантование -> FC1 + GELU (выход в порядке [обычные | выбросы FC2])
    wenc_w4a_quant_k1280<true><<<qgrid, qblk, 0, st>>>(c->s, lnf ? nullptr : w->ln2_w, lnf ? nullptr : w->ln2_b, w->ln_is_f16, eps, M, Mp, A, sap, arow);
    mark(6);
    // Слитое квантование входа FC2 (по умолчанию): эпилог FC1 пишет INT4/INT8-вход FC2 в область y1 (fp16 y1 не нужен);
    // WENC_FC2Q_FUSE=0 — прежний путь (y1 fp16 + wenc_w4a_quant_fc2). WENC_FC2Q_CHECK=<слой> — сверка двух путей.
    static const bool fq_env = !(getenv("WENC_FC2Q_FUSE") && atoi(getenv("WENC_FC2Q_FUSE")) == 0);
    static const int fq_chk = getenv("WENC_FC2Q_CHECK") ? atoi(getenv("WENC_FC2Q_CHECK")) : -1;
    const int nsl2 = nd[WENC_W4A_FC2].K / 128, kt4 = 80 - nsl2, k8 = 5120 - kt4 * 128;   // слоты входа FC2, хвост INT8
    const uint8_t * A2 = A;
    const void * sap2 = sap;
    if (fq_env) {
        w4a_qkv_dst qf;
        qf.a2 = (uint8_t *)c->y1;
        qf.s2 = (__half *)(qf.a2 + (((size_t)nsl2 * Mp * 64 + 255) & ~(size_t)255));
        qf.fc2k4 = kt4 * 128;
        if ((e = wenc_w4a_gemm<W4A_3B, W4A_GELUQ>(A, sap, arow, nd[WENC_W4A_FC1], nullptr, nullptr, M, Mp, st, qf)) != cudaSuccess) return e;
        A2 = qf.a2; sap2 = qf.s2;
        if (il == fq_chk) {   // сверка: копия слитого результата, затем прежний путь в A/sap (FC2 этого слоя — по прежнему пути)
            const size_t na = (size_t)nsl2 * Mp * 64, ns = (size_t)nsl2 * Mp;
            std::vector<uint8_t> fa(na), ua(na);
            std::vector<__half> fs(ns), us(ns);
            cudaStreamSynchronize(st);
            cudaMemcpy(fa.data(), qf.a2, na, cudaMemcpyDeviceToHost); cudaMemcpy(fs.data(), qf.s2, ns * 2, cudaMemcpyDeviceToHost);
            wenc_w4a_gemm<W4A_3B, W4A_GELU>(A, sap, arow, nd[WENC_W4A_FC1], nullptr, c->y1, M, Mp, st);
            wenc_w4a_quant_fc2<<<qgrid, qblk, 0, st>>>(c->y1, M, Mp, A, (__half *)sap, k8);
            cudaStreamSynchronize(st);
            cudaMemcpy(ua.data(), A, na, cudaMemcpyDeviceToHost); cudaMemcpy(us.data(), sap, ns * 2, cudaMemcpyDeviceToHost);
            size_t d4 = 0, d8 = 0, n4 = 0, n8 = 0, big = 0; double rs = 0;
            for (int sl = 0; sl < nsl2; ++sl)
                for (int m = 0; m < M; ++m)
                    for (int bq = 0; bq < 64; ++bq) {
                        const size_t i = ((size_t)sl * Mp + m) * 64 + bq;
                        if (sl < kt4) { n4 += 2; d4 += ((fa[i] ^ ua[i]) & 0xF) != 0; d4 += ((fa[i] ^ ua[i]) >> 4) != 0;
                                            const int x = (int)(fa[i] & 0xF) - (int)(ua[i] & 0xF); big += x > 1 || x < -1; }
                        else { ++n8; d8 += fa[i] != ua[i]; }
                    }
            for (int sl = 0; sl < nsl2; ++sl)
                for (int m = 0; m < M; ++m) {
                    const size_t i = w4a_sa_idx_h(sl, Mp, m);
                    const double a = __half2float(fs[i]), b = __half2float(us[i]);
                    rs = std::max(rs, fabs(a - b) / (fabs(b) + 1e-12));
                }
            fprintf(stderr, "[Wispher-Custom] сверка входа FC2 слой %d: INT4 разных %zu/%zu (|d|>1: %zu), INT8 байт %zu/%zu, max отн. масштаба %.2e\n",
                    il, d4, n4, big, d8, n8, rs);
            A2 = A; sap2 = sap;
        }
        mark(7); mark(8);
    } else {
        if ((e = wenc_w4a_gemm<W4A_3B, W4A_GELU>(A, sap, arow, nd[WENC_W4A_FC1], nullptr, c->y1, M, Mp, st)) != cudaSuccess) return e;
        wenc_dump_mid(il, "y1", c->y1, (size_t)5120, M, st);   // выход FC1+GELU (только WENC_FC2Q_FUSE=0)
        mark(7);
        wenc_w4a_quant_fc2<<<qgrid, qblk, 0, st>>>(c->y1, M, Mp, A, (__half *)sap, k8);
        mark(8);
    }
    // 5. FC2 (+ остаток в c->s)
    if ((e = wenc_w4a_gemm<W4A_FC2, W4A_RESID>(A2, sap2, nullptr, nd[WENC_W4A_FC2], c->s, c->s, M, Mp, st)) != cudaSuccess) return e;
    if ((e = cudaGetLastError()) != cudaSuccess) return e;

    if (prof) {
        cudaEventRecord(ev[9], st);
        cudaEventSynchronize(ev[9]);
        for (int i = 0; i < 9; ++i) { float ms = 0.f; cudaEventElapsedTime(&ms, ev[i], ev[i + 1]); pt[i] += ms; }
        for (int i = 0; i < 10; ++i) cudaEventDestroy(ev[i]);
        if (il == s_w4a_nl - 1) {
            static const char * nm[9] = { "квант LN1", "GEMM QKV", "внимание", "квант O", "GEMM Out", "квант LN2", "GEMM FC1", "квант FC2", "GEMM FC2" };
            double tot = 0.0;
            for (double x : pt) tot += x;
            fprintf(stderr, "[Wispher-Custom] W4A4 профиль слоёв (M=%d): всего %.2f мс\n", M, tot);
            for (int i = 0; i < 9; ++i) { fprintf(stderr, "  %-10s %8.2f мс (%5.1f%%)\n", nm[i], pt[i], 100.0 * pt[i] / tot); pt[i] = 0.0; }
        }
    }
    return cudaSuccess;
}
