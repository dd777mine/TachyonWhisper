// [Wispher-Custom] architectures/vega/vega_pipeline.cpp
// Автономный сквозной конвейер Whisper large-v3-turbo на AMD Vega 8 (gfx90c):
//   WAV (PCM16) -> Silero VAD (CPU AVX2+OMP) + выравнивание 30с -> GPU Mel FFT 20x20
//   -> VEG2 Энкодер + W4X1 (Ring-72 kv_cross int8+fp16) -> VGD1 Декодер -> TXT/PLAIN + SCLK.
//
// Сборка:
//   hipcc -O3 -mavx2 -mfma -fopenmp -DSWZ_GM=8 -DCROSS_F16_DOT -DPROF --offload-arch=gfx90c -w vega_pipeline.cpp -o vega_pipeline
#include "vega_engine.hpp"

int main(int argc, char** argv) {
    if (argc < 7) {
        std::printf("usage: %s <audio.wav> <vega_enc_v2.bin> <vega_dec.bin> <ggml-silero.bin> <ggml-turbo.bin> <out_prefix> [repeats=3] [ov_s=0.0] [sil_s=0.02] [vad_thr=0.55] [bfd=0] [pad_ms=15] [min_sp_ms=250] [dyn_l=0] [gap_ms=0] [min_sil_ms=64] [valley_split=1] [lang=auto]\n", argv[0]);
        return 1;
    }
    const char* wav_path     = argv[1];
    const char* veg2_path    = argv[2];
    const char* vgd1_path    = argv[3];
    const char* vad_path     = argv[4];
    const char* ggml_path    = argv[5];
    const char* out_pref     = argv[6];
    const int   REPEATS      = argc > 7  ? std::max(1, std::atoi(argv[7])) : 3;
    const float OV_S         = argc > 8  ? std::atof(argv[8])  : 0.0f;
    const float SIL_S        = argc > 9  ? std::atof(argv[9])  : 0.02f;
    const float VAD_THR      = argc > 10 ? std::atof(argv[10]) : 0.55f;
    const bool  USE_BFD      = argc > 11 ? (std::atoi(argv[11]) != 0) : false;
    const int   VAD_PAD      = argc > 12 ? std::atoi(argv[12]) : 15;
    const int   VAD_MIN_SP   = argc > 13 ? std::atoi(argv[13]) : 250;
    const int   DYN_L        = argc > 14 ? std::atoi(argv[14]) : 0;
    const int   VAD_GAP_MS   = argc > 15 ? std::atoi(argv[15]) : 0;
    const int   VAD_MIN_SIL  = argc > 16 ? std::atoi(argv[16]) : 64;
    const bool  VALLEY_SPLIT = argc > 17 ? (std::atoi(argv[17]) != 0) : true;
    const char* LANG         = argc > 18 ? argv[18] : "auto";

    VegaInitDesc idesc;
    idesc.enc_path = veg2_path;
    idesc.dec_path = vgd1_path;
    idesc.vad_path = vad_path;
    idesc.meta_path = ggml_path;

    VegaEngine eng;
    double init_ms = 0.0;
    if (!eng.init(idesc, &init_ms)) return 1;
    std::printf("[Wispher-Custom] Инициализация моделей и пула: %.1f мс | SCLK до старта: %s\n",
                init_ms, vega_read_sclk_mhz().c_str());

    VegaRunParams rp;
    rp.forced_lang_idx = -1;
    if (std::strcmp(LANG, "en") == 0) rp.forced_lang_idx = 0;
    else if (std::strcmp(LANG, "zh") == 0) rp.forced_lang_idx = 1;
    else if (std::strcmp(LANG, "ru") == 0) rp.forced_lang_idx = 4;
    else if (std::strcmp(LANG, "uk") == 0) rp.forced_lang_idx = 21;
    else if (std::strcmp(LANG, "auto") != 0) rp.forced_lang_idx = 4;
    rp.use_vad = true;
    rp.vad_threshold = VAD_THR;
    rp.vad_min_speech_ms = VAD_MIN_SP;
    rp.vad_min_sil_ms = VAD_MIN_SIL;
    rp.vad_pad_ms = VAD_PAD;
    rp.vad_sil_sec = SIL_S;

    std::vector<VegaSegmentOut> last_segments;
    double audio_sec_g = 0.0;
    std::vector<double> rep_e2e_ms;

    for (int rep = 0; rep < REPEATS; ++rep) {
        auto tw0 = std::chrono::steady_clock::now();
        std::vector<int16_t> pcm16;
        int sr = 16000;
        if (!load_wav_pcm16(wav_path, pcm16, sr)) {
            std::printf("ошибка чтения WAV %s\n", wav_path);
            return 1;
        }
        double ms_wav = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        audio_sec_g = (double)pcm16.size() / (double)sr;

        VegaRunResult res;
        VegaEngine::RunStats st;
        if (!eng.run_internal(nullptr, pcm16.data(), (int)pcm16.size(), rp, res, st,
                              OV_S, USE_BFD, DYN_L, VAD_GAP_MS, VALLEY_SPLIT, false)) {
            return 1;
        }
        double total_ms = ms_wav + st.ms_e2e;
        rep_e2e_ms.push_back(total_ms);
        last_segments = std::move(res.segments);

        std::printf("[Wispher-Custom] Завершение окон: EOT=%d, limit%d=%d, loop=%d (retry=%d, cand_reject=%d)\n",
                    st.n_end_eot, st.max_tokens, st.n_end_max, st.n_end_loop, st.n_loop_retry, st.n_cand_reject);
        if (rp.forced_lang_idx < 0) {
            int n_en = (0 < (int)st.lang_hist.size()) ? st.lang_hist[0] : 0;
            int n_zh = (1 < (int)st.lang_hist.size()) ? st.lang_hist[1] : 0;
            int n_ru = (4 < (int)st.lang_hist.size()) ? st.lang_hist[4] : 0;
            int n_uk = (21 < (int)st.lang_hist.size()) ? st.lang_hist[21] : 0;
            int n_tot_l = 0;
            for (int v : st.lang_hist) n_tot_l += v;
            int n_oth = n_tot_l - n_en - n_zh - n_ru - n_uk;
            std::printf("[Wispher-Custom] Автоязык (по окнам): en=%d, zh=%d, ru=%d, uk=%d, other=%d\n",
                        n_en, n_zh, n_ru, n_uk, n_oth);
        }

        double kept_sec = (double)st.n_filt_samples / 16000.0;
        double vad_cut_pct = audio_sec_g > 0 ? 100.0 * (1.0 - kept_sec / audio_sec_g) : 0.0;
        double ms_enc_tot = st.ms_enc_conv + st.ms_enc_lay + st.ms_enc_ln + st.ms_w4x1;
        std::printf("[Wispher-Custom] Прогон %d/%d: e2e=%.2f с (%.2fx RT) | wav=%.0f мс | vad=%.0f мс (%d окон, speech=%.1f с, VAD -%.1f%%) | mel=%.1f мс | enc=%.2f с (conv=%.2f, 32L=%.2f, ln=%.1f, w4x1=%.1f) | dec=%.2f с (%d шагов, %.1f tok/s) | h2d=%.1f мс | mem_used=%.1f/%.1f МБ | SCLK enc=%s dec=%s\n",
                    rep + 1, REPEATS, total_ms * 1e-3, audio_sec_g / (total_ms * 1e-3),
                    ms_wav, st.ms_vad, st.n_chunks_vad, kept_sec, vad_cut_pct, st.ms_mel,
                    ms_enc_tot * 1e-3, st.ms_enc_conv * 1e-3, st.ms_enc_lay * 1e-3, st.ms_enc_ln, st.ms_w4x1,
                    st.ms_dec * 1e-3, st.total_steps, st.total_toks_out / std::max(1e-6, st.ms_dec * 1e-3), st.ms_h2d,
                    st.mem_used_mb, st.mem_tot_mb, st.sclk_enc.c_str(), st.sclk_dec.c_str());
    }

    std::string p_txt = std::string(out_pref) + ".txt", p_pln = std::string(out_pref) + ".plain";
    FILE* ft = std::fopen(p_txt.c_str(), "w");
    FILE* fp = std::fopen(p_pln.c_str(), "w");
    for (const auto& sg : last_segments) {
        if (ft) std::fprintf(ft, "[%s --> %s]  %s\n", fmt_ts(sg.t0).c_str(), fmt_ts(sg.t1).c_str(), sg.text.c_str());
        if (fp) std::fprintf(fp, "%s\n", sg.text.c_str());
    }
    if (ft) std::fclose(ft);
    if (fp) std::fclose(fp);

    std::sort(rep_e2e_ms.begin(), rep_e2e_ms.end());
    double med_s = rep_e2e_ms[rep_e2e_ms.size() / 2] * 1e-3;
    std::printf("[Wispher-Custom] ИТОГ S6 (медиана %d повторов, аудио %.1f с): %.2f с (%.2fx RT) | сегментов=%zu -> %s\n",
                REPEATS, audio_sec_g, med_s, audio_sec_g / med_s, last_segments.size(), p_txt.c_str());
    eng.free();
    return 0;
}
