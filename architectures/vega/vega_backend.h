// [Wispher-Custom] Публичный C/C++ интерфейс автономного HIP-бэкенда Vega 8 (gfx90c) без зависимости от hip_runtime.h.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct VegaTokenOut {
    int32_t id = 0;
    int64_t t0 = 0;
    int64_t t1 = 0;
    int32_t tid = 0;
    float   p = 1.0f;
};

struct VegaSegmentOut {
    int64_t t0 = 0;
    int64_t t1 = 0;
    std::string text;
    std::vector<VegaTokenOut> tokens;
};

struct VegaInitDesc {
    const char * enc_path   = nullptr;
    const char * dec_path   = nullptr;
    const char * vad_path   = nullptr;
    const char * meta_path  = nullptr;
    const char * model_path = nullptr;

    // Если filters != nullptr и id_to_tok != nullptr, берём словарь и mel-фильтры прямо из whisper_context
    int n_mel            = 128;
    int n_fft            = 201;
    int n_vocab          = 51866;
    int num_lang         = 100;
    int token_eot        = 50257;
    int token_sot        = 50258;
    int token_translate  = 50359;
    int token_transcribe = 50360;
    int token_solm       = 50361;
    int token_prev       = 50362;
    int token_nosp       = 50363;
    int token_not        = 50364;
    int token_beg        = 50365;
    int token_blank      = 220;

    const float * filters            = nullptr;
    const char * const * id_to_tok   = nullptr;
    const uint8_t * suppress_nst     = nullptr;
};

struct VegaRunParams {
    int   forced_lang_idx   = -1; // -1 = пооконный auto, иначе 0..num_lang-1
    bool  translate         = false;
    bool  detect_language   = false;
    bool  no_timestamps     = false;
    bool  suppress_nst      = false;
    float temperature       = 0.0f;
    float temperature_inc   = 0.2f;
    int   offset_ms         = 0;
    int   duration_ms       = 0;
    bool  use_vad           = true;
    const char * vad_model_path = nullptr;
    float vad_threshold     = 0.55f;
    int   vad_min_speech_ms = 250;
    int   vad_min_sil_ms    = 64;
    int   vad_pad_ms        = 15;
    float vad_sil_sec       = 0.01f;
    bool (*abort_cb)(void *) = nullptr;
    void * abort_data       = nullptr;
};

struct VegaRunResult {
    int detected_lang_idx = 4; // ru по умолчанию при недоступности
    std::vector<float> lang_probs;
    std::vector<VegaSegmentOut> segments;
    double ms_vad = 0.0;
    double ms_mel = 0.0;
    double ms_enc = 0.0;
    double ms_dec = 0.0;
    double ms_total = 0.0;
    int n_windows = 0;
};

void whisper_vega_backend_set_paths(const char * enc_path, const char * dec_path, const char * vad_path);
void whisper_vega_backend_set_model_path(const char * model_path);
void whisper_vega_backend_set_idle_free(int seconds);
bool whisper_vega_backend_init(const VegaInitDesc & desc);
bool whisper_vega_backend_enabled();
void whisper_vega_backend_free();
bool whisper_vega_backend_transcribe(const float * samples, int n_samples, const VegaRunParams & params, VegaRunResult & out);
