#pragma once
// [Wispher-Custom] whisper/config/precision_plan.h — политика точности энкодера (какие GEMM идут в W4A4, остальные INT8).
// Раньше: 11 разбросанных env-флагов WHISPER_WENC_* с логикой в середине конвертера весов.
// Теперь: один план, читается один раз, печатается при старте, потребители смотрят только на поля плана.

#include <cstdio>
#include <cstdlib>

struct wenc_precision_plan {
    bool w4_qkv;   // QKV-проекция: W4A4 (иначе INT8)
    bool w4_o;     // выходная проекция attention
    bool w4_fc1;   // FC1 (MLP вверх)
    bool w4_fc2;   // FC2 (MLP вниз)
};

static inline const wenc_precision_plan & wenc_precision_plan_get() {
    static const wenc_precision_plan plan = []() {
        auto env = [](const char * n) { return getenv(n) != nullptr; };
        const bool force_int8     = env("WHISPER_WENC_INT8");
        const bool fc1_out_qkv    = env("WHISPER_WENC_W4_FC1_OUT_QKV"); // FC1+Out+QKV в W4A4, FC2 в INT8
        const bool full           = env("WHISPER_WENC_W4_FULL");
        const bool hybrid         = env("WHISPER_WENC_W4_HYBRID");      // FC1+Out в W4A4, QKV+FC2 в INT8
        const bool fc1            = env("WHISPER_WENC_W4_FC1");
        const bool mlp_only       = env("WHISPER_WENC_W4_MLP_ONLY");
        const bool attn_only      = env("WHISPER_WENC_W4_ATTN_ONLY");
        wenc_precision_plan p;
        p.w4_qkv = !force_int8 && (fc1_out_qkv || (full && !mlp_only)) && !env("WHISPER_WENC_NO_W4_QKV");
        p.w4_o   = !force_int8 && (fc1_out_qkv || hybrid || full) && !env("WHISPER_WENC_NO_W4_O");
        p.w4_fc1 = !force_int8 && (fc1_out_qkv || hybrid || fc1 || full) && !attn_only && !env("WHISPER_WENC_NO_W4_FC1");
        p.w4_fc2 = !force_int8 && full && !attn_only && !env("WHISPER_WENC_NO_W4_FC2");
        fprintf(stderr, "[Wispher-Custom] PrecisionPlan энкодера: QKV=%s Out=%s FC1=%s FC2=%s\n",
                p.w4_qkv ? "W4A4" : "INT8", p.w4_o ? "W4A4" : "INT8", p.w4_fc1 ? "W4A4" : "INT8", p.w4_fc2 ? "W4A4" : "INT8");
        return p;
    }();
    return plan;
}
