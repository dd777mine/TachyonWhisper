#pragma once
// [Wispher-Custom] whisper/config/dims.h — ЕДИНЫЙ источник размерностей модели для CUDA-ядер.
// Ядра Turing используют их как compile-time константы (тайлы зависят от них), поэтому это не runtime-структура:
// модель задаётся здесь, а при создании контекста энкодера проверяется на совпадение с hparams (whisper_dims_check).
// Сейчас: Whisper large-v3-turbo. Другая модель = другой набор констант (будущий выбор через -D / шаблон).

#define WHISPER_DIM_ENC_FRAMES   1500   // длина аудио-контекста энкодера (после conv stride 2)
#define WHISPER_DIM_D_MODEL      1280   // n_audio_state == n_text_state
#define WHISPER_DIM_FFN          5120   // 4 * d_model
#define WHISPER_DIM_N_HEAD         20   // n_audio_head == n_text_head
#define WHISPER_DIM_D_HEAD         64   // d_model / n_head
#define WHISPER_DIM_N_DEC_LAYER     4   // слоёв декодера (число cross-K/V проекций в fused-ядре)

#ifdef __cplusplus
static_assert(WHISPER_DIM_N_HEAD * WHISPER_DIM_D_HEAD == WHISPER_DIM_D_MODEL, "n_head * d_head != d_model");
static_assert(WHISPER_DIM_FFN == 4 * WHISPER_DIM_D_MODEL, "ffn != 4 * d_model");

// Проверка hparams загруженной модели против констант ядер; false = модель не поддерживается ядрами.
static inline bool whisper_dims_check(int n_audio_ctx, int d_model, int n_head) {
    return n_audio_ctx == WHISPER_DIM_ENC_FRAMES && d_model == WHISPER_DIM_D_MODEL && n_head == WHISPER_DIM_N_HEAD;
}
#endif
