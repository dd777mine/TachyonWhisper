#pragma once
// [Wispher-Custom] whisper/common/h2d_gate.cuh — приоритет шины H2D на старте: пока VAD копирует аудио (критический путь
// VAD -> mel -> конвейер), фоновые загрузчики блобов W4A4/WDEC ждут перед своими копиями (не дольше max_ms).
// Состояние — в whisper-vad.cu (одна DLL ggml-cuda).
extern "C" void whisper_cuda_h2d_gate_wait(int max_ms);
