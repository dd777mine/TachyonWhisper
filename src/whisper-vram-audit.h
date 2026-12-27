#pragma once

// [Wispher-Custom] Аудит VRAM: лог текущего потребления и пик за сессию.
// Без CUDA — пустые заглушки (нулевая стоимость).

// Печатает "[VRAM AUDIT] <tag>: used/total/free" и обновляет пик.
void whisper_print_vram_audit(const char * tag);

// Печатает "[PEAK VRAM AUDIT]" с пиковым значением за всё время работы процесса.
void whisper_print_peak_vram();
