#include "whisper-vram-audit.h"
#include "whisper.h"

#include <cstdio>

#if defined(GGML_USE_CUDA)
#include "ggml-cuda.h"

static double s_peak_vram_used_mb = 0.0;

void whisper_print_vram_audit(const char * tag) {
    whisper_timeline(tag);   // [Wispher-Custom] точки аудита — заодно отметки хостовой шкалы (WHISPER_TIMELINE=1)
    size_t free_b = 0, total_b = 0;
    ggml_backend_cuda_get_device_memory(0, &free_b, &total_b);
    if (total_b > 0) {
        const double used_mb  = (double)(total_b - free_b) / (1024.0 * 1024.0);
        const double total_mb = (double)total_b / (1024.0 * 1024.0);
        if (used_mb > s_peak_vram_used_mb) {
            s_peak_vram_used_mb = used_mb;
        }
        fprintf(stderr, "[VRAM AUDIT] %-35s: %7.2f MB used / %7.2f MB total (Free: %7.2f MB)\n",
            tag, used_mb, total_mb, (double)free_b / (1024.0 * 1024.0));
    }
}

void whisper_print_peak_vram() {
    fprintf(stderr, "[PEAK VRAM AUDIT] Peak GPU VRAM: %7.2f MB (%.2f GB)\n",
            s_peak_vram_used_mb, s_peak_vram_used_mb / 1024.0);
}
#else
void whisper_print_vram_audit(const char *) {}
void whisper_print_peak_vram() {}
#endif
