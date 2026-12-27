// [Wispher-Custom] whisper-io.cu — быстрая выгрузка на GPU при загрузке модели: два закреплённых (pinned) буфера,
// чтение файла в один, пока второй асинхронно копируется на устройство (своя неблокирующая очередь).
// Вместо потензорного ggml_backend_tensor_set из pageable-памяти (синхронно, ~0.3 с на 473 МБ).
// Мелкие тензоры идут подряд в один буфер (ожидание DMA — только при смене буфера). Буферы, очередь и события берутся
// из общего пула (whisper/common/pinned_pipe.cuh) и возвращаются в него: cudaFreeHost на старте стоил ~50 мс.
#include "ggml-cuda.h"
#include "whisper/common/pinned_pipe.cuh"
#include <cuda_runtime.h>
#include <cstdio>

namespace {
struct wio_stage {
    void * h[2] = { nullptr, nullptr };
    cudaEvent_t ev[2] = { nullptr, nullptr };
    cudaStream_t st = nullptr;
    size_t cap = 0;
    size_t fill = 0;   // занято в текущем буфере
    int slot = 0;
    bool on = false;
};
wio_stage s_io;
// остаток буфера меньше этого — переходим на следующий
constexpr size_t WIO_MIN = (size_t)1 << 20;
// закрыть текущий буфер (его копии уже в очереди) и дождаться освобождения следующего
void wio_switch() {
    cudaEventRecord(s_io.ev[s_io.slot], s_io.st);
    s_io.slot ^= 1;
    s_io.fill = 0;
    cudaEventSynchronize(s_io.ev[s_io.slot]);
}
}

extern "C" bool whisper_cuda_upload_begin(size_t cap) {
    (void)cap;   // ёмкость — WPP_BUF пула
    if (s_io.on) return true;
    s_io.st = wpp_take_stream();
    if (!s_io.st) return false;
    for (int i = 0; i < 2; ++i) {
        s_io.h[i] = wpp_take_buf();
        s_io.ev[i] = wpp_take_event();
        if (!s_io.h[i] || !s_io.ev[i]) { whisper_cuda_upload_end(); return false; }
        cudaEventRecord(s_io.ev[i], s_io.st);
    }
    s_io.cap = WPP_BUF; s_io.fill = 0; s_io.slot = 0; s_io.on = true;
    return true;
}

extern "C" void * whisper_cuda_upload_buf(size_t * cap) {
    if (!s_io.on) return nullptr;
    if (s_io.cap - s_io.fill < WIO_MIN) wio_switch();
    *cap = s_io.cap - s_io.fill;
    return (char *)s_io.h[s_io.slot] + s_io.fill;
}

extern "C" bool whisper_cuda_upload_commit(void * dst, size_t n) {
    if (cudaMemcpyAsync(dst, (char *)s_io.h[s_io.slot] + s_io.fill, n, cudaMemcpyHostToDevice, s_io.st) != cudaSuccess) return false;
    s_io.fill = (s_io.fill + n + 255) & ~(size_t)255;
    if (s_io.fill + WIO_MIN > s_io.cap) wio_switch();
    return true;
}

extern "C" void whisper_cuda_upload_end(void) {
    if (s_io.st) cudaStreamSynchronize(s_io.st);
    for (int i = 0; i < 2; ++i) { wpp_give_buf(s_io.h[i]); wpp_give_event(s_io.ev[i]); }
    wpp_give_stream(s_io.st);
    s_io = wio_stage{};
}

extern "C" bool whisper_cuda_d2d_batch(const void * const * src, void * const * dst, const size_t * n, int count) {
    cudaStream_t st = wpp_take_stream();
    if (!st) return false;
    bool ok = true;
    for (int i = 0; ok && i < count; ++i) {
        if (!n[i]) continue;
        ok = (src[i] ? cudaMemcpyAsync(dst[i], src[i], n[i], cudaMemcpyDeviceToDevice, st)
                     : cudaMemsetAsync(dst[i], 0, n[i], st)) == cudaSuccess;
    }
    ok = (cudaStreamSynchronize(st) == cudaSuccess) && ok;
    wpp_give_stream(st);
    return ok;
}
