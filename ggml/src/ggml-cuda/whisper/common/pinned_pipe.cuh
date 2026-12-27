#pragma once
// [Wispher-Custom] whisper/common/pinned_pipe.cuh — конвейер выгрузки на GPU через два закреплённых (pinned) буфера:
// заполнение одного (fread из файла или memcpy), пока второй асинхронно копируется DMA (своя неблокирующая очередь).
//
// Пул (один на DLL: inline-функция со статикой): pinned-буферы по WPP_BUF, очереди и события выделяются один раз и
// возвращаются в пул, а не освобождаются. На WDDM cudaFreeHost стоит ~25–50 мс (неявная синхронизация с устройством),
// cudaStreamDestroy ~9 мс, cudaHostAlloc 8 МБ ~5–13 мс — на старте это сидело на критическом пути (профиль nsys).
// wpp_prewarm(n) — заранее наполнить пул (фоновый поток после создания CUDA-контекста).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <mutex>
#include <vector>

#define WPP_BUF ((size_t)8 << 20)

struct wpp_pool_t {
    std::mutex m;
    std::vector<void *> bufs;           // свободные буферы по WPP_BUF
    std::vector<cudaStream_t> streams;  // свободные неблокирующие очереди
    std::vector<cudaEvent_t> events;    // свободные события без замера времени
};
inline wpp_pool_t & wpp_pool() { static wpp_pool_t p; return p; }

inline void * wpp_take_buf() {
    auto & p = wpp_pool();
    {
        std::lock_guard<std::mutex> lk(p.m);
        if (!p.bufs.empty()) { void * b = p.bufs.back(); p.bufs.pop_back(); return b; }
    }
    void * b = nullptr;
    return cudaHostAlloc(&b, WPP_BUF, cudaHostAllocDefault) == cudaSuccess ? b : nullptr;
}
inline void wpp_give_buf(void * b) { if (!b) return; auto & p = wpp_pool(); std::lock_guard<std::mutex> lk(p.m); p.bufs.push_back(b); }

inline cudaStream_t wpp_take_stream() {
    auto & p = wpp_pool();
    {
        std::lock_guard<std::mutex> lk(p.m);
        if (!p.streams.empty()) { cudaStream_t s = p.streams.back(); p.streams.pop_back(); return s; }
    }
    cudaStream_t s = nullptr;
    return cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess ? s : nullptr;
}
inline void wpp_give_stream(cudaStream_t s) { if (!s) return; auto & p = wpp_pool(); std::lock_guard<std::mutex> lk(p.m); p.streams.push_back(s); }

inline cudaEvent_t wpp_take_event() {
    auto & p = wpp_pool();
    {
        std::lock_guard<std::mutex> lk(p.m);
        if (!p.events.empty()) { cudaEvent_t e = p.events.back(); p.events.pop_back(); return e; }
    }
    cudaEvent_t e = nullptr;
    return cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess ? e : nullptr;
}
inline void wpp_give_event(cudaEvent_t e) { if (!e) return; auto & p = wpp_pool(); std::lock_guard<std::mutex> lk(p.m); p.events.push_back(e); }

// наполнить пул до n_buf буферов, n_st очередей, n_ev событий
inline void wpp_prewarm(int n_buf, int n_st, int n_ev) {
    std::vector<void *> b; std::vector<cudaStream_t> s; std::vector<cudaEvent_t> e;
    {
        auto & p = wpp_pool(); std::lock_guard<std::mutex> lk(p.m);
        n_buf -= (int)p.bufs.size(); n_st -= (int)p.streams.size(); n_ev -= (int)p.events.size();
    }
    for (int i = 0; i < n_buf; ++i) { void * x = nullptr; if (cudaHostAlloc(&x, WPP_BUF, cudaHostAllocDefault) == cudaSuccess) b.push_back(x); }
    for (int i = 0; i < n_st; ++i) { cudaStream_t x = nullptr; if (cudaStreamCreateWithFlags(&x, cudaStreamNonBlocking) == cudaSuccess) s.push_back(x); }
    for (int i = 0; i < n_ev; ++i) { cudaEvent_t x = nullptr; if (cudaEventCreateWithFlags(&x, cudaEventDisableTiming) == cudaSuccess) e.push_back(x); }
    auto & p = wpp_pool(); std::lock_guard<std::mutex> lk(p.m);
    p.bufs.insert(p.bufs.end(), b.begin(), b.end());
    p.streams.insert(p.streams.end(), s.begin(), s.end());
    p.events.insert(p.events.end(), e.begin(), e.end());
}

struct wpp_pipe {
    void * h[2] = { nullptr, nullptr };
    cudaEvent_t ev[2] = { nullptr, nullptr };
    cudaStream_t st = nullptr;
    size_t cap = 0;
    int slot = 0;
    bool own = true;   // очередь из пула (иначе — внешняя, в пул не возвращается)
    double t_wait_ms = 0, t_fill_ms = 0;   // диагностика: ожидание свободного буфера / заполнение на хосте

    // ext — внешняя очередь (например, чтобы ядро перевода формата шло в той же очереди сразу после копии).
    // Ёмкость буфера — не больше WPP_BUF.
    bool begin(size_t cap_ = WPP_BUF, cudaStream_t ext = nullptr) {
        own = ext == nullptr;
        st = ext ? ext : wpp_take_stream();
        if (!st) { end(); return false; }
        for (int i = 0; i < 2; ++i) {
            h[i] = wpp_take_buf();
            ev[i] = wpp_take_event();
            if (!h[i] || !ev[i]) { end(); return false; }
            cudaEventRecord(ev[i], st);   // событие из пула могло быть записано в чужой очереди — перезаписать в своей
        }
        cap = std::min(cap_, WPP_BUF); slot = 0;
        return true;
    }
    // свободный буфер (его прошлая копия завершена)
    void * buf() {
        const auto a = std::chrono::steady_clock::now();
        cudaEventSynchronize(ev[slot]);
        t_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
        return h[slot];
    }
    // копия n байт текущего буфера в dst (асинхронно в очереди st; буфер вернётся в оборот после её завершения)
    bool commit(void * dst, size_t n) {
        if (cudaMemcpyAsync(dst, h[slot], n, cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
        cudaEventRecord(ev[slot], st);
        slot ^= 1;
        return true;
    }
    // файл [текущая позиция, +n) -> dst
    bool file_to_dev(FILE * f, void * dst, size_t n) {
        for (size_t off = 0; off < n; ) {
            const size_t k = std::min(cap, n - off);
            void * b = buf();
            if (fread(b, 1, k, f) != k) return false;
            if (!commit((char *)dst + off, k)) return false;
            off += k;
        }
        return true;
    }
    // хост (pageable) -> dst
    bool host_to_dev(const void * src, void * dst, size_t n) {
        for (size_t off = 0; off < n; ) {
            const size_t k = std::min(cap, n - off);
            void * b = buf();
            const auto a = std::chrono::steady_clock::now();
            memcpy(b, (const char *)src + off, k);
            t_fill_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
            if (!commit((char *)dst + off, k)) return false;
            off += k;
        }
        return true;
    }
    // упаковка: последовательная запись массивов в область устройства (адреса назначения неубывающие, допускаются
    // промежутки выравнивания — в них уходит мусор буфера). Соседние массивы копируются одной DMA-операцией.
    char * pk_h = nullptr, * pk_dst = nullptr;
    size_t pk_len = 0;
    bool put(void * dst_, const void * src, size_t n) {
        char * dst = (char *)dst_;
        const char * s = (const char *)src;
        while (n) {
            if (pk_h && (dst < pk_dst + pk_len || dst >= pk_dst + cap) && !flush()) return false;
            if (!pk_h) { pk_h = (char *)buf(); pk_dst = dst; pk_len = 0; }
            const size_t at = (size_t)(dst - pk_dst), k = std::min(cap - at, n);
            memcpy(pk_h + at, s, k);
            pk_len = at + k; dst += k; s += k; n -= k;
        }
        return true;
    }
    bool flush() {
        if (!pk_h) return true;
        pk_h = nullptr;
        return commit(pk_dst, pk_len);
    }
    bool sync() { return !st || cudaStreamSynchronize(st) == cudaSuccess; }
    // всё вернуть в пул (без cudaFreeHost / cudaStreamDestroy)
    void end() {
        if (st) cudaStreamSynchronize(st);
        for (int i = 0; i < 2; ++i) {
            wpp_give_buf(h[i]); wpp_give_event(ev[i]);
            h[i] = nullptr; ev[i] = nullptr;
        }
        if (st && own) wpp_give_stream(st);
        st = nullptr; cap = 0; slot = 0; own = true; pk_h = pk_dst = nullptr; pk_len = 0;
    }
    ~wpp_pipe() { end(); }
};
