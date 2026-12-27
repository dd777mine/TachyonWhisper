#pragma once
// [Wispher-Custom] whisper/encoder/enc_dump.cuh — дампы для дообучения квантования (scripts/ops/qat): WENC_DUMP=<папка>.
//   mel.bin    — mel окон всех вызовов энкодера подряд, пока не наберётся WENC_DUMP_MEL окон (по умолчанию 0 — только первый
//                вызов): на окно f32 [128][3000] (вход conv1, как его видит энкодер);
//   x_in.bin   — поток остатка c->s после conv/позиций (вход слоя 0) первого вызова, первые WENC_DUMP_WIN окон, fp16 [строк][1280];
//   l<il>.bin  — c->s после слоя il (те же строки).
// Порядок окон — как в пакете энкодера (после сортировки VAD). Включается ТОЛЬКО из whisper-encoder.cu.

static std::string s_dump_dir;
static int  s_dump_state = -1;     // -1 — не проверено, 0 — выкл., 1 — вкл.
static bool s_dump_first_done = false;
static long long s_dump_mel_left = 0;

static inline bool wenc_dump_on() {
    if (s_dump_state < 0) {
        const char * p = getenv("WENC_DUMP");
        s_dump_state = (p && *p) ? 1 : 0;
        if (s_dump_state) {
            s_dump_dir = p;
            s_dump_mel_left = getenv("WENC_DUMP_MEL") ? atoll(getenv("WENC_DUMP_MEL")) : 0;
            fprintf(stderr, "[Wispher-Custom] дамп энкодера -> %s (mel окон: %lld)\n", p, s_dump_mel_left);
        }
    }
    return s_dump_state == 1;
}
static inline int wenc_dump_win() {
    static const int w = getenv("WENC_DUMP_WIN") ? atoi(getenv("WENC_DUMP_WIN")) : 4;
    return w;
}

static void wenc_dump_write(const char * name, const void * dev, size_t bytes, cudaStream_t st, bool append) {
    std::vector<uint8_t> h(bytes);
    cudaStreamSynchronize(st);
    cudaMemcpy(h.data(), dev, bytes, cudaMemcpyDeviceToHost);
    const std::string path = s_dump_dir + "/" + name;
    if (FILE * f = fopen(path.c_str(), append ? "ab" : "wb")) { fwrite(h.data(), 1, bytes, f); fclose(f); }
}

// mel пакета: [B][128][3000] f32 на устройстве
static void wenc_dump_mel(const float * d_mel, int B, cudaStream_t st) {
    if (!wenc_dump_on()) return;
    long long nw = s_dump_first_done ? 0 : std::min<long long>(B, wenc_dump_win());
    if (s_dump_mel_left > 0) nw = std::min<long long>(B, s_dump_mel_left);
    if (nw <= 0) return;
    static bool first = true;
    wenc_dump_write("mel.bin", d_mel, (size_t)nw * 128 * 3000 * sizeof(float), st, !first);
    first = false;
    if (s_dump_mel_left > 0) s_dump_mel_left -= nw;
}

// поток остатка: tag "x_in" или номер слоя
static void wenc_dump_s(const whisper_cuda_enc_ctx * c, int il, cudaStream_t st) {
    if (!wenc_dump_on() || s_dump_first_done) return;
    const int rows = std::min(c->M, wenc_dump_win() * 1500);
    char nm[32];
    if (il < 0) snprintf(nm, sizeof nm, "x_in.bin"); else snprintf(nm, sizeof nm, "l%02d.bin", il);
    wenc_dump_write(nm, c->s, (size_t)rows * 1280 * sizeof(half), st, false);
}
// промежуточные буферы слоя WENC_DUMP_LAYER (по умолчанию -1 — нет): <tag>_l<il>.bin, fp16 [строк][cols]
static void wenc_dump_mid(int il, const char * tag, const half * p, size_t cols, int M, cudaStream_t st) {
    static const int L = getenv("WENC_DUMP_LAYER") ? atoi(getenv("WENC_DUMP_LAYER")) : -1;
    if (il != L || !wenc_dump_on() || s_dump_first_done) return;
    const int rows = std::min(M, wenc_dump_win() * 1500);
    char nm[48];
    snprintf(nm, sizeof nm, "%s_l%02d.bin", tag, il);
    wenc_dump_write(nm, p, (size_t)rows * cols * sizeof(half), st, false);
}
static inline void wenc_dump_done() { if (s_dump_state == 1) s_dump_first_done = true; }
