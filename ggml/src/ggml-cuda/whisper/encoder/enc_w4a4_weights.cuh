#pragma once
// [Wispher-Custom] whisper/encoder/enc_w4a4_weights.cuh — загрузка блоба 'W4A1' (scripts/ops/make_w4a4.py) в VRAM.
// Включается ТОЛЬКО из whisper-encoder.cu (единая единица трансляции).
//
// Включение боевого пути W4A4: WENC_W4A4_FILE=<блоб>. Веса уже в раскладке ядра (группа-мажор, слова 4x4, упакованные u),
// масштабы строк srow и bias — float. Узлы слоя: 0 — QKV (N 3840), 1 — Out, 2 — FC1 (строки переставлены: выбросы FC2 в конце),
// 3 — FC2 (столбцы: 4864 INT4 G32·u + 256 INT8; в массиве u после 38 слотов — 4 слота r8 = sw8/srow).
#include "../common/pinned_pipe.cuh"
#include "../common/h2d_gate.cuh"

struct wenc_w4a_node {
    int N = 0, K = 0;              // K — эффективная длина (FC2: число слотов * 128)
    uint8_t * w = nullptr;         // [K/128 слотов][N][64 Б]
    uint8_t * u = nullptr;         // множители групп (и r8 у FC2)
    float * srow = nullptr, * bias = nullptr;
};

enum { WENC_W4A_QKV = 0, WENC_W4A_OUT = 1, WENC_W4A_FC1 = 2, WENC_W4A_FC2 = 3 };
static wenc_w4a_node s_w4a[32][4];
static int s_w4a_nl = 0, s_w4a_k8 = 0, s_w4a_flags = 0;   // флаги блоба: бит 0 — Q и K повёрнуты H64 (INT4-внимание)
// Хвостовая секция 'W4X1' (необязательна): cross-K|V декодера, узел на слой (N 2560 = [K | V], bias [0 | b_v]) — проекция
// выхода энкодера одним W4A4-GEMM на слой (enc_cross_kv.cuh). WENC_W4X=0 — не использовать (старый путь INT8 x Q4_K).
static wenc_w4a_node s_w4x[8];
static int s_w4x_nl = 0;
// Секция 'W4C1' (необязательна): conv2 энкодера как GEMM, N 1280, K 3840 (im2col [отвод 3][канал 1280]), bias b2.
static wenc_w4a_node s_w4c;
static bool s_w4c_ok = false;

// Загрузка блоба (вызывается под s_w4a_mtx ровно один раз). Файл читается целиком, массивы раскладываются в одном
// выделении VRAM (выравнивание 256 Б) и копируются одной операцией: на WDDM сотни мелких cudaMalloc + синхронных копий
// стоили ~1 с на старте при конкуренции с загрузкой модели.
static uint8_t * s_w4a_dev = nullptr;
static bool wenc_w4a4_load_impl() {
    const char * path = getenv("WENC_W4A4_FILE");
    if (!path || !*path) return false;
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[Wispher-Custom] W4A4: не открыть %s\n", path); return false; }
    std::vector<uint8_t> file;
    {
#ifdef _WIN32
        _fseeki64(f, 0, SEEK_END);
#else
        fseeko(f, 0, SEEK_END);
#endif
#ifdef _WIN32
        const long long fsz = _ftelli64(f);
#else
        const long long fsz = (long long)ftello(f);
#endif
        fseek(f, 0, SEEK_SET);
        if (fsz <= 0) { fclose(f); return false; }
        file.resize((size_t)fsz);
        const size_t got = fread(file.data(), 1, file.size(), f);
        fclose(f);
        if (got != file.size()) { fprintf(stderr, "[Wispher-Custom] W4A4: блоб %s прочитан не полностью\n", path); return false; }
    }
    size_t pos = 0;
    auto rd = [&](void * dst, size_t n) { if (pos + n > file.size()) return false; memcpy(dst, file.data() + pos, n); pos += n; return true; };
    char magic[4]; uint32_t hdr[6];
    bool ok = rd(magic, 4) && memcmp(magic, "W4A1", 4) == 0 && rd(hdr, 24);
    const int nl = ok ? (int)hdr[0] : 0, K = ok ? (int)hdr[1] : 0, N1 = ok ? (int)hdr[2] : 0, K8 = ok ? (int)hdr[3] : 0;
    ok = ok && nl > 0 && nl <= 32 && K == 1280 && N1 == 5120 && K8 >= 256 && K8 <= 1024 && K8 % 256 == 0 && hdr[4] == 256;   // хвост INT8 FC2
    // разметка: для каждого массива — смещение в файле, размер, адрес указателя назначения
    struct arr_t { size_t off, sz; void ** dst; };
    std::vector<arr_t> arrs;
    auto node = [&](wenc_w4a_node & n, uint32_t needN, uint32_t needK) {
        uint32_t nk[2];
        if (!rd(nk, 8)) return false;
        if ((needN && nk[0] != needN) || (needK && nk[1] != needK)) return false;
        n.N = (int)nk[0]; n.K = (int)nk[1];
        void ** dst[4] = { (void **)&n.w, (void **)&n.u, (void **)&n.srow, (void **)&n.bias };
        for (int a = 0; a < 4; ++a) {
            uint64_t sz = 0;
            if (!rd(&sz, 8) || sz == 0 || sz >= (1ull << 31) || pos + sz > file.size()) return false;
            arrs.push_back({pos, (size_t)sz, dst[a]});
            pos += sz;
        }
        return true;
    };
    for (int il = 0; ok && il < nl; ++il)
        for (int nd = 0; ok && nd < 4; ++nd) ok = node(s_w4a[il][nd], 0, nd == 3 ? (uint32_t)(((N1 - K8) / 128 + K8 / 64) * 128) : 0u);
    if (!ok) { fprintf(stderr, "[Wispher-Custom] W4A4: блоб %s повреждён или не той версии — путь выключен\n", path); return false; }
    // хвостовые секции: 'W4X1' — cross-K|V декодера (N 2560, K 1280), 'W4C1' — conv2 (N 1280, K 3840)
    const size_t n_main = arrs.size();
    int xnl = 0; bool cok = false;
    char xm[4]; uint32_t xn = 0;
    while (pos < file.size() && rd(xm, 4) && rd(&xn, 4)) {
        const bool isx = memcmp(xm, "W4X1", 4) == 0, isc = memcmp(xm, "W4C1", 4) == 0;
        if (!(isx && xn > 0 && xn <= 8) && !(isc && xn == 1)) {
            fprintf(stderr, "[Wispher-Custom] W4A4: неизвестная хвостовая секция — пропуск остатка блоба\n");
            break;
        }
        const size_t mark = arrs.size();
        bool xok = true;
        for (int il = 0; xok && il < (int)xn; ++il)
            xok = node(isx ? s_w4x[il] : s_w4c, isx ? 2560u : 1280u, isx ? 1280u : 3840u);
        if (!xok) {
            arrs.resize(mark);
            fprintf(stderr, "[Wispher-Custom] W4A4: хвостовая секция %.4s повреждена — её путь выключен\n", xm);
            break;
        }
        if (isx) xnl = (int)xn; else cok = true;
    }
    (void)n_main;
    // одно выделение и одна копия: массивы подряд с выравниванием 256 Б
    size_t total = 0;
    std::vector<size_t> doff(arrs.size());
    for (size_t i = 0; i < arrs.size(); ++i) { doff[i] = total; total += (arrs[i].sz + 255) & ~(size_t)255; }
    // массивы сразу в pinned-буферы и асинхронно на GPU (без упаковки всего блоба в новый вектор и pageable-DMA)
    bool cp_ok = cudaMalloc(&s_w4a_dev, total) == cudaSuccess;
    if (cp_ok) whisper_cuda_h2d_gate_wait(1000);   // копии аудио VAD (критический путь) — первыми
    if (cp_ok) {
        wpp_pipe pp;
        bool okp = pp.begin((size_t)8 << 20);
        for (size_t i = 0; okp && i < arrs.size(); ++i) okp = pp.put(s_w4a_dev + doff[i], file.data() + arrs[i].off, arrs[i].sz);
        okp = okp && pp.flush() && pp.sync();
        pp.end();
        if (!okp) {
            std::vector<uint8_t> packed(total);
            for (size_t i = 0; i < arrs.size(); ++i) memcpy(packed.data() + doff[i], file.data() + arrs[i].off, arrs[i].sz);
            cp_ok = cudaMemcpy(s_w4a_dev, packed.data(), total, cudaMemcpyHostToDevice) == cudaSuccess;
        }
    }
    file.clear(); file.shrink_to_fit();
    if (!cp_ok) {
        fprintf(stderr, "[Wispher-Custom] W4A4: нет VRAM под блоб (%.0f МБ) — путь выключен\n", total / 1048576.0);
        if (s_w4a_dev) cudaFree(s_w4a_dev);
        s_w4a_dev = nullptr;
        return false;
    }
    for (size_t i = 0; i < arrs.size(); ++i) *arrs[i].dst = s_w4a_dev + doff[i];
    s_w4a_nl = nl; s_w4a_k8 = K8; s_w4a_flags = (int)hdr[5];
    s_w4x_nl = xnl; s_w4c_ok = cok;
    fprintf(stderr, "[Wispher-Custom] W4A4: загружено %d слоёв из %s (%.0f МБ VRAM), Q/K повёрнуты H64: %s, γ/β LN в весах: %s, cross-K|V слоёв: %d, conv2: %s\n",
            nl, path, total / 1048576.0, (s_w4a_flags & 1) ? "да" : "нет", (s_w4a_flags & 2) ? "да" : "нет", s_w4x_nl, s_w4c_ok ? "да" : "нет");
    return true;
}

// true — блоб загружен. Первый вызов читает файл (ошибка печатается один раз и путь выключается). Потокобезопасно:
// фоновая предзагрузка (whisper_cuda_preload_async) и первый слой энкодера не грузят блоб дважды — второй ждёт первого.
static std::mutex s_w4a_mtx;
static std::atomic<int> s_w4a_state{0};   // 0 — не пробовали, 1 — готово, -1 — нет/ошибка
static bool wenc_w4a4_load() {
    const int st = s_w4a_state.load(std::memory_order_acquire);
    if (st) return st > 0;
    std::lock_guard<std::mutex> lk(s_w4a_mtx);
    if (!s_w4a_state.load(std::memory_order_relaxed)) {
        s_w4a_state.store(wenc_w4a4_load_impl() ? 1 : -1, std::memory_order_release);
    }
    return s_w4a_state.load(std::memory_order_relaxed) > 0;
}

// Смешанная точность по слоям: WENC_A8_LAYERS="0-3,20,31" — эти слои идут INT8-путём (веса W4P модели, активации INT8),
// остальные — W4A4. Вход/выход слоя в обоих путях — остаточный поток c->s, слои взаимозаменяемы.
// По умолчанию "0,31": крайние слои самые чувствительные к INT4-активациям (2026-11-24: WER 31.7 -> 28.1–28.5% за +0.4–0.6 с,
// ~3%; все 32 слоя INT8 — 27.9% за +6.4 с). WENC_A8_LAYERS= (пусто) — все слои W4A4.
static inline uint64_t wenc_a8_layers() {
    static const uint64_t m = [] {
        uint64_t r = 0;
        const char * p = getenv("WENC_A8_LAYERS");
        if (!p) p = "0,31";
        while (p && *p) {
            char * e = nullptr;
            const long a = strtol(p, &e, 10);
            if (e == p) { ++p; continue; }
            long b = a;
            p = e;
            if (*p == '-') { b = strtol(p + 1, &e, 10); p = e; }
            for (long i = a; i <= b && i < 64; ++i) if (i >= 0) r |= 1ull << i;
            if (*p == ',') ++p;
        }
        if (r) fprintf(stderr, "[Wispher-Custom] слои энкодера INT8-путём (WENC_A8_LAYERS): маска 0x%llx\n", (unsigned long long)r);
        return r;
    }();
    return m;
}
static inline bool wenc_w4a4_on(int il) { return wenc_w4a4_load() && il < s_w4a_nl && !((wenc_a8_layers() >> il) & 1); }
// INT4-внимание (QKᵀ на m8n8k32) в пути W4A4 — только по WENC_ATTN_INT4=1; по умолчанию INT8 (2026-11-24: WER 38.4 -> 36.8%
// за +2% времени энкодера). Поворот H64 Q/K — в ядре квантования, если блоб его не содержит (флаг бит 0)
static inline bool wenc_attn_int4_on() {
    static const bool on = getenv("WENC_ATTN_INT4") && atoi(getenv("WENC_ATTN_INT4")) == 1;
    return on;
}
