#pragma once
// [Wispher-Custom] whisper/decoder/dec_step.cuh — свой шаг декодера целиком (вместо ggml-графа): загрузка блоба WD41,
// буферы, последовательность ядер слоя. Включается ТОЛЬКО из whisper-dec-attn.cu (после dec_state.cuh и ядер внимания).
//
// Слой: prep(LN) -> QKV -> K/V в q8_0-кэш + маска -> self-внимание -> prep -> O -> prep(+x, LN) -> cross-Q -> cross-внимание
//       -> prep -> cross-O -> prep(+x, LN) -> FC1 -> prep(GELU, K=5120) -> FC2 (4 части по K) -> prep(+x, LN следующего слоя).
// Логиты: финальный LN (γ/β вшиты в узел логитов) -> GEMM N = Vp, пишутся первые V столбцов [B][V].
#include <vector>
#include <cstdio>
#include <atomic>
#include <mutex>
#include "../common/pinned_pipe.cuh"
#include "../common/h2d_gate.cuh"

struct wdq_node { const uint8_t * w = nullptr, * u = nullptr; const float * srow = nullptr, * bias = nullptr; int N = 0, K = 0; };

struct wdq_model {
    std::atomic<int> state{0};   // 0 — не загружен, 1 — готов, -1 — ошибка
    int nl = 0, D = 0, F = 0, V = 0, Vp = 0, nctx = 0, nsm = 40;
    std::vector<wdq_node> nodes;                 // nl*6 + 1 (логиты)
    const __half * te = nullptr; const float * pe = nullptr;
    uint8_t * dev = nullptr;
    float * x = nullptr, * qkv = nullptr, * part = nullptr, * qc = nullptr, * att = nullptr, * h = nullptr, * logits = nullptr, * sa = nullptr;
    uint8_t * hi = nullptr, * lo = nullptr;
    int * tok = nullptr, * pos = nullptr, * cs = nullptr, * h_pin = nullptr;   // устройство/pinned: [токены | позиции | слоты] по 64
    __half * mask = nullptr;
};
static wdq_model s_wdq;

static bool wdq_load(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[Wispher-Custom] WDEC: нет файла %s\n", path); return false; }
    std::vector<uint8_t> buf;
    fseek(f, 0, SEEK_END); const long sz = ftell(f); fseek(f, 0, SEEK_SET);
    buf.resize((size_t)sz);
    const bool rd = fread(buf.data(), 1, buf.size(), f) == buf.size();
    fclose(f);
    if (!rd || sz < 36 || memcmp(buf.data(), "WD41", 4) != 0) { fprintf(stderr, "[Wispher-Custom] WDEC: плохой блоб %s\n", path); return false; }
    uint32_t hd[8];
    memcpy(hd, buf.data() + 4, sizeof(hd));
    auto & M = s_wdq;
    M.nl = (int)hd[0]; M.D = (int)hd[1]; M.F = (int)hd[2]; M.V = (int)hd[3]; M.Vp = (int)hd[4]; M.nctx = (int)hd[5];
    if (M.D != 1280 || M.F != 5120 || M.nl < 1 || M.Vp % 16) { fprintf(stderr, "[Wispher-Custom] WDEC: размеры не поддержаны\n"); return false; }

    // разбор: массивы копируются в одну область устройства с выравниванием 256
    struct arr { size_t src, size, dst; };
    std::vector<arr> arrs;
    size_t off = 36, total = 0;
    auto take = [&]() -> size_t {
        uint64_t n; memcpy(&n, buf.data() + off, 8); off += 8;
        arrs.push_back({ off, (size_t)n, total });
        off += (size_t)n; total += ((size_t)n + 255) & ~(size_t)255;
        return arrs.size() - 1;
    };
    const int nn = M.nl * 6 + 1;
    std::vector<int> nN(nn), nK(nn); std::vector<size_t> ia(nn * 4);
    for (int i = 0; i < nn; ++i) {
        uint32_t nk[2]; memcpy(nk, buf.data() + off, 8); off += 8;
        nN[i] = (int)nk[0]; nK[i] = (int)nk[1];
        for (int q = 0; q < 4; ++q) ia[i * 4 + q] = take();
    }
    const size_t ite = take(), ipe = take();
    if (off != buf.size()) { fprintf(stderr, "[Wispher-Custom] WDEC: длина блоба не сходится\n"); return false; }
    CUDA_CHECK(cudaMalloc(&M.dev, total));
    whisper_cuda_h2d_gate_wait(1500);   // копии аудио VAD (критический путь) — первыми
    {   // массивы сразу в pinned-буферы и асинхронно на GPU (без промежуточной копии всего блоба и pageable-DMA)
        wpp_pipe pp;
        bool okp = pp.begin((size_t)8 << 20);
        for (size_t i = 0; okp && i < arrs.size(); ++i) okp = pp.put(M.dev + arrs[i].dst, buf.data() + arrs[i].src, arrs[i].size);
        okp = okp && pp.flush() && pp.sync();
        pp.end();
        if (!okp) {
            std::vector<uint8_t> stage(total);
            for (const auto & a : arrs) memcpy(stage.data() + a.dst, buf.data() + a.src, a.size);
            CUDA_CHECK(cudaMemcpy(M.dev, stage.data(), total, cudaMemcpyHostToDevice));
        }
    }
    M.nodes.resize(nn);
    for (int i = 0; i < nn; ++i) {
        auto & nd = M.nodes[i];
        nd.N = nN[i]; nd.K = nK[i];
        nd.w = M.dev + arrs[ia[i * 4 + 0]].dst; nd.u = M.dev + arrs[ia[i * 4 + 1]].dst;
        nd.srow = (const float *)(M.dev + arrs[ia[i * 4 + 2]].dst); nd.bias = (const float *)(M.dev + arrs[ia[i * 4 + 3]].dst);
    }
    M.te = (const __half *)(M.dev + arrs[ite].dst); M.pe = (const float *)(M.dev + arrs[ipe].dst);

    const int D = M.D, F = M.F;
    CUDA_CHECK(cudaMalloc(&M.x, 64 * D * 4));
    CUDA_CHECK(cudaMalloc(&M.qkv, 64 * 3 * D * 4));
    CUDA_CHECK(cudaMalloc(&M.part, 4 * 64 * D * 4));
    CUDA_CHECK(cudaMalloc(&M.qc, 64 * D * 4));
    CUDA_CHECK(cudaMalloc(&M.att, 64 * D * 4));
    CUDA_CHECK(cudaMalloc(&M.h, 64 * F * 4));
    CUDA_CHECK(cudaMalloc(&M.logits, (size_t)64 * M.V * 4));
    CUDA_CHECK(cudaMalloc(&M.sa, (size_t)(F / 128) * WDQ_MP * 4));
    CUDA_CHECK(cudaMalloc(&M.hi, (size_t)(F / 128) * WDQ_SLOT));
    CUDA_CHECK(cudaMalloc(&M.lo, (size_t)(F / 128) * WDQ_SLOT));
    CUDA_CHECK(cudaMalloc(&M.tok, 3 * 64 * 4));
    M.pos = M.tok + 64;
    M.cs  = M.tok + 128;
    CUDA_CHECK(cudaMalloc(&M.mask, (size_t)64 * M.nctx * 2));
    CUDA_CHECK(cudaHostAlloc(&M.h_pin, 3 * 64 * 4, cudaHostAllocDefault));
    int dev = 0; CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&M.nsm, cudaDevAttrMultiProcessorCount, dev));
    fprintf(stderr, "[Wispher-Custom] WDEC: свой декодер W4A8 загружен (%d слоёв, %.0f МБ на устройстве)\n", M.nl, total / 1048576.0);
    return true;
}

static void wdq_gemm(const wdq_node & nd, int B, float * out, int ldo, int nvalid, cudaStream_t st) {
    const int gy = nd.K / (128 * WDQ_KS), tiles = nd.N / 8;
    const dim3 grid(std::max(1, std::min(tiles, s_wdq.nsm / gy)), gy);
    const size_t ps = (size_t)64 * ldo;
#define WDQ_L(MT) wdec_gemm_kernel<MT><<<grid, 32 * WDQ_KS, 2 * WDQ_KS * MT * 2 * 32 * 4, st>>>(s_wdq.hi, s_wdq.lo, s_wdq.sa,                       nd.w, nd.u, nd.srow, nd.bias, nd.N, nvalid, B, out, ldo, ps)
    if (B <= 16) WDQ_L(2); else if (B <= 32) WDQ_L(4); else WDQ_L(8);
#undef WDQ_L
}

template<int K, int MODE, bool LN>
static void wdq_prep(const wdec_prep_args & p, cudaStream_t st) {
    wdec_prep_kernel<K, MODE, LN><<<WDQ_MP, K / 8, 0, st>>>(p);
}

void whisper_cuda_dec_move_slot(void * k_self, void * v_self, int n_ctx_slot, int B_cache, int n_layer,
                                int src, int dst, int n_rows, void * stream) {
    if (n_rows <= 0 || src == dst) return;
    const size_t row = 1360, slot = (size_t)n_ctx_slot * row, layer = slot * B_cache;
    for (void * base : { k_self, v_self }) {
        char * b = (char *)base;
        CUDA_CHECK(cudaMemcpy2DAsync(b + dst * slot, layer, b + src * slot, layer, (size_t)n_rows * row, n_layer,
                                     cudaMemcpyDeviceToDevice, (cudaStream_t)stream));
    }
}

void whisper_cuda_d2h(void * dst, const void * src, size_t size, void * stream) {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToHost, (cudaStream_t)stream));
    CUDA_CHECK(cudaStreamSynchronize((cudaStream_t)stream));
}

// Потокобезопасная загрузка (фоновая предзагрузка и первый шаг декодера не грузят блоб дважды)
static std::mutex s_wdq_mtx;
static bool wdq_ensure(const char * path) {
    const int st = s_wdq.state.load(std::memory_order_acquire);
    if (st) return st > 0;
    std::lock_guard<std::mutex> lk(s_wdq_mtx);
    if (!s_wdq.state.load(std::memory_order_relaxed)) {
        s_wdq.state.store(wdq_load(path) ? 1 : -1, std::memory_order_release);
    }
    return s_wdq.state.load(std::memory_order_relaxed) > 0;
}

// [Wispher-Custom] предзагрузка блоба WDEC_FILE (зовётся из фонового потока whisper_cuda_preload_async)
bool whisper_cuda_wdec_preload() {
    const char * path = getenv("WDEC_FILE");
    return path && *path && wdq_ensure(path);
}

static void wdq_scratch() {
    const int H = s_wdq.D / WDEC_D;
    if (s_scratch_allocated_B < 64) {   // буферы частичных сумм cross-внимания (общие с ggml-путём)
        if (s_d_partial_O) cudaFree(s_d_partial_O);
        if (s_d_partial_m) cudaFree(s_d_partial_m);
        if (s_d_partial_l) cudaFree(s_d_partial_l);
        CUDA_CHECK(cudaMalloc(&s_d_partial_O, (size_t)64 * H * WDEC_SPLIT_K * WDEC_D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s_d_partial_m, (size_t)64 * H * WDEC_SPLIT_K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s_d_partial_l, (size_t)64 * H * WDEC_SPLIT_K * sizeof(float)));
        s_scratch_allocated_B = 64;
    }
}

// Последовательность ядер шага (копия токенов/позиций из h_pin -> все слои -> логиты). Снимается в CUDA-граф.
static void wdq_enqueue(const whisper_cuda_dec_args * a, cudaStream_t st) {
    auto & M = s_wdq;
    const int B = a->B, D = M.D, F = M.F, H = D / WDEC_D;
    CUDA_CHECK(cudaMemcpyAsync(M.tok, M.h_pin, 3 * 64 * 4, cudaMemcpyHostToDevice, st));

    wdec_prep_args p = {};
    p.B = B; p.nctx = M.nctx; p.x = M.x; p.tok = M.tok; p.pos = M.pos; p.te = M.te; p.pe = M.pe;
    p.hi = M.hi; p.lo = M.lo; p.sa = M.sa; p.eps = a->eps; p.part = M.part; p.part_stride = (size_t)64 * D;
    wdq_prep<1280, WDP_EMBED, true>(p, st);

    const size_t row_self = 1360, slot_self = (size_t)a->n_ctx_slot * row_self, layer_self = slot_self * a->B_cache;
    const size_t head_cross = (size_t)36 * a->n_audio_ctx_pad, layer_cross = (size_t)128 * a->cross_slot_stride;
    // cross-внимание: WDEC_XATTN=0 — прежний Split-K q4_0; WDEC_XEPS — порог веса p = exp(s - max), ниже которого V не читается
    static const bool  xs_on  = !(getenv("WDEC_XATTN") && atoi(getenv("WDEC_XATTN")) == 0);
    static const float xs_eps = getenv("WDEC_XEPS") ? (float)atof(getenv("WDEC_XEPS")) : 1e-3f;   // 1e-3: логиты 0.242 против 0.240

    for (int il = 0; il < M.nl; ++il) {
        const wdq_node * nd = &M.nodes[il * 6];
        char * kl = (char *)a->k_self + il * layer_self, * vl = (char *)a->v_self + il * layer_self;

        wdq_gemm(nd[0], B, M.qkv, 3 * D, 3 * D, st);
        wdec_kv_store_kernel<<<B, 256, 0, st>>>(M.qkv, B, M.pos, M.cs, s_d_slot_finished, a->n_ctx_slot, kl, vl, M.mask, M.nctx, il == 0);
        wdec_flash_self_kernel_q8_0<<<dim3(H, B), 128, 0, st>>>(
            (const char *)M.qkv, kl, vl, (const char *)M.mask, (char *)M.att, s_d_slot_finished, M.nctx, 1.0f,
            WDEC_D * 4, 3 * D * 4, row_self, 68, slot_self, row_self, 68, slot_self, (int64_t)M.nctx * 2, WDEC_D * 4, D * 4, M.cs);
        p.in = M.att;
        wdq_prep<1280, WDP_IN, false>(p, st);
        wdq_gemm(nd[1], B, M.part, D, D, st);
        p.nparts = 1;
        wdq_prep<1280, WDP_RESID, true>(p, st);

        wdq_gemm(nd[2], B, M.qc, D, D, st);
        const char * kc = (const char *)a->k_cross + il * layer_cross, * vc = (const char *)a->v_cross + il * layer_cross;
        if (xs_on && a->S_cross <= WXS_SMAX) {   // своё ядро: точный max, V только по весомым токенам
            wdec_xattn_sparse_kernel<<<dim3(H, B), WXS_THREADS, 0, st>>>(M.qc, kc, vc, M.att, s_d_slot_finished, s_d_slot_chunk_id,
                a->S_cross, a->kq_scale, xs_eps, (int64_t)head_cross, (int64_t)a->cross_slot_stride, D);
        } else {
            wdec_flash_cross_split_kernel_q4_0<<<dim3(WDEC_SPLIT_K, H, B), WDEC_THREADS, 0, st>>>(
                M.qc, kc, vc, s_d_partial_O, s_d_partial_m, s_d_partial_l, s_d_slot_finished, s_d_slot_chunk_id,
                a->S_cross, a->kq_scale, WDEC_D, D, 36, head_cross, a->cross_slot_stride, 36, head_cross, a->cross_slot_stride);
            wdec_flash_reduce_kernel_f32<<<dim3(H, B), WDEC_D, 0, st>>>(s_d_partial_O, s_d_partial_m, s_d_partial_l, M.att,
                                                                       s_d_slot_finished, WDEC_D, D);
        }
        wdq_prep<1280, WDP_IN, false>(p, st);
        wdq_gemm(nd[3], B, M.part, D, D, st);
        wdq_prep<1280, WDP_RESID, true>(p, st);

        wdq_gemm(nd[4], B, M.h, F, F, st);
        p.in = M.h;
        wdq_prep<5120, WDP_GELU, false>(p, st);
        wdq_gemm(nd[5], B, M.part, D, D, st);
        p.nparts = nd[5].K / (128 * WDQ_KS);
        wdq_prep<1280, WDP_RESID, true>(p, st);
    }
    wdq_gemm(M.nodes[M.nl * 6], B, M.logits, M.V, M.V, st);
}

// Граф шага: ~63 запуска на WDDM стоят ~0.6 мс хоста на шаг (в хвосте после энкодера GPU их ждёт) — один cudaGraphLaunch.
// Ключ — всё, что вшито в узлы (B, адреса кэшей и буферов слотов, размеры cross); при смене — переснимаем. WDEC_GRAPH=0 — без графа.
struct wdq_graph_key {
    int B, B_cache, S_cross, n_audio_ctx_pad, n_ctx_slot;
    const void * k_self, * v_self, * k_cross, * v_cross, * fin, * cid, * po;
    size_t cross_slot_stride; float kq_scale, eps; cudaStream_t st;
};
struct wdq_graph_ent { wdq_graph_key key; cudaGraphExec_t exec = nullptr; };
static wdq_graph_ent s_wdq_graph[WDQ_MP + 1];

const float * whisper_cuda_dec_step(const char * path, const whisper_cuda_dec_args * a) {
    auto & M = s_wdq;
    if (!wdq_ensure(path)) return nullptr;
    if (a->B < 1 || a->B > WDQ_MP) return nullptr;
    const int B = a->B;
    cudaStream_t st = (cudaStream_t)a->stream;
    wdq_scratch();
    memcpy(M.h_pin, a->tokens, B * 4);
    memcpy(M.h_pin + 64, a->positions, B * 4);
    for (int b = 0; b < B; ++b) M.h_pin[128 + b] = a->cslots ? a->cslots[b] : b;

    static const bool graph_on = !(getenv("WDEC_GRAPH") && atoi(getenv("WDEC_GRAPH")) == 0);
    if (!graph_on) {
        wdq_enqueue(a, st);
        CUDA_CHECK(cudaGetLastError());
        return M.logits;
    }
    wdq_graph_key k;
    memset(&k, 0, sizeof(k));
    k.B = B; k.B_cache = a->B_cache; k.S_cross = a->S_cross; k.n_audio_ctx_pad = a->n_audio_ctx_pad; k.n_ctx_slot = a->n_ctx_slot;
    k.k_self = a->k_self; k.v_self = a->v_self; k.k_cross = a->k_cross; k.v_cross = a->v_cross;
    k.fin = s_d_slot_finished; k.cid = s_d_slot_chunk_id; k.po = s_d_partial_O;
    k.cross_slot_stride = a->cross_slot_stride; k.kq_scale = a->kq_scale; k.eps = a->eps; k.st = st;
    auto & e = s_wdq_graph[B];
    if (!e.exec || memcmp(&e.key, &k, sizeof(k)) != 0) {
        if (e.exec) { CUDA_CHECK(cudaGraphExecDestroy(e.exec)); e.exec = nullptr; }
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        wdq_enqueue(a, st);
        CUDA_CHECK(cudaStreamEndCapture(st, &g));
        CUDA_CHECK(cudaGraphInstantiate(&e.exec, g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
        e.key = k;
    }
    CUDA_CHECK(cudaGraphLaunch(e.exec, st));
    return M.logits;
}
