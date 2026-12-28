// ggml/src/ggml-cuda/whisper-encoder.cu
// Fast Fused Audio Encoder for Whisper Large-v3-Turbo on NVIDIA Turing (sm_75+)
// Implements 32-layer Transformer forward pass with zero-copy VRAM execution.

#include "common.cuh"
#include "whisper-encoder.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <mutex>
#include <thread>
#include <chrono>
#include <unordered_map>
#include <vector>

// [Wispher-Custom] общие примитивы (одна копия на все модули)
#include "whisper/common/ptx_sm75.cuh"
#include "whisper/common/math.cuh"


// [Wispher-Custom] Ядра энкодера разнесены по whisper/encoder/*.cuh (порядок включения = порядок зависимостей).
#include "whisper/encoder/enc_defs.cuh"
#include "whisper/encoder/enc_prep_quant.cuh"
#include "whisper/encoder/enc_gemm_int8.cuh"
#include "whisper/encoder/enc_gemm_w4p.cuh"
#include "whisper/encoder/enc_gemm_row.cuh"
#include "whisper/encoder/enc_weights_w4.cuh"
#include "whisper/encoder/enc_quant_w4.cuh"
#include "whisper/encoder/enc_gemm_w4a4.cuh"
#include "whisper/encoder/enc_norm.cuh"
#include "whisper/encoder/enc_attn.cuh"
#include "whisper/encoder/enc_attn_int8.cuh"
#include "whisper/encoder/enc_h4_emul.cuh"
#include "whisper/encoder/enc_w4g_emul.cuh"
#include "whisper/encoder/enc_calib.cuh"           // [Wispher-Custom] калибровка GPTQ (WENC_CALIB)
#include <type_traits>
#include "whisper/encoder/enc_w4a4_weights.cuh"   // [Wispher-Custom] боевой W4A4 (WENC_W4A4_FILE)
#include "whisper/encoder/enc_w4a4_quant.cuh"
#include "whisper/encoder/enc_attn_int4.cuh"
#include "whisper/encoder/enc_w4a4_gemm.cuh"
#include "whisper/encoder/enc_w4a4_layer.cuh"
#include "whisper/encoder/enc_w4a4_conv.cuh"      // [Wispher-Custom] conv2 на W4A4 (секция W4C1)

// ---------------------------------------------------------------------------
//  7. Weight cache implementation (Raw block_q4_K pointers, zero extra VRAM)
// ---------------------------------------------------------------------------
static std::mutex                                                  g_wenc_mu;
static std::unordered_map<const void *, whisper_cuda_enc_layer_w*> g_wenc_map;

static float * wenc_make_f32(const void * src, int64_t n, bool is_f16, cudaStream_t stream) {
    if (!src) return nullptr;
    float * d = nullptr;
    if (cudaMalloc(&d, (size_t)n * sizeof(float)) != cudaSuccess) { cudaGetLastError(); return nullptr; }
    if (is_f16) {
        cudaMemcpyAsync(d, src, (size_t)n * sizeof(half), cudaMemcpyDeviceToDevice, stream);
    } else {
        cudaMemcpyAsync(d, src, (size_t)n * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    }
    return d;
}

whisper_cuda_enc_layer_w * whisper_cuda_enc_layer_w_get(
        const void * d_w_qkv_q4k, const void * d_w_o_q4k,
        const void * d_w_0_q4k,   const void * d_w_1_q4k,
        const void * d_b_qkv,     const void * d_b_o,
        const void * d_b_0,       const void * d_b_1,
        const void * d_ln1_w,     const void * d_ln1_b,
        const void * d_ln2_w,     const void * d_ln2_b,
        int K, int N1, int N2, int bias_is_f16, int ln_is_f16,
        cudaStream_t stream)
{
    std::lock_guard<std::mutex> lk(g_wenc_mu);
    auto it = g_wenc_map.find(d_w_0_q4k);
    if (it != g_wenc_map.end()) return it->second;

    auto * w = new whisper_cuda_enc_layer_w();
    w->K = K; w->N1 = N1; w->N2 = N2;
    w->ln_is_f16 = ln_is_f16;
    w->ln1_w = d_ln1_w; w->ln1_b = d_ln1_b;
    w->ln2_w = d_ln2_w; w->ln2_b = d_ln2_b;
    w->src_w0_q4k = d_w_0_q4k; w->src_w1_q4k = d_w_1_q4k;
    w->src_wqkv_q4k = d_w_qkv_q4k; w->src_wo_q4k = d_w_o_q4k;

    // Weights remain strictly resident in VRAM as block_q4_K (ZERO FP16 expansion!)
    w->w_0   = d_w_0_q4k;
    w->w_1   = d_w_1_q4k;
    w->w_qkv = d_w_qkv_q4k;
    w->w_o   = d_w_o_q4k;

    w->b_0   = wenc_make_f32(d_b_0,   N1, bias_is_f16, stream);
    w->b_1   = wenc_make_f32(d_b_1,   N2, bias_is_f16, stream);
    w->b_qkv = wenc_make_f32(d_b_qkv, 3 * K, bias_is_f16, stream);
    w->b_o   = wenc_make_f32(d_b_o,   K,   bias_is_f16, stream);

    w->s_qkv = nullptr;
    w->s_o   = nullptr;
    w->s_0   = nullptr;
    w->s_1   = nullptr;

    w->w4_qkv = nullptr; w->sw_qkv = nullptr;
    w->w4_o   = nullptr; w->sw_o   = nullptr;
    w->w4_0   = nullptr; w->sw_0   = nullptr;
    w->w4_1   = nullptr; w->sw_1   = nullptr;

    // Определение формата W4P по заголовку нагрузки (magic + размеры N,K — исключает ложное срабатывание на Q4_K)
    auto is_w4p = [&](const void * p, int N_, int K_) {
        uint32_t h[3] = {0, 0, 0};
        if (!p || cudaMemcpy(h, p, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) return 0;
        return (h[0] == WENC_W4P_MAGIC && h[1] == (uint32_t)N_ && h[2] == (uint32_t)K_) ? 1 : 0;
    };
    w->w4p_qkv = is_w4p(d_w_qkv_q4k, K,  K);
    w->w4p_o   = is_w4p(d_w_o_q4k,   K,  K);
    w->w4p_0   = is_w4p(d_w_0_q4k,   N1, K);
    w->w4p_1   = is_w4p(d_w_1_q4k,   N2, N1);
    if (w->w4p_qkv || w->w4p_o || w->w4p_0 || w->w4p_1) {
        static bool s_logged = false;
        if (!s_logged) { s_logged = true; fprintf(stderr, "[Wispher-Custom] Веса W4P: QKV=%d Out=%d FC1=%d FC2=%d (INT8-mma, деквант 4->8 бит в регистрах)\n", w->w4p_qkv, w->w4p_o, w->w4p_0, w->w4p_1); }
    } else {
        wenc_convert_weights_w4a4(w, stream);   // Hadamard-W4A4 по плану точности (только для Q4_K-весов)
    }

    g_wenc_map[d_w_0_q4k] = w;
    return w;
}

void whisper_cuda_enc_layer_w_free(whisper_cuda_enc_layer_w * w) {
    if (!w) return;
    // Weights belong to model backend and use in-place packing (0 bytes extra VRAM)
    for (float * p : {w->b_0, w->b_1, w->b_qkv, w->b_o, w->s_qkv, w->s_o, w->s_0, w->s_1}) if (p) cudaFree(p);
    delete w;
}

void whisper_cuda_enc_layer_w_free_all() {
    std::lock_guard<std::mutex> lk(g_wenc_mu);
    for (auto & kv : g_wenc_map) whisper_cuda_enc_layer_w_free(kv.second);
    g_wenc_map.clear();
}

// ---------------------------------------------------------------------------
//  8. Workspace creation / destruction
// ---------------------------------------------------------------------------
whisper_cuda_enc_ctx * whisper_cuda_enc_ctx_create(int M, cudaStream_t stream) {
    GGML_ASSERT(M <= 16 * WENC_M && "whisper_cuda_enc_ctx_create: M > 16*WENC_M (B_enc <= 16)");
    auto * c = new whisper_cuda_enc_ctx();
    const int max_M = std::max(M, 16 * WENC_M); // Выделяем с запасом под B_enc=16
    c->M     = M;
    c->max_M = max_M;
    int dev = 0; cudaGetDevice(&dev);
    c->device = dev;

    const size_t m = (size_t)max_M;
    const size_t m_padded = ((size_t(m) + 1023) / 1024) * 1024;
    cudaMalloc(&c->s,   m * WENC_K * sizeof(half));
    cudaMalloc(&c->o,   m_padded * 1792 * sizeof(half)); // holds Attention O [0..1280) and scales/y0 [1280..1792)
    cudaMalloc(&c->y1,  m * WENC_N1 * sizeof(half)); // Full M x N1 buffer (245.76 MB) for FC1/FC2
    c->qkv = c->y1; // Safe aliasing: qkv (184.32 MB) and y1 (245.76 MB) are strictly sequential, saving 184.32 MB VRAM!
    c->vt = nullptr;
    cudaMalloc(&c->rs,  m * 2 * sizeof(float));

    cudaMalloc(&c->d_conv_buf, m * WENC_K * sizeof(float));
    cudaMalloc(&c->d_enc_buf,  m * WENC_K * sizeof(float));
    cudaMalloc(&c->w8, (size_t)WENC_K * WENC_N1);   // [Wispher-Custom] транзитный INT8-scratch для W4P-GEMM
    cudaMalloc(&c->arow, m_padded * sizeof(float));  // [Wispher-Custom] масштаб строки активаций (строчный GEMM)
    cudaMalloc(&c->snb, (size_t)WENC_N1 * sizeof(float));

    // Zero-VRAM Buffer Separation: Af in d_conv_buf (122.88 MB), Af4 in d_enc_buf (122.88 MB) to prevent CTA WAR hazards
    c->Af4     = (uint32_t *)c->d_enc_buf;
    c->Af      = (uint32_t *)c->d_conv_buf;

    char * o_scales = (char *)c->o + m_padded * WENC_K * sizeof(half);
    c->Asum    = (int16_t *)o_scales;
    c->Ascale  = (__half *)(o_scales + m_padded * (WENC_N1 / 32) * sizeof(int16_t));
    c->Ascale4 = (__half *)((char *)c->Ascale + m_padded * (WENC_N1 / 128) * sizeof(__half));
    c->Ay0_4   = (__half *)((char *)c->Ascale4 + m_padded * (WENC_N1 / 64) * sizeof(__half));
    c->Asum2   = (int16_t *)c->y1;
    c->Ascale2 = (__half *)((char *)c->y1 + m_padded * (WENC_N1 / 32) * sizeof(int16_t));
    c->xn      = c->s;

    cudaMemsetAsync(c->rs, 0, m * 2 * sizeof(float), stream);
    return c;
}

void whisper_cuda_enc_ctx_free(whisper_cuda_enc_ctx * c) {
    if (!c) return;
    for (half * p : {c->s, c->o, c->y1, c->vt}) if (p) cudaFree(p);
    if (c->rs)         cudaFree(c->rs);
    if (c->d_conv_buf) cudaFree(c->d_conv_buf);
    if (c->d_enc_buf)  cudaFree(c->d_enc_buf);
    if (c->w8)         cudaFree(c->w8);
    if (c->arow)       cudaFree(c->arow);
    if (c->snb)        cudaFree(c->snb);
    delete c;
}



#include "whisper/encoder/enc_dump.cuh"   // [Wispher-Custom] дампы для дообучения квантования (WENC_DUMP)
#include "whisper/encoder/enc_layer.cuh"

// ---------------------------------------------------------------------------
//  10. Full Encoder Forward
// ---------------------------------------------------------------------------
cudaError_t whisper_cuda_enc_forward(
        whisper_cuda_enc_ctx            * c,
        const whisper_cuda_enc_layer_w ** layers,
        int                               n_layers,
        const float                     * d_conv_out,
        const float                     * d_e_pe,
        float                           * d_enc_out,
        const float                     * ln_scale_w,
        const float                     * ln_scale_b,
        float                             eps,
        cudaStream_t                      stream)
{
    if (!c || !layers || (!d_conv_out && !s_wconv_in_s) || !d_enc_out) return cudaErrorInvalidValue;

    const int M = c->M;
    const int K = WENC_K;



    static const bool s_dbg_wenc = (getenv("WHISPER_DEBUG_WENC") != nullptr);

    // Step 0: Input prep (transpose conv output + add e_pe -> c->s in FP16)
    int nthreads = 256;
    int nblocks  = (M * K + nthreads - 1) / nthreads;
    if (s_wconv_in_s) {   // [Wispher-Custom] conv2 на W4A4 уже записал GELU(conv2) в c->s: только + e_pe
        s_wconv_in_s = false;
        if (d_e_pe) wenc_add_pe_kernel<<<(unsigned)(((size_t)M * 160 + 255) / 256), 256, 0, stream>>>(c->s, d_e_pe, M);
    } else {
        wenc_prep_input_kernel<<<nblocks, nthreads, 0, stream>>>(d_conv_out, d_e_pe, c->s, M, K);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    wenc_dump_s(c, -1, stream);   // [Wispher-Custom] дамп для дообучения квантования (WENC_DUMP)

    if (s_dbg_wenc) {
        cudaStreamSynchronize(stream);
        float h_conv[4] = {0};
        half  h_s[4]    = {0};
        half  h_s1498[4] = {0};
        cudaMemcpy(h_conv, d_conv_out, sizeof(h_conv), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_s, c->s, sizeof(h_s), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_s1498, c->s + 1498 * 1280, sizeof(h_s1498), cudaMemcpyDeviceToHost);
        fprintf(stderr, "[WENC DBG] Step 0: d_conv_out = %f %f %f %f | c->s = %f %f %f %f | s1498 = %f %f %f %f\n",
            h_conv[0], h_conv[1], h_conv[2], h_conv[3],
            __half2float(h_s[0]), __half2float(h_s[1]), __half2float(h_s[2]), __half2float(h_s[3]),
            __half2float(h_s1498[0]), __half2float(h_s1498[1]), __half2float(h_s1498[2]), __half2float(h_s1498[3]));
    }

    // Step 1: Run 32 layers (via CUDA Graph when available, else eager)
    e = wenc_encoder_run(c, layers, n_layers, eps, stream);
    if (e != cudaSuccess) return e;

    if (s_dbg_wenc) {
        cudaStreamSynchronize(stream);
        half h_s[4] = {0};
        cudaMemcpy(h_s, c->s, sizeof(h_s), cudaMemcpyDeviceToHost);
        fprintf(stderr, "[WENC DBG] Step 1: after 32 layers c->s = %f %f %f %f\n",
            __half2float(h_s[0]), __half2float(h_s[1]), __half2float(h_s[2]), __half2float(h_s[3]));
    }

    // Step 2: Final LayerNorm stats on c->s
    wenc_ln_stats_kernel<1280, 256><<<M, 256, 0, stream>>>(c->s, c->rs);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;

    // Step 3: Final LayerNorm apply -> writes float directly to d_enc_out [1280, 1500]
    wenc_final_norm_kernel<1280, 256><<<M, 256, 0, stream>>>(
        c->s, c->rs, ln_scale_w, ln_scale_b, d_enc_out, M, eps);

    if (const char * dump = getenv("WHISPER_ENC_DUMP")) {   // [Wispher-Custom] отладка: выход энкодера первого вызова (первые 4 чанка) для сравнения качества
        static bool done = false;
        if (!done) {
            done = true; cudaStreamSynchronize(stream);
            const size_t n = (size_t)std::min(M, 6000) * 1280; std::vector<float> h(n);
            cudaMemcpy(h.data(), d_enc_out, n * 4, cudaMemcpyDeviceToHost);
            if (FILE * f = fopen(dump, "wb")) { fwrite(h.data(), 4, n, f); fclose(f); }
        }
    }
    if (s_dbg_wenc) {
        cudaStreamSynchronize(stream);
        float h_enc[4] = {0};
        cudaMemcpy(h_enc, d_enc_out, sizeof(h_enc), cudaMemcpyDeviceToHost);
        fprintf(stderr, "[WENC DBG] Step 3: d_enc_out = %f %f %f %f (d_enc_out ptr=%p)\n",
            h_enc[0], h_enc[1], h_enc[2], h_enc[3], (void*)d_enc_out);
    }

    wenc_calib_done();   // [Wispher-Custom] калибровка GPTQ — только первый вызов
    wenc_dump_done();
    return cudaGetLastError();
}

bool whisper_cuda_enc_supported(void) {
    int dev = 0, cc_major = 0, cc_minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev);
    // Turing (7.5) проверен; Ampere и Ada (8.x) собираются из тех же ядер, но на железе не проверялись.
    // Hopper и новее (9.0+) не подходят: там нет int4-инструкций mma.
    return (cc_major == 7 && cc_minor == 5) || cc_major == 8;
}

static whisper_cuda_enc_ctx * g_enc_ctx = nullptr;

extern "C" GGML_BACKEND_API bool whisper_cuda_enc_get_io_buffers(
    int      B_chunk,
    float ** out_d_conv,
    float ** out_d_enc,
    void   * stream_ptr)
{
    if (!whisper_cuda_enc_supported()) return false;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const int M = std::max(1, B_chunk) * WENC_M;
    if (g_enc_ctx && g_enc_ctx->max_M < M) {
        whisper_cuda_enc_ctx_free(g_enc_ctx);
        g_enc_ctx = nullptr;
    }

    if (!g_enc_ctx) {
        g_enc_ctx = whisper_cuda_enc_ctx_create(M, stream);
        if (!g_enc_ctx) return false;
    }
    g_enc_ctx->M = M;
    *out_d_conv = g_enc_ctx->d_conv_buf;
    *out_d_enc  = g_enc_ctx->d_enc_buf;
    return true;
}

extern "C" uint64_t whisper_cuda_enc_a8_layers(void) { return wenc_a8_layers(); }
// [Wispher-Custom] дамп mel пакета (вызывается из whisper-conv.cu): [B][128][3000] f32 на устройстве
extern "C" void whisper_cuda_dump_mel(const float * d_mel, int B, void * stream) { wenc_dump_mel(d_mel, B, (cudaStream_t)stream); }

// [Wispher-Custom] conv2 на W4A4 (вызывается из whisper-conv.cu): только когда выход свёртки идёт в слитый энкодер
// (d_out — d_conv_buf его контекста); тогда conv1 пишет время-мажор, а conv2 — сразу в c->s.
extern "C" bool whisper_cuda_conv2_w4a4_ready(const float * d_out) {
    return g_enc_ctx && d_out == g_enc_ctx->d_conv_buf && wenc_w4c_enabled();
}
extern "C" bool whisper_cuda_conv2_w4a4(const void * h1, int B, void * stream) {
    if (!g_enc_ctx || B * 1500 > g_enc_ctx->max_M) return false;
    return wenc_conv2_w4a4(g_enc_ctx, (const half *)h1, B, (cudaStream_t)stream) == cudaSuccess;
}

bool whisper_cuda_encoder_fused_run(
    int           n_layers,
    const void ** layers_w_qkv,
    const void ** layers_w_o,
    const void ** layers_w_0,
    const void ** layers_w_1,
    const float ** layers_b_qkv,
    const float ** layers_b_o,
    const float ** layers_b_0,
    const float ** layers_b_1,
    const void ** layers_ln1_w,
    const void ** layers_ln1_b,
    const void ** layers_ln2_w,
    const void ** layers_ln2_b,
    const float * d_conv_out,
    const float * d_e_pe,
    float       * d_enc_out,
    const float * ln_scale_w,
    const float * ln_scale_b,
    float         eps,
    void        * stream_ptr,
    int           B_chunk)
{
    if (!whisper_cuda_enc_supported()) return false;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    if (B_chunk <= 0) B_chunk = 1;
    const int M = B_chunk * WENC_M;

    if (g_enc_ctx && g_enc_ctx->max_M < M) {
        whisper_cuda_enc_ctx_free(g_enc_ctx);
        g_enc_ctx = nullptr;
    }

    if (!g_enc_ctx) {
        g_enc_ctx = whisper_cuda_enc_ctx_create(M, stream);
        if (!g_enc_ctx) return false;
    }
    g_enc_ctx->M = M;

    const whisper_cuda_enc_layer_w * layer_banks[64];
    for (int il = 0; il < n_layers; ++il) {
        layer_banks[il] = whisper_cuda_enc_layer_w_get(
            layers_w_qkv[il], layers_w_o[il], layers_w_0[il], layers_w_1[il],
            layers_b_qkv[il], layers_b_o[il], layers_b_0[il], layers_b_1[il],
            layers_ln1_w[il], layers_ln1_b[il], layers_ln2_w[il], layers_ln2_b[il],
            WENC_K, WENC_N1, WENC_N2, 0, 0, stream);
        if (!layer_banks[il]) return false;
    }

    cudaError_t err = whisper_cuda_enc_forward(
        g_enc_ctx, layer_banks, n_layers, d_conv_out, d_e_pe, d_enc_out,
        ln_scale_w, ln_scale_b, eps, stream);

    if (err != cudaSuccess) {
        fprintf(stderr, "[wenc] whisper_cuda_enc_forward error: %s\n", cudaGetErrorString(err));
        return false;
    }

    return true;
}

void whisper_cuda_encoder_free_scratch(void) {
    if (g_enc_ctx) {
        whisper_cuda_enc_ctx_free(g_enc_ctx);
        g_enc_ctx = nullptr;
    }
    whisper_cuda_enc_layer_w_free_all();
    wenc_free_tmp_w4();
}

// [Wispher-Custom] Фоновая предзагрузка блобов (W4A4 энкодера, W4A8 декодера): чтение файлов и H2D идут параллельно VAD/mel,
// а не в первом слое энкодера (~0.2 с простоя GPU на старте). Загрузчики потокобезопасны: первый пользователь ждёт поток.
bool whisper_cuda_wdec_preload();   // whisper-dec-attn.cu (dec_step.cuh)
static std::thread s_preload_thr;
static std::once_flag s_preload_once;
void whisper_cuda_preload_async(void) {
    std::call_once(s_preload_once, [] {
        // [Wispher-Custom] устройство — внутри потока: первый вызов CUDA-рантайма (cudaGetDevice) инициализирует его ~22 мс,
        // и в главном потоке это задерживало чтение WAV и загрузку модели. Свежий поток получает устройство по умолчанию (0),
        // как и главный поток до первого cudaSetDevice.
        s_preload_thr = std::thread([] {
            int dev = 0;
            cudaGetDevice(&dev);
            static const bool tl = getenv("WHISPER_TIMELINE") != nullptr;
            auto mark = [](const char * w) {
                if (tl) fprintf(stderr, "[Wispher-Custom] предзагрузка (abs %.1f): %s\n",
                                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(), w);
            };
            mark("поток запущен");
            cudaSetDevice(dev);
            cudaFree(nullptr);
            mark("CUDA-контекст готов");
            // пул pinned-буферов/очередей/событий для конвейеров загрузки (VAD, модель, блобы) — параллельно чтению блоба
            std::thread pw([] { wpp_prewarm(8, 4, 12); });
            const int64_t t0 = ggml_time_us();
            wenc_w4a4_load();
            mark("W4A4 загружен");
            whisper_cuda_wdec_preload();
            mark("WDEC загружен");
            pw.join();
            fprintf(stderr, "[Wispher-Custom] предзагрузка блобов в фоне: %.1f мс\n", (ggml_time_us() - t0) / 1000.0);
        });
    });
}
void whisper_cuda_preload_wait(void) {
    if (s_preload_thr.joinable()) s_preload_thr.join();
}

#include "whisper/encoder/enc_cross_kv.cuh"
