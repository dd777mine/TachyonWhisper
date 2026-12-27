#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);
GGML_BACKEND_API void * ggml_backend_cuda_get_stream(ggml_backend_t backend);
GGML_BACKEND_API void   ggml_backend_cuda_set_stream_priority(ggml_backend_t backend, int priority);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

GGML_BACKEND_API void ggml_cuda_memcpy_d2d(void * dst, const void * src, size_t size);
GGML_BACKEND_API void ggml_cuda_set_base_suppressed(const uint8_t * h_suppressed, size_t size);
GGML_BACKEND_API void ggml_cuda_set_slot_finished(const uint8_t * h_finished, int B, void * stream_ptr = nullptr);
GGML_BACKEND_API void ggml_cuda_set_slot_chunk_id(const int32_t * h_chunk_id, int B, void * stream_ptr = nullptr);
GGML_BACKEND_API void ggml_cuda_fast_sample(
    const float * d_logits,
    int n_vocab,
    int B,
    int token_beg,
    bool suppress_blank,
    int token_eot,
    int token_blank_id,
    int * out_best_id,
    int * out_best_tid,
    void * stream_ptr = nullptr,
    const int32_t * h_ts_state = nullptr,   // [Wispher-Custom] правила таймкодов whisper на слот (WGS_TS_*), nullptr — без правил
    int max_initial_tid = -1);              // первый таймкод не дальше token_beg + max_initial_tid (-1 — без ограничения)
// [Wispher-Custom] состояние слота для правил таймкодов: биты 0..3 — флаги, с бита 8 — минимальный индекс таймкода (монотонность)
#define WGS_TS_LAST    1   // последний токен — таймкод
#define WGS_TS_PENULT  2   // предпоследний — таймкод (или токенов < 2)
#define WGS_TS_INITIAL 4   // первый токен окна после подсказки
#define WGS_TS_HAS     8   // в окне уже были таймкоды (действует минимальный индекс)
#define WGS_TS_NOEOT  16   // EOT запрещён: последний таймкод далеко от конца аудио окна (досчитать остаток)
#define WGS_TS_IDX_MASK 0xFFFF   // индекс таймкода: (st >> 8) & маска
#define WGS_TS_TEMP_SHIFT 24     // биты 24..27 — уровень температуры: T = 0.2 * уровень (0 — жадно)
#define WGS_TS_TEMP_STEP 0.2f
// Gumbel-шум выборки с температурой (общий для GPU и CPU): argmax(l + T*g) ~ softmax(l / T)
#if defined(__CUDACC__)
#define WGS_HD __host__ __device__
#else
#define WGS_HD
#endif
static inline WGS_HD uint32_t wgs_hash(uint32_t seed, int b, int i) {
    uint32_t x = seed * 0x9E3779B1u ^ (uint32_t) b * 0x85EBCA77u ^ (uint32_t) i * 0xC2B2AE3Du;
    x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
    return x;
}
// [Wispher-Custom] свой шаг декодера W4A8 (блоб WD41, scripts/ops/make_wdec.py) вместо ggml-графа.
// Пишет K/V шага в кэш self-внимания (q8_0) по тем же адресам, что ggml-путь; возвращает логиты устройства [B][n_vocab]
// (действительны до следующего вызова) или nullptr, если путь недоступен.
struct whisper_cuda_dec_args {
    int B;
    const int32_t * tokens, * positions;        // хост [B]
    const int32_t * cslots;                     // хост [B]: слот кэша self строки (nullptr — строка b = слот b); prefill
    void * k_self, * v_self; int n_ctx_slot;    // кэш self (q8_0), строк на слот
    int B_cache;                                // слотов в кэше self (шаг слоя кэша; B шага может быть меньше)
    const void * k_cross, * v_cross;            // кэш cross (q4_0)
    size_t cross_slot_stride; int n_audio_ctx_pad, S_cross;
    float kq_scale, eps;
    void * stream;
};
GGML_BACKEND_API const float * whisper_cuda_dec_step(const char * path, const struct whisper_cuda_dec_args * a);
// [Wispher-Custom] перенос строк [0, n_rows) кэша self (k и v, все n_layer слоёв) из слота src в слот dst (уплотнение слотов)
GGML_BACKEND_API void whisper_cuda_dec_move_slot(void * k_self, void * v_self, int n_ctx_slot, int B_cache, int n_layer,
                                                 int src, int dst, int n_rows, void * stream);
GGML_BACKEND_API void whisper_cuda_d2h(void * dst, const void * src, size_t size, void * stream);   // синхронная выгрузка (сверки)
// [Wispher-Custom] загрузка модели через два pinned-буфера: buf -> заполнить (fread) -> commit(dst, n); end ждёт копии
GGML_BACKEND_API bool   whisper_cuda_upload_begin(size_t cap);
// [Wispher-Custom] маска слоёв энкодера, идущих INT8-путём при боевом W4A4 (WENC_A8_LAYERS, по умолчанию 0 и 31):
// их матрицы ggml-модели загрузчик обязан грузить целиком
GGML_BACKEND_API uint64_t whisper_cuda_enc_a8_layers(void);
GGML_BACKEND_API void * whisper_cuda_upload_buf(size_t * cap);
GGML_BACKEND_API bool   whisper_cuda_upload_commit(void * dst, size_t n);
GGML_BACKEND_API void   whisper_cuda_upload_end(void);
// [Wispher-Custom] Пачка копий устройство -> устройство (src == nullptr — обнулить dst) в своей очереди, одна синхронизация.
GGML_BACKEND_API bool   whisper_cuda_d2d_batch(const void * const * src, void * const * dst, const size_t * n, int count);
// [Wispher-Custom] заранее (в фоне) выделить буферы mel под n_samples отсчётов (cudaMalloc сотен МБ на WDDM ~0.1–0.2 с)
GGML_BACKEND_API void   whisper_cuda_mel_reserve(size_t n_samples);
// [Wispher-Custom] фоновая предзагрузка блобов WENC_W4A4_FILE / WDEC_FILE (один раз за процесс) и ожидание её конца
GGML_BACKEND_API void whisper_cuda_preload_async(void);
GGML_BACKEND_API void whisper_cuda_preload_wait(void);
GGML_BACKEND_API bool ggml_cuda_dequantize_to_fp16(const void * src, void * dst, enum ggml_type type, int64_t k);

// Fast fused Conv1D on sm_75 Tensor Cores
GGML_BACKEND_API bool    whisper_cuda_conv1d_supported(void);
GGML_BACKEND_API bool    whisper_cuda_conv1d_fused(
    const float * d_mel,
    const void  * d_w1,
    const float * d_b1,
    const void  * d_w2,
    const float * d_b2,
    float       * d_out,
    int           n_ctx,
    int           B,
    void        * stream);
GGML_BACKEND_API float * whisper_cuda_conv1d_mel_staging(size_t bytes);
GGML_BACKEND_API void    whisper_cuda_conv1d_free_scratch(void);
// [Wispher-Custom] то же, но mel уже на GPU ([n_mel][n_len], d_mel): окна B чанков с кадров offs[b] собираются ядром (B <= 128)
GGML_BACKEND_API bool    whisper_cuda_conv1d_fused_dev(
    const float * d_mel,
    int           n_len,
    const int   * offs,
    const void  * d_w1,
    const float * d_b1,
    const void  * d_w2,
    const float * d_b2,
    float       * d_out,
    int           n_ctx,
    int           B,
    void        * stream);

// Fast fused Audio Encoder on sm_75 Tensor Cores
GGML_BACKEND_API bool whisper_cuda_enc_supported(void);
GGML_BACKEND_API bool whisper_cuda_encoder_fused_run(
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
    void        * stream,
    int           B_chunk = 1);
GGML_BACKEND_API bool whisper_cuda_enc_get_io_buffers(
    int      B_chunk,
    float ** out_d_conv,
    float ** out_d_enc,
    void   * stream_ptr);
GGML_BACKEND_API void whisper_cuda_encoder_free_scratch(void);

// Fast GPU cross-attention transpose and store to kv_cross
GGML_BACKEND_API void whisper_cuda_cross_transpose_store(
    const float * Kcross,
    const float * Vcross,
    void        * k_dst,
    void        * v_dst,
    int B, int slot_base, int il, int max_chunks,
    void * stream);

// Native INT8 Tensor Core Fused Cross-Attention Projection (Zero VRAM weight expansion)
GGML_BACKEND_API bool whisper_cuda_cross_proj_fused(
    const float  * d_enc_out,
    const void  ** layers_cross_k_w,
    const void  ** layers_cross_v_w,
    const float ** layers_cross_v_b,
    void         * kv_cross_k,
    void         * kv_cross_v,
    int            B_chunk,
    int            slot_base,
    int            max_chunks,
    void         * stream_ptr,
    int            kv_type = 1);

GGML_BACKEND_API void whisper_cuda_stream_sync(void * stream_ptr);

// Fast CUDA log-mel spectrogram computation
GGML_BACKEND_API bool whisper_cuda_mel_compute(
    const float * samples,
    int           n_samples,
    const float * hann_window,
    const float * filters_data,
    int           n_mel,
    int           n_fft,
    int           frame_size,
    int           frame_step,
    float       * out_mel,
    int           n_len,
    void        * stream_ptr);

GGML_BACKEND_API void whisper_cuda_mel_free_scratch(void);
// [Wispher-Custom] mel на GPU: out_mel == nullptr в whisper_cuda_mel_compute — результат остаётся на устройстве
// (whisper_cuda_mel_device), освобождается только буфер отсчётов. Ленивая копия на хост — whisper_cuda_mel_download.
GGML_BACKEND_API const float * whisper_cuda_mel_device(void);
GGML_BACKEND_API bool          whisper_cuda_mel_download(float * dst, size_t n_floats);
// Отсчёты для ближайшего whisper_cuda_mel_compute с n_samples == n_out собрать на GPU: нули + сегменты (src, len, dst)
// из d_src (устройство). Тогда compute не копирует samples с хоста. seg — хост, 3*n_seg int.
GGML_BACKEND_API bool          whisper_cuda_mel_stage_gather(const float * d_src, const int * seg, int n_seg, int n_out, void * stream);
GGML_BACKEND_API bool          whisper_cuda_mel_staged(int n_samples);

// [Wispher-Custom] Silero VAD v5 на GPU: веса в раскладке ggml (F32, F16 уже развёрнуты в F32)
typedef struct whisper_cuda_vad_weights {
    const float * stft;  // [258][256]
    const float * w0; const float * b0;   // [128][129][3], [128]
    const float * w1; const float * b1;   // [64][128][3],  [64]
    const float * w2; const float * b2;   // [64][64][3],   [64]
    const float * w3; const float * b3;   // [128][64][3],  [128]
    const float * wih; const float * bih; // [512][128], [512]
    const float * whh; const float * bhh; // [512][128], [512]
    const float * wf;  float bf;          // [128], скаляр
} whisper_cuda_vad_weights;

// Вероятности речи для каждого окна 512 отсчётов (n_chunks = ceil(n_samples/512)), probs — хост.
GGML_BACKEND_API bool whisper_cuda_vad_probs(const float * samples, int n_samples, const whisper_cuda_vad_weights * w,
                                             float * probs, int n_chunks, void * stream_ptr);
GGML_BACKEND_API void whisper_cuda_vad_free(void);
// [Wispher-Custom] Копия всего аудио последнего whisper_cuda_vad_probs на GPU (если хватило VRAM): указатель, если key/n совпадают.
GGML_BACKEND_API const float * whisper_cuda_vad_device_samples(const float * key, int n_samples);
GGML_BACKEND_API void          whisper_cuda_vad_release_samples(void);
// [Wispher-Custom] То же по PCM16 моно: отсчёты int16 копируются на GPU (вдвое меньше байт по шине) и переводятся во float
// прямо в копию всего аудио (x/32768, как на хосте). Копия на GPU обязательна: без запаса VRAM — false (зовите float-путь).
// Ключ копии не задан, пока не вызван whisper_cuda_vad_rekey (указатель хостового float-буфера тех же отсчётов).
GGML_BACKEND_API bool whisper_cuda_vad_probs_pcm16(const short * pcm, int n_samples, const whisper_cuda_vad_weights * w,
                                                   float * probs, int n_chunks);
GGML_BACKEND_API void whisper_cuda_vad_rekey(const float * key, int n_samples);
// [Wispher-Custom] Копия всего аудио на GPU по длине (ключ ещё не привязан) — для раннего mel в фоне.
GGML_BACKEND_API const float * whisper_cuda_vad_device_samples_n(int n_samples);
// [Wispher-Custom] Ранний mel: сборка сегментов + mel на своей очереди (keep_dev), результат запоминается по (seg, n_out, n_len,
// filters). Ближайшие stage_gather + compute с теми же аргументами не считают заново. false — не удалось (обычный путь).
GGML_BACKEND_API bool whisper_cuda_mel_precompute(const float * d_src, const int * seg, int n_seg, int n_out,
                                                  const float * hann_window, const float * filters_data, int n_mel, int n_fft,
                                                  int frame_size, int frame_step, int n_len);

#ifdef  __cplusplus
}
#endif
