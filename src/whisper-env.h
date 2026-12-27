#pragma once

// [Wispher-Custom] Единая точка чтения переменных окружения движка.
// Значения читаются ОДИН раз при первом обращении (read-once) и дальше неизменны.
// Добавляя ручку — добавь строку в таблицу ниже. Другого getenv в src/ быть не должно.
//
// | Переменная               | Тип/default                | Смысл                                               |
// |--------------------------|----------------------------|-----------------------------------------------------|
// | WHISPER_ENC_FUSE_OFF     | наличие; выкл              | отключить fused CUDA-энкодер (стоковый граф)        |
// | WHISPER_CROSS_FUSE_OFF   | наличие; выкл              | отключить fused cross-проекцию                      |
// | WHISPER_DEBUG_EMBD       | наличие; выкл              | печать первых 8 float embd_enc                      |
// | WHISPER_DUMP_EMBD        | наличие; выкл              | дамп embd первого энкодирования в scratch/*.bin     |
// | WHISPER_CUDA_MEL_OFF     | наличие; выкл              | отключить CUDA Mel                                  |
// | WHISPER_ENABLE_VAD_SORT  | наличие; выкл              | сортировка чанков по лог-мел энергии                |
// | WHISPER_TAIL_CUTOFF      | наличие; выкл              | tail cutoff последних 5% чанков                     |
// | WHISPER_KV_Q8            | 0/1; 1                     | self-KV в Q8_0 (нужен flash_attn+GPU)               |
// | WHISPER_KV_CROSS_Q4      | 0/1; 1                     | cross-KV в Q4_0                                     |
// | WHISPER_KV_CROSS_Q8      | 0/1; не задано (= !Q4)     | cross-KV в Q8_0                                     |
// | WHISPER_STREAM_PRIO      | int; -1                    | приоритет CUDA-стрима декодера                      |
// | WHISPER_PROLOGUE_CHUNKS  | int>=1; 64                 | чанков синхронного пролога                          |
// | WHISPER_ENC_STEP         | int>=1; 64                 | чанков за вызов enc_worker                          |
// | WHISPER_ENC_BATCH        | int>=1; не задано (=MAX)   | суб-батч энкодера (клэмп сверху MAX_ENCODER_BATCH)  |
// | WHISPER_LOOP_L1          | int>=1; 16                 | порог повторов периода 1 в loop-cutoff              |
// | WHISPER_NO_BATCHED       | 0/1; 0                     | запретить batched-диспетчер                         |
// | WHISPER_FORCE_BATCHED    | 0/1; 0                     | принудительно batched-диспетчер                     |
// | ANEFORGE_ENCODER         | путь; не задано            | каталог ANEForge-энкодера                           |
//
// Ручки WHISPER_WENC_* и WHISPER_ENC_LAYER_PROF живут в CUDA-модуле энкодера (там своя таблица).

#include <algorithm>
#include <cstdlib>

struct whisper_env_t {
    bool enc_fuse_off     = false;
    bool cross_fuse_off   = false;
    bool debug_embd       = false;
    bool dump_embd        = false;
    bool cuda_mel_off     = false;
    bool enable_vad_sort  = false;
    bool tail_cutoff      = false;

    bool kv_q8            = true;
    bool kv_cross_q4      = true;
    int  kv_cross_q8      = -1;   // -1 = не задано (тогда !kv_cross_q4)

    int  stream_prio      = -1;
    int  prologue_chunks  = 64;
    int  enc_step         = 64;
    int  enc_batch        = 0;    // 0 = не задано
    int  loop_l1          = 16;

    bool no_batched       = false;
    bool force_batched    = false;

    const char * aneforge_dir = nullptr;
};

namespace whisper_env_detail {
    inline bool has(const char * n) { return std::getenv(n) != nullptr; }
    inline bool flag(const char * n, bool def) { const char * v = std::getenv(n); return v ? (std::atoi(v) != 0) : def; }
    inline int  geti(const char * n, int def, int lo) { const char * v = std::getenv(n); return v ? std::max(lo, std::atoi(v)) : def; }
}

inline const whisper_env_t & whisper_env() {
    static const whisper_env_t e = []() {
        using namespace whisper_env_detail;
        whisper_env_t r;
        r.enc_fuse_off    = has("WHISPER_ENC_FUSE_OFF");
        r.cross_fuse_off  = has("WHISPER_CROSS_FUSE_OFF");
        r.debug_embd      = has("WHISPER_DEBUG_EMBD");
        r.dump_embd       = has("WHISPER_DUMP_EMBD");
        r.cuda_mel_off    = has("WHISPER_CUDA_MEL_OFF");
        r.enable_vad_sort = has("WHISPER_ENABLE_VAD_SORT");
        r.tail_cutoff     = has("WHISPER_TAIL_CUTOFF");
        r.kv_q8           = flag("WHISPER_KV_Q8", true);
        r.kv_cross_q4     = flag("WHISPER_KV_CROSS_Q4", true);   // [Wispher-Custom] 2026-11-19: Q4 по умолчанию (слов 14777 против 14774 у Q8)
        if (has("WHISPER_KV_CROSS_Q8")) r.kv_cross_q8 = flag("WHISPER_KV_CROSS_Q8", false) ? 1 : 0;
        if (const char * v = std::getenv("WHISPER_STREAM_PRIO")) r.stream_prio = std::atoi(v);
        r.prologue_chunks = geti("WHISPER_PROLOGUE_CHUNKS", 64, 1);
        r.enc_step        = geti("WHISPER_ENC_STEP", 64, 1);
        r.enc_batch       = geti("WHISPER_ENC_BATCH", 0, 1);
        r.loop_l1         = geti("WHISPER_LOOP_L1", 16, 1);
        r.no_batched      = flag("WHISPER_NO_BATCHED", false);
        r.force_batched   = flag("WHISPER_FORCE_BATCHED", false);
        r.aneforge_dir    = std::getenv("ANEFORGE_ENCODER");
        return r;
    }();
    return e;
}
