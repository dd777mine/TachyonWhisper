// src/batched/continuous.cpp
// [Wispher-Custom] Непрерывный декодер: пролог энкодера, фоновый энкодер-поток, B слотов, кольцо kv_cross.
// Вынесено из full_batched.cpp (шаг 6b): логика функций не менялась.

#include "session.h"

#include "../whisper-vram-audit.h"
#include "../whisper-env.h"
#include "ggml-cuda.h"   // флаги состояния слота WGS_TS_* для выборки

#include <cmath>
#include <cstdlib>

bool batched_decode_continuous(BatchedSession & s) {
    auto * ctx = s.ctx;
    auto * state = s.state;
    auto * state_enc = s.state_enc;
    auto & params = s.params;
    const auto & prompt_init = s.prompt_init;
    const int B = s.B;
    const int n_chunks = s.n_chunks;
    const int seek_start = s.seek_start;
    const bool vad_sort_enabled = s.vad_sort_enabled;
    const auto & chunk_order = s.chunk_order;
    const bool can_fast_sample = s.can_fast_sample;
    const auto & vocab = ctx->vocab;
    auto extract_segments_for_chunk = [&](int c, const std::vector<whisper_token_data> & t) { batched_extract_segments(s, c, t); };

        const int B_eff = std::min(B, n_chunks);
        whisper_kv_cache_clear(state->kv_self);

        struct ContinuousSlot {
            int chunk_idx;  // global chunk index in [0, n_chunks)
            int pool_slot;  // in [0, WHISPER_MAX_CHUNKS)
            int pos;        // 0 .. 447
            int prompt_idx; // 0 .. prompt.size() - 1 (следующий не поданный токен подсказки)
            bool in_prompt;
            bool finished;
            whisper_token last_token;
            int win_cs;     // [Wispher-Custom] длина аудио окна, сантисекунды (для запрета раннего EOT)
            int temp_lvl;   // [Wispher-Custom] уровень температуры выборки (T = 0.2 * уровень), растёт при петле
            std::vector<whisper_token_data> tokens;
            std::vector<whisper_token> prompt;   // [Wispher-Custom] подсказка окна: [<|startofprev|> контекст] + prompt_init
        };

        std::vector<ContinuousSlot> slots(B_eff);
        std::vector<std::vector<whisper_token_data>> all_chunk_tokens(n_chunks);
        std::vector<bool> chunk_encoded(n_chunks, false);
        std::vector<bool> chunk_done(n_chunks, false);

        std::mutex mu;
        std::condition_variable cv_enc;
        std::condition_variable cv_dec;
        std::atomic<bool> enc_failed{false};
        std::atomic<bool> user_aborted{false};

        const int prompt_len = (int) prompt_init.size();
        // [Wispher-Custom] лимит токенов на окно: WHISPER_BATCH_MAX_TOKENS (по умолчанию 224 = n_text_ctx/2, как в whisper;
        // прежние 115 молча обрезали плотные окна: 146 из 275 окон при VAD-упаковке)
        static const int s_env_max_tok = getenv("WHISPER_BATCH_MAX_TOKENS") ? atoi(getenv("WHISPER_BATCH_MAX_TOKENS")) : 224;
        const int max_tokens = (params.max_tokens > 0) ? params.max_tokens : s_env_max_tok;
        int n_end_eot = 0, n_end_max = 0, n_end_loop = 0;   // причины завершения окон
        int n_loop_cut_tok = 0;                              // отрезано токенов повторов
        int n_loop_retry = 0;                                // откатов петли с повышением температуры
        // [Wispher-Custom] предел уровня температуры после петли (5 -> T до 1.0, как whisper); 0 — сразу обрыв окна
        static const int s_loop_temp_max = getenv("WHISPER_LOOP_TEMP_MAX") ? atoi(getenv("WHISPER_LOOP_TEMP_MAX")) : 5;
        // [Wispher-Custom] VAD-упаковка: окно (кроме хвостового) сплошь речь, а пакетный путь не делает seek к последнему
        // таймкоду — ранний EOT терял остаток окна (126–187 окон из 275, 1150–2074 с аудио). Пока последний таймкод дальше
        // 2 с от конца аудио окна, выборка запрещает EOT (WGS_TS_NOEOT): модель досчитывает остаток в том же контексте.
        // WHISPER_VAD_EOT_KEEP=1 — без запрета.
        const bool eot_guard = state->has_vad_segments && getenv("WHISPER_VAD_EOT_KEEP") == nullptr;
        constexpr int EOT_GUARD_CS = 200;
        // длина речи в окне: конец последнего сегмента VAD в окне (окна выровнены по сегментам, хвост — тишина)
        auto win_cs_of = [&](int c) {
            const int real_c = vad_sort_enabled ? chunk_order[c] : c;
            const int len = std::min(3000, s.seek_end - (seek_start + real_c * 3000));
            const int w = seek_start / 3000 + real_c;
            if (seek_start % 3000 == 0 && w < (int) state->vad_win_speech_cs.size()) return std::min(len, state->vad_win_speech_cs[w]);
            return len;
        };
        int n_short = 0; long long lost_cs = 0;   // диагностика недосчитанных хвостов окон
        // [Wispher-Custom] контекст прошлого окна: подсказка + окно не длиннее n_text_ctx (448)
        const int ctx_budget = std::max(0, std::min(s.ctx_tokens, ctx->model.hparams.n_text_ctx - max_tokens - prompt_len - 1));
        std::vector<std::vector<whisper_token>> chunk_ctx(n_chunks);   // контекст, с которым шло окно (для цепочки потока)
        std::vector<int> chunk_temp(n_chunks, 0);                      // итоговый уровень температуры окна
        std::vector<char> chunk_assigned(n_chunks, 0);
        int n_ctx_windows = 0; long long n_ctx_tok_total = 0;

        // 1. Pipeline Prologue: encode the first batch of chunks (default 64) into Region 0 (slot_base_offset = 0)
        const int req_pro = whisper_env().prologue_chunks;
        const int prologue_count = std::min(req_pro, n_chunks);
        const int64_t t_pro_0 = ggml_time_us();
        if (prologue_count > 0) {
            if (!whisper_encode_internal_batched(*ctx, *state_enc, state->mel, seek_start, 0, prologue_count,
                    params.n_threads, params.abort_callback, params.abort_callback_user_data,
                    vad_sort_enabled ? chunk_order.data() : nullptr, 0)) {
                WHISPER_LOG_ERROR("%s: failed to encode prologue chunks (count %d)\n", __func__, prologue_count);
                return false;
            }
            for (int c = 0; c < prologue_count; ++c) {
                chunk_encoded[c] = true;
            }
        }
        const int64_t t_pro_1 = ggml_time_us();
        fprintf(stderr, "[STREAMING PIPELINE] Prologue encoded %d chunks in %.3f s (%.2f ms/chunk)\n",
            prologue_count, (t_pro_1 - t_pro_0) * 1e-6, (t_pro_1 - t_pro_0) * 1e-3 / std::max(1, prologue_count));
        whisper_print_vram_audit("pipeline: after prologue");

        // 2. Background encoder thread for streaming all remaining chunks into WHISPER_MAX_CHUNKS-slot ring buffer
        std::thread enc_worker;
        if (prologue_count < n_chunks) {
            enc_worker = std::thread([&]() {
                int enc_chunk = prologue_count;
                const int ENC_CHUNK_STEP = whisper_env().enc_step;

                while (enc_chunk < n_chunks && !user_aborted.load()) {
                    const int enc_count = std::min({ENC_CHUNK_STEP, n_chunks - enc_chunk, (int)WHISPER_MAX_CHUNKS - (enc_chunk % WHISPER_MAX_CHUNKS)});
                    const int slot_base = enc_chunk % WHISPER_MAX_CHUNKS;

                    // If enc_chunk >= WHISPER_MAX_CHUNKS, the slots [slot_base .. slot_base + enc_count - 1]
                    // were previously used by prior chunks [enc_chunk - WHISPER_MAX_CHUNKS .. enc_chunk - WHISPER_MAX_CHUNKS + enc_count - 1].
                    // Wait until all those prior chunks are completed!
                    if (enc_chunk >= WHISPER_MAX_CHUNKS) {
                        const int prior_start = enc_chunk - WHISPER_MAX_CHUNKS;
                        const int prior_end = prior_start + enc_count;
                        std::unique_lock<std::mutex> lock(mu);
                        cv_enc.wait(lock, [&]() {
                            if (user_aborted.load()) return true;
                            for (int c = prior_start; c < prior_end && c < n_chunks; ++c) {
                                if (!chunk_done[c]) return false;
                            }
                            return true;
                        });
                        if (user_aborted.load()) break;
                    }

                    const int64_t t_e0 = ggml_time_us();
                    if (!whisper_encode_internal_batched(*ctx, *state_enc, state->mel, seek_start, enc_chunk, enc_count,
                            params.n_threads, params.abort_callback, params.abort_callback_user_data,
                            vad_sort_enabled ? chunk_order.data() : nullptr, slot_base)) {
                        WHISPER_LOG_ERROR("%s: streaming encoder failed at chunk %d\n", __func__, enc_chunk);
                        enc_failed.store(true);
                        cv_dec.notify_all();
                        return;
                    }
                    const int64_t t_e1 = ggml_time_us();
                    fprintf(stderr, "[ENC WORKER] chunks %3d..%3d (slot_base %d) encoded in %.3f s\n",
                        enc_chunk, enc_chunk + enc_count - 1, slot_base, (t_e1 - t_e0) * 1e-6);

                    {
                        std::lock_guard<std::mutex> lock(mu);
                        for (int c = enc_chunk; c < enc_chunk + enc_count; ++c) {
                            chunk_encoded[c] = true;
                        }
                    }
                    cv_dec.notify_all();

                    enc_chunk += enc_count;
                }
            });
        }

        // 3. Initialize continuous decoder slots: active only for prologue chunks;
        // remaining slots start idle (finished = true) and will be claimed as enc_worker produces them.
        int next_chunk_to_assign = 0;   // первое не назначенное окно (глобальный порядок)
        int total_chunks_finished = 0;
        // [Wispher-Custom] следующее окно для слота: закодированное, не назначенное, предшественник по потоку готов
        auto pick_chunk = [&]() -> int {
            std::lock_guard<std::mutex> lock(mu);
            for (int g = next_chunk_to_assign; g < n_chunks; ++g) {
                if (chunk_assigned[g]) continue;
                if (!chunk_encoded[g]) break;   // энкодер идёт по порядку
                const int pr = s.chunk_pred.empty() ? -1 : s.chunk_pred[g];
                if (pr < 0 || chunk_done[pr]) return g;
            }
            return -1;
        };
        auto take_chunk = [&](int g) {
            chunk_assigned[g] = 1;
            while (next_chunk_to_assign < n_chunks && chunk_assigned[next_chunk_to_assign]) ++next_chunk_to_assign;
        };

        for (int b = 0; b < B_eff; ++b) {
            slots[b].chunk_idx = -1;
            slots[b].pool_slot = 0;
            slots[b].pos = 0;
            slots[b].prompt_idx = 0;
            slots[b].in_prompt = false;
            slots[b].finished = true;
            slots[b].last_token = 0;
            slots[b].tokens.clear();
        }

        auto assign_slot = [&](int b, int c_new) {
            slots[b].chunk_idx = c_new;
            slots[b].pool_slot = c_new % WHISPER_MAX_CHUNKS;
            slots[b].pos = 0;
            slots[b].prompt_idx = 0;
            slots[b].in_prompt = true;
            slots[b].finished = false;
            slots[b].last_token = 0;
            slots[b].win_cs = win_cs_of(c_new);
            slots[b].temp_lvl = 0;
            slots[b].tokens.clear();
            slots[b].tokens.reserve(max_tokens);
            // подсказка: контекст — хвост (контекст + текст) предыдущего окна потока; после досчёта с T >= 0.6 — сброс (whisper)
            auto & cx = chunk_ctx[c_new];
            cx.clear();
            const int pr = s.chunk_pred.empty() ? -1 : s.chunk_pred[c_new];
            if (ctx_budget > 0 && pr >= 0 && chunk_temp[pr] < 3) {
                std::vector<whisper_token> all = chunk_ctx[pr];
                for (const auto & t : all_chunk_tokens[pr]) if (t.id != vocab.token_eot) all.push_back(t.id);
                const int n_take = std::min<int>(ctx_budget, (int) all.size());
                cx.assign(all.end() - n_take, all.end());
            }
            slots[b].prompt.clear();
            if (!cx.empty()) {
                slots[b].prompt.push_back(whisper_token_prev(ctx));
                slots[b].prompt.insert(slots[b].prompt.end(), cx.begin(), cx.end());
                n_ctx_windows++; n_ctx_tok_total += (long long) cx.size();
            }
            slots[b].prompt.insert(slots[b].prompt.end(), prompt_init.begin(), prompt_init.end());
        };

        for (int b = 0; b < prologue_count && b < B_eff; ++b) {
            const int c = pick_chunk();
            if (c < 0) break;
            take_chunk(c);
            assign_slot(b, c);
        }

        auto recycle_slot = [&](int b) {
            const int c_done = slots[b].chunk_idx;
            if (c_done >= 0 && c_done < n_chunks) {
                chunk_temp[c_done] = slots[b].temp_lvl;
                all_chunk_tokens[c_done] = std::move(slots[b].tokens);
                {
                    std::lock_guard<std::mutex> lock(mu);
                    chunk_done[c_done] = true;
                }
                total_chunks_finished++;
                cv_enc.notify_all();

                if (params.progress_callback) {
                    const int progress_cur = (100 * total_chunks_finished) / n_chunks;
                    params.progress_callback(ctx, state, progress_cur, params.progress_callback_user_data);
                }
            }

            slots[b].chunk_idx = -1;
            slots[b].finished = true;

            if (next_chunk_to_assign < n_chunks) {
                const int c_new = pick_chunk();
                if (c_new >= 0) {
                    take_chunk(c_new);
                    assign_slot(b, c_new);
                }
            }
        };

        // [Wispher-Custom] строки шага (свой декодер: до 64, слот-на-строку; иначе строка b = слот b)
        const int R_MAX = std::max(B_eff, 64);
        std::vector<whisper_token> sampled_tokens(R_MAX);
        std::vector<whisper_token> sampled_tid(R_MAX);
        std::vector<whisper_token> row_tok(R_MAX);
        std::vector<int32_t> row_pos(R_MAX), row_cs(R_MAX), row_cid(R_MAX), row_ts(R_MAX);
        std::vector<uint8_t> row_fin(R_MAX);
        std::vector<int> slot_row(B_eff, -1), slot_take(B_eff, 0);
        std::vector<char> slot_stepped(B_eff, 0);
        // [Wispher-Custom] правила таймкодов whisper в выборке (WHISPER_TS_RULES=0 — прежний голый argmax)
        static const bool s_ts_rules = !(getenv("WHISPER_TS_RULES") && atoi(getenv("WHISPER_TS_RULES")) == 0);
        const int max_initial_tid = params.max_initial_ts > 0.0f
            ? (int) std::round(params.max_initial_ts / (float(WHISPER_CHUNK_SIZE) / ctx->model.hparams.n_audio_ctx)) : -1;
        const int blank_id = params.suppress_blank ? s.token_blank_id : -1;
        auto fast_sample = [&](int r) { return batched_fast_sample(s, r, row_ts[r], max_initial_tid); };

        auto from_gpu_sample = [&](int b) {
            whisper_token_data t = {};
            t.id    = sampled_tokens[b];
            t.tid   = sampled_tid[b];
            t.plog  = 0.0f;
            t.p     = 1.0f;
            t.pt    = 1.0f;
            t.ptsum = (t.id >= vocab.token_beg) ? 1.0f : 0.0f;
            return t;
        };

        // [Wispher-Custom] уплотнение слотов (свой декодер): живые слоты переносятся в начало (кэш self — D2D строк [0, pos)),
        // шаг идёт с B = живые, округлённые вверх до 8 — GEMM/внимание не считают мёртвые строки (WDEC_COMPACT=0 — выкл.)
        const int compact_cap = whisper_batched_slot_compact_cap(*ctx, *state);
        const bool compact_on = compact_cap >= B_eff && B_eff <= 64;
        // prefill подсказки несколькими строками — только свой декодер с GPU-выборкой (ggml-граф: строка = слот)
        const bool multirow = compact_on && can_fast_sample && ggml_backend_is_cuda(state->backends[0]) && getenv("WDEC_CHECK") == nullptr;
        int n_prefill_rows = 0;
        int n_moves = 0;

        int continuous_step = 0;
        int next_commit_c = 0;
        const int max_continuous_steps = n_chunks * ctx->model.hparams.n_text_ctx;   // запас: подсказка + окно + откаты

        const int64_t t_dec_start_us = ggml_time_us();

        while (total_chunks_finished < n_chunks && continuous_step < max_continuous_steps) {
            if (params.abort_callback && params.abort_callback(params.abort_callback_user_data)) {
                user_aborted.store(true);
                cv_enc.notify_all();
                break;
            }
            if (enc_failed.load()) {
                WHISPER_LOG_ERROR("%s: aborting decode because background encoder failed\n", __func__);
                break;
            }

            // Assign newly ready chunks to any finished/idle slots:
            if (next_chunk_to_assign < n_chunks) {
                for (int b = 0; b < B_eff; ++b) {
                    if (slots[b].finished && next_chunk_to_assign < n_chunks) {
                        const int c_new = pick_chunk();
                        if (c_new < 0) break;
                        take_chunk(c_new);
                        assign_slot(b, c_new);
                    }
                }
            }

            int B_run = B_eff;
            if (compact_on) {
                int n_act = 0;
                for (int b = 0; b < B_eff; ++b) n_act += !slots[b].finished;
                const int target = std::min(B_eff, std::max(8, (n_act + 7) & ~7));
                int lo = 0;
                for (int j = target; j < B_eff; ++j) {
                    if (slots[j].finished) continue;
                    while (!slots[lo].finished) ++lo;
                    whisper_batched_move_slot(*ctx, *state, j, lo, slots[j].pos);
                    slots[lo] = std::move(slots[j]);
                    slots[j].finished = true;
                    slots[j].chunk_idx = -1;
                    slots[j].tokens.clear();
                    ++n_moves;
                }
                B_run = target;
            }

            // [Wispher-Custom] строки шага. Слот в подсказке подаёт её токены (свой декодер — сразу несколько строк в свободные
            // места, K/V всех строк пишутся до внимания), слот в окне — последний выбранный токен; выборка — по строке слота.
            const int init_state = batched_ts_state({}, vocab, true);
            auto dec_state = [&](int b) {
                int st = batched_ts_state(slots[b].tokens, vocab, false);
                const int last_cs = (st & WGS_TS_HAS) ? 2 * ((st >> 8) & WGS_TS_IDX_MASK) : 0;
                if (eot_guard && last_cs < slots[b].win_cs - EOT_GUARD_CS) st |= WGS_TS_NOEOT;
                return st | (slots[b].temp_lvl << WGS_TS_TEMP_SHIFT);
            };
            auto put_row = [&](int r, int b, whisper_token t, int pos, int st) {
                row_tok[r] = t; row_pos[r] = pos; row_cs[r] = b; row_cid[r] = slots[b].pool_slot; row_fin[r] = 0; row_ts[r] = st;
            };
            auto put_idle = [&](int r) {
                row_tok[r] = vocab.token_eot; row_pos[r] = 0; row_cs[r] = 0; row_cid[r] = 0; row_fin[r] = 1; row_ts[r] = 0;
            };
            auto put_prompt_row = [&](int r, int b, int k) {   // k-й ещё не поданный токен подсказки слота b
                const int idx = slots[b].prompt_idx + k, plen = (int) slots[b].prompt.size();
                put_row(r, b, slots[b].prompt[idx], slots[b].pos + k, idx == plen - 1 ? init_state : 0);
                if (idx == plen - 1) slot_row[b] = r;
            };
            int active_count = 0, n_rows = 0;
            for (int b = 0; b < B_eff; ++b) {
                slot_row[b] = -1; slot_take[b] = 0; slot_stepped[b] = !slots[b].finished;
                active_count += !slots[b].finished;
            }
            if (multirow) {
                for (int b = 0; b < B_eff; ++b) {
                    if (slots[b].finished) continue;
                    const int r = n_rows++;
                    if (slots[b].in_prompt) { put_prompt_row(r, b, 0); slot_take[b] = 1; }
                    else { put_row(r, b, slots[b].last_token, slots[b].pos, dec_state(b)); slot_row[b] = r; }
                }
                for (int b = 0; b < B_eff && n_rows < 64; ++b) {   // свободные строки — под остаток подсказок
                    if (slots[b].finished || !slots[b].in_prompt) continue;
                    while (n_rows < 64 && slots[b].prompt_idx + slot_take[b] < (int) slots[b].prompt.size()) {
                        put_prompt_row(n_rows++, b, slot_take[b]++);
                        n_prefill_rows++;
                    }
                }
                B_run = std::min(64, std::max(8, (n_rows + 7) & ~7));
                for (int r = n_rows; r < B_run; ++r) put_idle(r);
            } else {
                for (int b = 0; b < B_run; ++b) {
                    if (slots[b].finished) { put_idle(b); continue; }
                    if (slots[b].in_prompt) { put_prompt_row(b, b, 0); slot_take[b] = 1; }
                    else { put_row(b, b, slots[b].last_token, slots[b].pos, dec_state(b)); slot_row[b] = b; }
                }
            }

            if (active_count == 0) {
                if (total_chunks_finished >= n_chunks) {
                    break;
                }
                // Wait for enc_worker to finish encoding the next chunk
                std::unique_lock<std::mutex> lock(mu);
                cv_dec.wait(lock, [&]() {
                    return enc_failed.load() || user_aborted.load() || (next_chunk_to_assign < n_chunks && chunk_encoded[next_chunk_to_assign]);
                });
                continue;
            }

            // Tail Cutoff for the very final batch (disabled by default to guarantee ZERO early dropouts)
            const bool s_tail_cutoff = whisper_env().tail_cutoff;
            if (s_tail_cutoff && next_chunk_to_assign >= n_chunks) {
                const int remaining_chunks = n_chunks - total_chunks_finished;
                if (remaining_chunks <= std::max(1, (int)(n_chunks * 0.05f))) {
                    bool all_late = true;
                    for (int b = 0; b < B_eff; ++b) {
                        if (!slots[b].finished && slots[b].pos < 85) {
                            all_late = false;
                            break;
                        }
                    }
                    if (all_late) {
                        fprintf(stderr, "[CONTINUOUS TAIL CUTOFF] terminated %d late slots at step %d (%d/%d chunks finished)\n",
                            remaining_chunks, continuous_step, total_chunks_finished, n_chunks);
                        for (int b = 0; b < B_eff; ++b) {
                            if (!slots[b].finished) {
                                recycle_slot(b);
                            }
                        }
                        break;
                    }
                }
            }

            if (continuous_step % 50 == 0) {
                fprintf(stderr, "[CONTINUOUS] step %4d: active %d/%d, finished %d/%d chunks (next %d)\n",
                    continuous_step, active_count, B_eff, total_chunks_finished, n_chunks, next_chunk_to_assign);
            }

            whisper_token * opt_sampled = (can_fast_sample && ggml_backend_is_cuda(state->backends[0])) ? sampled_tokens.data() : nullptr;
            whisper_token * opt_sampled_tid = (can_fast_sample && ggml_backend_is_cuda(state->backends[0])) ? sampled_tid.data() : nullptr;

            if (!whisper_decode_internal_batched(*ctx, *state, row_tok.data(), B_run, 0, params.n_threads,
                    params.abort_callback, params.abort_callback_user_data,
                    opt_sampled, opt_sampled_tid,
                    row_fin.data(), row_pos.data(), row_cid.data(),
                    s_ts_rules ? row_ts.data() : nullptr, max_initial_tid, blank_id, multirow ? row_cs.data() : nullptr)) {
                WHISPER_LOG_ERROR("%s: failed to decode continuous step %d\n", __func__, continuous_step);
                break;
            }

            auto sample_row = [&](int r) {
                if (opt_sampled) return from_gpu_sample(r);
                if (can_fast_sample) return fast_sample(r);
                whisper_process_logits(*ctx, *state, state->decoders[r], params, 0.0f);
                return whisper_sample_token(*ctx, state->decoders[r], true);
            };
            for (int b = 0; b < B_eff; ++b) {
                if (!slot_stepped[b] || slots[b].finished) continue;

                if (slots[b].in_prompt) {
                    slots[b].prompt_idx += slot_take[b];
                    slots[b].pos += slot_take[b];
                    if (slots[b].prompt_idx >= (int) slots[b].prompt.size()) {
                        const whisper_token_data tok_data = sample_row(slot_row[b]);
                        slots[b].tokens.push_back(tok_data);
                        slots[b].last_token = tok_data.id;
                        slots[b].in_prompt = false;

                        if (tok_data.id == vocab.token_eot) {
                            recycle_slot(b);
                        }
                    }
                } else {
                    const whisper_token_data tok_data = sample_row(slot_row[b]);

                    slots[b].tokens.push_back(tok_data);
                    slots[b].last_token = tok_data.id;
                    slots[b].pos++;

                    bool chunk_done_flag = false;
                    if (tok_data.id == vocab.token_eot || slots[b].pos >= (int) slots[b].prompt.size() + max_tokens) {
                        chunk_done_flag = true;
                    }

                    if (chunk_done_flag) {
                        if (tok_data.id == vocab.token_eot) n_end_eot++; else n_end_max++;
                    }
                    if (!chunk_done_flag) {
                        // [Wispher-Custom] петля (в т.ч. фраза через таймкоды под запретом раннего EOT): повторы отрезаются,
                        // окно завершается — раньше обрыв оставлял в тексте все req повторов. Пока уровень температуры не
                        // исчерпан, вместо обрыва — откат к позиции обрезки и досчёт остатка окна с температурой +0.2
                        // (как fallback whisper, но только хвост окна: кэш self строк [0, pos) уже верен, лишних шагов мало)
                        const int cut = batched_tail_loop_cut(slots[b].tokens, vocab, whisper_env().loop_l1);
                        if (cut >= 0) {
                            n_loop_cut_tok += (int) slots[b].tokens.size() - cut;
                            slots[b].tokens.resize(cut);
                            if (slots[b].temp_lvl < s_loop_temp_max) {
                                slots[b].temp_lvl++;
                                slots[b].last_token = slots[b].tokens.back().id;   // ещё не подан в декодер
                                slots[b].pos = (int) slots[b].prompt.size() + cut - 1;
                                n_loop_retry++;
                            } else {
                                chunk_done_flag = true;
                                n_end_loop++;
                            }
                        }
                    }

                    if (chunk_done_flag) {
                        // [Wispher-Custom] недосчитанный хвост окна: последний таймкод раньше конца аудио окна > 2 с
                        const int win_cs = slots[b].win_cs;
                        int last_cs = 0;
                        for (int i = (int) slots[b].tokens.size() - 1; i >= 0; --i) {
                            if (slots[b].tokens[i].id > vocab.token_beg) { last_cs = 2 * (slots[b].tokens[i].id - vocab.token_beg); break; }
                        }
                        if (win_cs - last_cs > 200) { n_short++; lost_cs += win_cs - last_cs; }
                        recycle_slot(b);
                    }
                }
            }

            state->n_sample += active_count;
            continuous_step++;

            // [Wispher-Custom] Потоковый вывод готовых чанков в строгом хронологическом порядке (когда нет VAD-сортировки)
            if (!vad_sort_enabled) {
                while (next_commit_c < n_chunks && chunk_done[next_commit_c]) {
                    extract_segments_for_chunk(next_commit_c, all_chunk_tokens[next_commit_c]);
                    ++next_commit_c;
                }
            }
        }

        if (enc_worker.joinable()) {
            enc_worker.join();
        }
        fprintf(stderr, "[Wispher-Custom] завершение окон: EOT %d, лимит %d токенов %d, зацикливание %d (отрезано токенов %d, откатов с температурой %d); "
                        "окон с недосчитанным хвостом > 2 с: %d (%.0f с аудио)\n",
                n_end_eot, max_tokens, n_end_max, n_end_loop, n_loop_cut_tok, n_loop_retry, n_short, lost_cs * 0.01);

        // [Wispher-Custom] раньше при исчерпании max_continuous_steps чанки терялись молча
        if (total_chunks_finished < n_chunks && !user_aborted.load() && !enc_failed.load()) {
            WHISPER_LOG_ERROR("%s: pipeline stopped early: %d/%d chunks finished after %d steps (limit %d), remaining chunks lost\n",
                __func__, total_chunks_finished, n_chunks, continuous_step, max_continuous_steps);
        }

        const int64_t t_dec_end_us = ggml_time_us();
        fprintf(stderr, "[Wispher-Custom] контекст прошлого окна: окон %d, токенов %lld (в среднем %.0f), строк prefill %d\n",
                n_ctx_windows, n_ctx_tok_total, n_ctx_windows ? (double) n_ctx_tok_total / n_ctx_windows : 0.0, n_prefill_rows);
        fprintf(stderr, "[STREAMING PIPELINE] Finished %d chunks in %d steps, decode wall time: %.3f s, переносов слотов %d\n",
            total_chunks_finished, continuous_step, (t_dec_end_us - t_dec_start_us) * 1e-6, n_moves);

        // Collect any tokens from remaining slots:
        for (int b = 0; b < B_eff; ++b) {
            const int c = slots[b].chunk_idx;
            if (c >= 0 && c < n_chunks && all_chunk_tokens[c].empty()) {
                all_chunk_tokens[c] = std::move(slots[b].tokens);
            }
        }

        // Extract segments in exact global chunk order:
        for (int c = next_commit_c; c < n_chunks; ++c) {
            extract_segments_for_chunk(c, all_chunk_tokens[c]);
        }

        return true;
}
