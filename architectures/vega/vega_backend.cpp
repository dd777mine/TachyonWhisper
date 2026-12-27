// [Wispher-Custom] Библиотека libwhisper_vega: одноразовый init, динамический GPU-пул и сброс при простое.
#include "vega_engine.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>

namespace {

std::mutex              g_vega_mtx;
std::condition_variable g_vega_cv;
std::thread             g_idle_thread;
bool                    g_idle_stop = false;
bool                    g_in_flight = false;
int                     g_idle_free_sec = 60;
bool                    g_idle_cfg_set = false;
std::chrono::steady_clock::time_point g_last_activity;

VegaEngine g_vega;
int        g_vega_refs = 0;

std::string g_cfg_enc;
std::string g_cfg_dec;
std::string g_cfg_vad;
std::string g_cfg_model;

bool file_exists(const std::string& p) {
    if (p.empty()) return false;
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string dir_of(const char* path) {
    if (!path) return ".";
    std::string s(path);
    size_t pos = s.find_last_of("/\\");
    return (pos == std::string::npos) ? "." : s.substr(0, pos);
}

std::string resolve_blob(const std::string& explicit_cfg, const char* desc_p, const char* env_name,
                         const char* model_path, const char* filename) {
    if (!explicit_cfg.empty() && file_exists(explicit_cfg)) return explicit_cfg;
    if (const char* ev = std::getenv(env_name)) {
        if (ev[0] && file_exists(ev)) return ev;
    }
    if (desc_p && desc_p[0] && file_exists(desc_p)) return desc_p;
    std::string mdir = dir_of(model_path);
    for (const std::string& cand : {
             mdir + "/" + filename,
             std::string("./") + filename,
             std::string("/root/vega-lab/") + filename,
             std::string("/root/whisper-models/") + filename
         }) {
        if (file_exists(cand)) return cand;
    }
    return "";
}

void idle_watchdog_loop() {
    std::unique_lock<std::mutex> lk(g_vega_mtx);
    while (!g_idle_stop) {
        if (g_idle_free_sec > 0 && g_vega.initialized && !g_in_flight && g_vega.has_workspace()) {
            auto deadline = g_last_activity + std::chrono::seconds(g_idle_free_sec);
            if (std::chrono::steady_clock::now() >= deadline) {
                g_vega.free_workspace();
                std::fprintf(stderr, "[Wispher-Custom] Vega idle %d с: динамический GPU-пул освобождён (веса сохранены)\n",
                             g_idle_free_sec);
                g_vega_cv.wait(lk, [] { return g_idle_stop || g_vega.has_workspace(); });
            } else {
                g_vega_cv.wait_until(lk, deadline);
            }
        } else {
            g_vega_cv.wait(lk);
        }
    }
}

} // namespace

void whisper_vega_backend_set_paths(const char * enc_path, const char * dec_path, const char * vad_path) {
    std::lock_guard<std::mutex> lk(g_vega_mtx);
    if (enc_path && enc_path[0]) g_cfg_enc = enc_path;
    if (dec_path && dec_path[0]) g_cfg_dec = dec_path;
    if (vad_path && vad_path[0]) g_cfg_vad = vad_path;
}

void whisper_vega_backend_set_model_path(const char * model_path) {
    std::lock_guard<std::mutex> lk(g_vega_mtx);
    if (model_path && model_path[0]) g_cfg_model = model_path;
}

void whisper_vega_backend_set_idle_free(int seconds) {
    std::lock_guard<std::mutex> lk(g_vega_mtx);
    g_idle_free_sec = seconds < 0 ? 0 : seconds;
    g_idle_cfg_set = true;
    g_vega_cv.notify_all();
}

bool whisper_vega_backend_init(const VegaInitDesc & desc) {
    std::lock_guard<std::mutex> lk(g_vega_mtx);
    if (!g_idle_cfg_set) {
        if (const char* ev = std::getenv("VEGA_IDLE_FREE_SEC")) {
            g_idle_free_sec = std::max(0, std::atoi(ev));
        }
    }
    if (g_vega.initialized) {
        g_vega_refs++;
        if (desc.vad_path && desc.vad_path[0]) g_vega.ensure_vad(desc.vad_path);
        return true;
    }

    const char* eff_model = (desc.model_path && desc.model_path[0]) ? desc.model_path
                            : (g_cfg_model.empty() ? nullptr : g_cfg_model.c_str());

    std::string enc = resolve_blob(g_cfg_enc, desc.enc_path, "VEGA_ENC_FILE", eff_model, "vega_enc_v2.bin");
    std::string dec = resolve_blob(g_cfg_dec, desc.dec_path, "VEGA_DEC_FILE", eff_model, "vega_dec.bin");
    std::string vad = resolve_blob(g_cfg_vad, desc.vad_path, "VEGA_VAD_FILE", eff_model, "ggml-silero-v5.1.2.bin");

    if (enc.empty() || dec.empty()) {
        std::fprintf(stderr, "[Wispher-Custom] Vega backend не активирован: не найдены VEG2/VGD1 (enc='%s', dec='%s')\n",
                     enc.c_str(), dec.c_str());
        return false;
    }

    VegaInitDesc resolved = desc;
    resolved.enc_path = enc.c_str();
    resolved.dec_path = dec.c_str();
    resolved.vad_path = vad.empty() ? nullptr : vad.c_str();

    double init_ms = 0.0;
    if (!g_vega.init(resolved, &init_ms)) {
        std::fprintf(stderr, "[Wispher-Custom] Ошибка инициализации Vega backend\n");
        return false;
    }
    g_vega_refs = 1;
    g_last_activity = std::chrono::steady_clock::now();
    if (!g_idle_thread.joinable()) {
        g_idle_stop = false;
        g_idle_thread = std::thread(idle_watchdog_loop);
    }
    std::fprintf(stderr, "[Wispher-Custom] Vega backend готов (одноразовый init %.1f мс | enc=%s | dec=%s | vad=%s | idle_free=%dс | SCLK=%s)\n",
                 init_ms, enc.c_str(), dec.c_str(), vad.empty() ? "none" : vad.c_str(), g_idle_free_sec, vega_read_sclk_mhz().c_str());
    return true;
}

bool whisper_vega_backend_enabled() {
    std::lock_guard<std::mutex> lk(g_vega_mtx);
    return g_vega.initialized;
}

void whisper_vega_backend_free() {
    std::thread to_join;
    {
        std::lock_guard<std::mutex> lk(g_vega_mtx);
        if (g_vega_refs > 0) g_vega_refs--;
        if (g_vega_refs == 0) {
            g_idle_stop = true;
            g_vega_cv.notify_all();
            if (g_idle_thread.joinable()) to_join = std::move(g_idle_thread);
        }
    }
    if (to_join.joinable()) to_join.join();
    {
        std::lock_guard<std::mutex> lk(g_vega_mtx);
        if (g_vega_refs == 0 && g_vega.initialized) {
            g_vega.free();
        }
    }
}

bool whisper_vega_backend_transcribe(const float * samples, int n_samples, const VegaRunParams & params, VegaRunResult & out) {
    bool ok = false;
    {
        std::lock_guard<std::mutex> lk(g_vega_mtx);
        if (!g_vega.initialized) return false;
        g_in_flight = true;
        VegaEngine::RunStats st;
        ok = g_vega.run_internal(samples, nullptr, n_samples, params, out, st,
                                 0.0f, false, 0, 0, false, true);
        g_in_flight = false;
        g_last_activity = std::chrono::steady_clock::now();
    }
    g_vega_cv.notify_all();
    return ok;
}
