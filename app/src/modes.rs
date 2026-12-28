// [TachyonWhisper] таблица режимов: какому железу какая модель и какие флаги.
// Новая архитектура = новая строка. `verified` — проверено ли на настоящем железе (показывается в окне).
use crate::hw::Gpu;
use crate::i18n::K;

pub struct Mode {
    pub title: K,
    pub verified: bool,
    pub matches: fn(Option<&Gpu>) -> bool,
    /// первый найденный файл из списка
    pub model_files: &'static [&'static str],
    /// нужны ли рядом файлы весов энкодера и декодера
    pub blobs: bool,
    pub extra: &'static [&'static str],
    /// движок работает как whisper-server (так устроен ускоренный путь AMD Vega), а не как whisper-cli
    pub server: bool,
}

pub static MODES: &[Mode] = &[
    Mode {
        title: K::ModeTuring,
        verified: true,
        matches: |g| g.is_some_and(|g| g.cc == "7.5"),
        model_files: &["Whisper-Turbo-W4P.bin"],
        blobs: true,
        extra: &[],
        server: false,
    },
    // Ampere и Ada: те же ядра и файлы, на настоящем железе не проверены.
    Mode {
        title: K::ModeRtx,
        verified: false,
        matches: |g| g.is_some_and(|g| g.cc.starts_with("8.")),
        model_files: &["Whisper-Turbo-W4P.bin"],
        blobs: true,
        extra: &[],
        server: false,
    },
    // AMD Vega 8 (Linux, ROCm): через whisper-server-vega; `tachyon info/run` проверены на железе (2026-12-11), окно — нет.
    Mode {
        title: K::ModeVega,
        verified: true,
        matches: |g| g.is_some_and(|g| g.cc == "amd"),
        // Из файла модели движок Vega берёт только словарь и фильтры, поэтому годится W4P из релиза.
        model_files: &["Whisper-Turbo-W4P.bin", "ggml-large-v3-turbo.bin"],
        blobs: false,
        extra: &[],
        server: true,
    },
    Mode {
        title: K::ModeCpu,
        verified: true,
        matches: |_| true,
        model_files: &[
            "ggml-large-v3-turbo-q5_0.bin",
            "ggml-large-v3-turbo-q8_0.bin",
            "ggml-large-v3-turbo.bin",
        ],
        blobs: false,
        extra: &["-ng"],
        server: false,
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    fn gpu(cc: &str) -> Gpu {
        Gpu {
            cc: cc.into(),
            ..Default::default()
        }
    }
    #[test]
    fn turing_is_first() {
        let t = gpu("7.5");
        assert!(MODES.iter().find(|m| (m.matches)(Some(&t))).unwrap().blobs);
    }
    #[test]
    fn amd_uses_the_server_engine() {
        let a = gpu("amd");
        assert!(MODES.iter().find(|m| (m.matches)(Some(&a))).unwrap().server);
    }
    #[test]
    fn ampere_and_ada_use_fast_mode_unverified() {
        for cc in ["8.0", "8.6", "8.9"] {
            let m = MODES.iter().find(|m| (m.matches)(Some(&gpu(cc)))).unwrap();
            assert!(m.blobs && !m.verified);
        }
    }
    #[test]
    fn others_use_cpu() {
        for g in [Some(gpu("9.0")), Some(gpu("6.1")), None] {
            assert_eq!(MODES.iter().find(|m| (m.matches)(g.as_ref())).unwrap().extra, &["-ng"]);
        }
    }
}
