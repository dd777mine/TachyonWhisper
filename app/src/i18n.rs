// [TachyonWhisper] языки интерфейса (ru, en, uk) и тексты сообщений.
// Новый язык = новый элемент в `Lang::ALL` и третий/четвёртый вариант в каждой строке `t()`.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lang {
    Ru = 0,
    En = 1,
    Uk = 2,
}

impl Lang {
    pub const ALL: [Lang; 3] = [Lang::Ru, Lang::En, Lang::Uk];

    pub fn code(self) -> &'static str {
        match self {
            Lang::Ru => "ru",
            Lang::En => "en",
            Lang::Uk => "uk",
        }
    }

    pub fn native_name(self) -> &'static str {
        match self {
            Lang::Ru => "Русский",
            Lang::En => "English",
            Lang::Uk => "Українська",
        }
    }

    pub fn from_code(code: &str) -> Option<Lang> {
        let c = code.trim().to_lowercase();
        Lang::ALL
            .into_iter()
            .find(|l| c == l.code() || c.starts_with(&format!("{}-", l.code())) || c.starts_with(&format!("{}_", l.code())))
    }

    /// Язык системы: на Windows — через WinAPI, иначе — переменные окружения.
    pub fn detect() -> Lang {
        system_locale().and_then(|l| Lang::from_code(&l)).unwrap_or(Lang::En)
    }
}

#[cfg(windows)]
fn system_locale() -> Option<String> {
    extern "system" {
        fn GetUserDefaultLocaleName(name: *mut u16, len: i32) -> i32;
    }
    let mut buf = [0u16; 85];
    // SAFETY: буфер на 85 символов — максимум для имени локали по документации WinAPI
    let n = unsafe { GetUserDefaultLocaleName(buf.as_mut_ptr(), buf.len() as i32) };
    (n > 1).then(|| String::from_utf16_lossy(&buf[..(n - 1) as usize]))
}

#[cfg(not(windows))]
fn system_locale() -> Option<String> {
    ["LC_ALL", "LC_MESSAGES", "LANG"]
        .iter()
        .find_map(|k| std::env::var(k).ok())
        .filter(|v| !v.is_empty())
}

/// Ключи текстов окна и консоли.
#[derive(Clone, Copy)]
pub enum K {
    DropTitle,
    DropHint,
    SpeechLang,
    Auto,
    StageAudio,
    StageLoad,
    StageEncode,
    StageDecode,
    Stop,
    Copy,
    Copied,
    SaveAs,
    ShowInFolder,
    AnotherFile,
    Format,
    AutoSave,
    SavedNextTo,
    Saved,
    DoneIn,
    Failed,
    PickOther,
    NeedSetup,
    NoGpu,
    Unverified,
    PickDialog,
    SaveDialog,
    ModeTuring,
    ModeRtx,
    ModeCpu,
    ModeVega,
    FmtTxt,
    FmtTimed,
    FmtSrt,
    FmtVtt,
    FmtJson,
    GpuLoad,
    GpuMemory,
}

pub fn t(l: Lang, k: K) -> &'static str {
    let s: [&str; 3] = match k {
        K::DropTitle => [
            "Перетащите аудио или видео сюда",
            "Drop audio or video here",
            "Перетягніть аудіо або відео сюди",
        ],
        K::DropHint => [
            "или нажмите, чтобы выбрать файл",
            "or click to choose a file",
            "або натисніть, щоб вибрати файл",
        ],
        K::SpeechLang => ["Язык речи", "Speech language", "Мова мовлення"],
        K::Auto => ["авто", "auto", "авто"],
        K::StageAudio => ["Подготовка звука", "Preparing audio", "Підготовка звуку"],
        K::StageLoad => ["Загрузка модели", "Loading model", "Завантаження моделі"],
        K::StageEncode => ["Кодирование", "Encoding", "Кодування"],
        K::StageDecode => ["Расшифровка", "Transcribing", "Розшифрування"],
        K::Stop => ["Остановить", "Stop", "Зупинити"],
        K::Copy => ["Копировать текст", "Copy text", "Копіювати текст"],
        K::Copied => ["Скопировано", "Copied", "Скопійовано"],
        K::SaveAs => ["Сохранить как…", "Save as…", "Зберегти як…"],
        K::ShowInFolder => ["Показать в папке", "Show in folder", "Показати в теці"],
        K::AnotherFile => ["Ещё файл", "Another file", "Ще файл"],
        K::Format => ["Формат", "Format", "Формат"],
        K::AutoSave => [
            "Сохранять .txt и .srt рядом с файлом",
            "Save .txt and .srt next to the file",
            "Зберігати .txt і .srt поруч із файлом",
        ],
        K::SavedNextTo => ["Сохранено рядом с файлом", "Saved next to the file", "Збережено поруч із файлом"],
        K::Saved => ["Сохранено", "Saved", "Збережено"],
        K::DoneIn => ["готово за", "done in", "готово за"],
        K::Failed => ["Не получилось", "Something went wrong", "Не вийшло"],
        K::PickOther => ["Выбрать другой файл", "Choose another file", "Вибрати інший файл"],
        K::NeedSetup => ["Не хватает файлов", "Missing files", "Бракує файлів"],
        K::NoGpu => [
            "видеокарта не найдена, расшифровка на процессоре",
            "no graphics card found, transcribing on the CPU",
            "відеокарту не знайдено, розшифрування на процесорі",
        ],
        K::Unverified => ["не проверено", "untested", "не перевірено"],
        K::PickDialog => ["Выберите аудио или видео", "Choose audio or video", "Виберіть аудіо або відео"],
        K::SaveDialog => ["Сохранить расшифровку", "Save transcript", "Зберегти розшифровку"],
        K::ModeTuring => [
            "NVIDIA Turing, быстрый режим",
            "NVIDIA Turing, fast mode",
            "NVIDIA Turing, швидкий режим",
        ],
        K::ModeRtx => [
            "NVIDIA RTX 30xx/40xx, быстрый режим",
            "NVIDIA RTX 30xx/40xx, fast mode",
            "NVIDIA RTX 30xx/40xx, швидкий режим",
        ],
        K::ModeVega => [
            "AMD Vega, ускоренный движок",
            "AMD Vega, accelerated engine",
            "AMD Vega, прискорений рушій",
        ],
        K::ModeCpu => ["Процессор, обычная модель", "CPU, standard model", "Процесор, звичайна модель"],
        K::FmtTxt => ["Текст (.txt)", "Plain text (.txt)", "Текст (.txt)"],
        K::FmtTimed => [
            "Текст с таймкодами (.txt)",
            "Text with timestamps (.txt)",
            "Текст із таймкодами (.txt)",
        ],
        K::FmtSrt => ["Субтитры SRT (.srt)", "SRT subtitles (.srt)", "Субтитри SRT (.srt)"],
        K::FmtVtt => ["Субтитры WebVTT (.vtt)", "WebVTT subtitles (.vtt)", "Субтитри WebVTT (.vtt)"],
        K::FmtJson => [
            "JSON с сегментами (.json)",
            "JSON with segments (.json)",
            "JSON із сегментами (.json)",
        ],
        K::GpuLoad => ["загрузка", "load", "завантаження"],
        K::GpuMemory => ["память", "memory", "пам'ять"],
    };
    s[l as usize]
}

/// Ошибки с параметрами; текст выбирается по языку интерфейса.
#[derive(Clone, Debug, PartialEq)]
pub enum Msg {
    NoEngine,
    NoModel { files: String, mode: &'static str },
    NoBlobs,
    NoVegaFiles,
    NeedFfmpeg,
    FfmpegFailed(String),
    SpawnFailed(String),
    EngineFailed(String),
    NoSpeech,
    SaveFailed(String),
}

impl Msg {
    pub fn text(&self, l: Lang) -> String {
        match (self, l) {
            (Msg::NoEngine, Lang::Ru) => "Не найден движок whisper-cli. Соберите проект или положите его рядом с программой.".into(),
            (Msg::NoEngine, Lang::En) => "The whisper-cli engine was not found. Build the project or put it next to the program.".into(),
            (Msg::NoEngine, Lang::Uk) => "Рушій whisper-cli не знайдено. Зберіть проєкт або покладіть його поруч із програмою.".into(),

            (Msg::NoModel { files, mode }, Lang::Ru) => format!("Нет файла модели {files} (режим «{mode}»). Положите его в папку models."),
            (Msg::NoModel { files, mode }, Lang::En) => {
                format!("Model file {files} is missing (mode “{mode}”). Put it into the models folder.")
            }
            (Msg::NoModel { files, mode }, Lang::Uk) => {
                format!("Немає файлу моделі {files} (режим «{mode}»). Покладіть його в теку models.")
            }

            (Msg::NoBlobs, Lang::Ru) => "Нет файлов весов Whisper-Turbo-W4A4-QAT.bin и Whisper-Turbo-WDEC.wd4 в папке models.".into(),
            (Msg::NoBlobs, Lang::En) => {
                "The weight files Whisper-Turbo-W4A4-QAT.bin and Whisper-Turbo-WDEC.wd4 are missing from the models folder.".into()
            }
            (Msg::NoBlobs, Lang::Uk) => "Немає файлів ваг Whisper-Turbo-W4A4-QAT.bin і Whisper-Turbo-WDEC.wd4 у теці models.".into(),

            (Msg::NoVegaFiles, Lang::Ru) => {
                "Для AMD Vega нужны whisper-server-vega и файлы vega_enc_v2.bin, vega_dec.bin (папка models или ~/vega-lab).".into()
            }
            (Msg::NoVegaFiles, Lang::En) => {
                "AMD Vega needs whisper-server-vega and the files vega_enc_v2.bin, vega_dec.bin (models folder or ~/vega-lab).".into()
            }
            (Msg::NoVegaFiles, Lang::Uk) => {
                "Для AMD Vega потрібні whisper-server-vega і файли vega_enc_v2.bin, vega_dec.bin (тека models або ~/vega-lab).".into()
            }

            (Msg::NeedFfmpeg, Lang::Ru) => {
                "Для этого формата нужен ffmpeg: установите его и добавьте в PATH. WAV 16 кГц моно открывается без него.".into()
            }
            (Msg::NeedFfmpeg, Lang::En) => {
                "This format needs ffmpeg: install it and add it to PATH. 16 kHz mono WAV works without it.".into()
            }
            (Msg::NeedFfmpeg, Lang::Uk) => {
                "Для цього формату потрібен ffmpeg: встановіть його та додайте в PATH. WAV 16 кГц моно відкривається без нього.".into()
            }

            (Msg::FfmpegFailed(d), Lang::Ru) => format!("ffmpeg не смог прочитать файл: {d}"),
            (Msg::FfmpegFailed(d), Lang::En) => format!("ffmpeg could not read the file: {d}"),
            (Msg::FfmpegFailed(d), Lang::Uk) => format!("ffmpeg не зміг прочитати файл: {d}"),

            (Msg::SpawnFailed(d), Lang::Ru) => format!("Не удалось запустить движок: {d}"),
            (Msg::SpawnFailed(d), Lang::En) => format!("Could not start the engine: {d}"),
            (Msg::SpawnFailed(d), Lang::Uk) => format!("Не вдалося запустити рушій: {d}"),

            (Msg::EngineFailed(d), Lang::Ru) if d.is_empty() => "Движок завершился с ошибкой.".into(),
            (Msg::EngineFailed(d), Lang::En) if d.is_empty() => "The engine exited with an error.".into(),
            (Msg::EngineFailed(d), Lang::Uk) if d.is_empty() => "Рушій завершився з помилкою.".into(),
            (Msg::EngineFailed(d), _) => d.clone(),

            (Msg::NoSpeech, Lang::Ru) => "В записи не найдено речи.".into(),
            (Msg::NoSpeech, Lang::En) => "No speech was found in the recording.".into(),
            (Msg::NoSpeech, Lang::Uk) => "У записі не знайдено мовлення.".into(),

            (Msg::SaveFailed(d), Lang::Ru) => format!("Не удалось сохранить: {d}"),
            (Msg::SaveFailed(d), Lang::En) => format!("Could not save: {d}"),
            (Msg::SaveFailed(d), Lang::Uk) => format!("Не вдалося зберегти: {d}"),
        }
    }
}

/// Языки речи: название на самом языке (одинаково во всех интерфейсах); код — для whisper.
/// Языки с нелатинской и некириллической письменностью подписаны по-английски: встроенный шрифт окна их не рисует.
pub const SPEECH: &[(&str, &str)] = &[
    ("auto", ""),
    ("ru", "Русский"),
    ("en", "English"),
    ("uk", "Українська"),
    ("de", "Deutsch"),
    ("fr", "Français"),
    ("es", "Español"),
    ("it", "Italiano"),
    ("pt", "Português"),
    ("pl", "Polski"),
    ("cs", "Čeština"),
    ("sk", "Slovenčina"),
    ("tr", "Türkçe"),
    ("nl", "Nederlands"),
    ("sv", "Svenska"),
    ("ro", "Română"),
    ("hu", "Magyar"),
    ("bg", "Български"),
    ("be", "Беларуская"),
    ("ka", "Georgian"),
    ("ar", "Arabic"),
    ("he", "Hebrew"),
    ("hi", "Hindi"),
    ("zh", "Chinese"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locale_codes() {
        assert_eq!(Lang::from_code("ru-RU"), Some(Lang::Ru));
        assert_eq!(Lang::from_code("uk_UA.UTF-8"), Some(Lang::Uk));
        assert_eq!(Lang::from_code("EN"), Some(Lang::En));
        assert_eq!(Lang::from_code("fr-FR"), None);
    }

    #[test]
    fn every_message_has_every_language() {
        for l in Lang::ALL {
            for m in [
                Msg::NoEngine,
                Msg::NoBlobs,
                Msg::NeedFfmpeg,
                Msg::NoSpeech,
                Msg::EngineFailed(String::new()),
            ] {
                assert!(!m.text(l).is_empty());
            }
        }
    }
}
