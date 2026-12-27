// [TachyonWhisper] настройки окна: язык интерфейса, язык речи, формат, автосохранение. Файл key=value.
use crate::export::Format;
use crate::i18n::Lang;
use std::path::PathBuf;

#[derive(Clone, PartialEq, Debug)]
pub struct Settings {
    pub ui_lang: Lang,
    /// код языка речи для whisper («auto» — определить самому)
    pub speech: String,
    pub auto_save: bool,
    pub format: Format,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            ui_lang: Lang::detect(),
            speech: "auto".into(),
            auto_save: true,
            format: Format::Txt,
        }
    }
}

fn path() -> Option<PathBuf> {
    #[cfg(windows)]
    let base = std::env::var_os("APPDATA").map(|p| PathBuf::from(p).join("TachyonWhisper"));
    #[cfg(not(windows))]
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(|p| PathBuf::from(p).join("tachyonwhisper"))
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config/tachyonwhisper")));
    base.map(|b| b.join("settings.txt"))
}

impl Settings {
    pub fn parse(text: &str) -> Settings {
        let mut s = Settings::default();
        for line in text.lines() {
            let Some((k, v)) = line.split_once('=') else { continue };
            match k.trim() {
                "ui_lang" => s.ui_lang = Lang::from_code(v).unwrap_or(s.ui_lang),
                "speech" => s.speech = v.trim().to_string(),
                "auto_save" => s.auto_save = v.trim() != "0",
                "format" => s.format = Format::from_key(v).unwrap_or(s.format),
                _ => {}
            }
        }
        s
    }

    pub fn render(&self) -> String {
        format!(
            "ui_lang={}\nspeech={}\nauto_save={}\nformat={}\n",
            self.ui_lang.code(),
            self.speech,
            u8::from(self.auto_save),
            self.format.key()
        )
    }

    pub fn load() -> Settings {
        path()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .map(|t| Settings::parse(&t))
            .unwrap_or_default()
    }

    pub fn save(&self) {
        if let Some(p) = path() {
            if let Some(dir) = p.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let _ = std::fs::write(p, self.render());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let s = Settings {
            ui_lang: Lang::Uk,
            speech: "de".into(),
            auto_save: false,
            format: Format::Srt,
        };
        assert_eq!(Settings::parse(&s.render()), s);
    }

    #[test]
    fn garbage_keeps_defaults() {
        let d = Settings::default();
        assert_eq!(Settings::parse("мусор\nformat=nope\n"), d);
    }
}
