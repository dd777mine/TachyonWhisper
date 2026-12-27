// [TachyonWhisper] форматы результата и сохранение: txt, txt с таймкодами, srt, vtt, json.
use crate::engine::Seg;
use crate::i18n::K;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    Txt,
    Timed,
    Srt,
    Vtt,
    Json,
}

impl Format {
    pub const ALL: [Format; 5] = [Format::Txt, Format::Timed, Format::Srt, Format::Vtt, Format::Json];

    pub fn ext(self) -> &'static str {
        match self {
            Format::Txt => "txt",
            Format::Timed => "timed.txt",
            Format::Srt => "srt",
            Format::Vtt => "vtt",
            Format::Json => "json",
        }
    }

    /// Имя формата в командной строке и в HTTP API.
    pub fn key(self) -> &'static str {
        match self {
            Format::Txt => "txt",
            Format::Timed => "timed",
            Format::Srt => "srt",
            Format::Vtt => "vtt",
            Format::Json => "json",
        }
    }

    pub fn from_key(s: &str) -> Option<Format> {
        Format::ALL.into_iter().find(|f| f.key() == s.trim().to_lowercase())
    }

    pub fn mime(self) -> &'static str {
        match self {
            Format::Json => "application/json; charset=utf-8",
            Format::Vtt => "text/vtt; charset=utf-8",
            _ => "text/plain; charset=utf-8",
        }
    }

    pub fn label(self) -> K {
        match self {
            Format::Txt => K::FmtTxt,
            Format::Timed => K::FmtTimed,
            Format::Srt => K::FmtSrt,
            Format::Vtt => K::FmtVtt,
            Format::Json => K::FmtJson,
        }
    }
}

/// Сведения о записи для формата JSON.
pub struct Meta<'a> {
    pub language: &'a str,
    pub duration: f64,
}

fn visible(segs: &[Seg]) -> impl Iterator<Item = &Seg> {
    segs.iter().filter(|s| !s.text.trim().is_empty())
}

/// `00:01:02,030` (SRT) или `00:01:02.030` (VTT)
fn stamp(t: f64, sep: char) -> String {
    let ms = (t.max(0.0) * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02}{}{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        sep,
        ms % 1000
    )
}

/// `1:02` или `1:02:03`
pub fn clock(secs: f64) -> String {
    let s = secs.max(0.0) as u64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
    } else {
        format!("{}:{:02}", s / 60, s % 60)
    }
}

pub fn json_string(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

pub fn render(segs: &[Seg], meta: &Meta, fmt: Format) -> String {
    match fmt {
        Format::Txt => visible(segs).map(|s| s.text.trim()).collect::<Vec<_>>().join("\n"),
        Format::Timed => visible(segs)
            .map(|s| format!("[{}] {}", clock(s.start), s.text.trim()))
            .collect::<Vec<_>>()
            .join("\n"),
        Format::Srt => visible(segs)
            .enumerate()
            .map(|(i, s)| {
                format!(
                    "{}\n{} --> {}\n{}\n\n",
                    i + 1,
                    stamp(s.start, ','),
                    stamp(s.end, ','),
                    s.text.trim()
                )
            })
            .collect(),
        Format::Vtt => {
            let body: String = visible(segs)
                .map(|s| format!("{} --> {}\n{}\n\n", stamp(s.start, '.'), stamp(s.end, '.'), s.text.trim()))
                .collect();
            format!("WEBVTT\n\n{body}")
        }
        Format::Json => {
            let items: Vec<String> = visible(segs)
                .enumerate()
                .map(|(i, s)| {
                    format!(
                        "    {{\"id\": {}, \"start\": {:.3}, \"end\": {:.3}, \"text\": {}}}",
                        i,
                        s.start,
                        s.end,
                        json_string(s.text.trim())
                    )
                })
                .collect();
            format!(
                "{{\n  \"language\": {},\n  \"duration\": {:.3},\n  \"text\": {},\n  \"segments\": [\n{}\n  ]\n}}\n",
                json_string(meta.language),
                meta.duration,
                json_string(&render(segs, meta, Format::Txt).replace('\n', " ")),
                items.join(",\n")
            )
        }
    }
}

fn with_ext(base: &Path, ext: &str) -> PathBuf {
    let mut s = base.as_os_str().to_owned();
    s.push(".");
    s.push(ext);
    s.into()
}

/// Основа имени результата рядом с источником. Два файла с одним именем (`a.mp3` и `a.wav`) в одной сессии не затирают друг друга.
pub fn unique_base(src: &Path, used: &mut HashSet<PathBuf>) -> PathBuf {
    let dir = src.parent().map(Path::to_path_buf).unwrap_or_default();
    let stem = src
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "transcript".into());
    let mut base = dir.join(&stem);
    let mut n = 2;
    while used.contains(&base) {
        base = dir.join(format!("{stem} ({n})"));
        n += 1;
    }
    used.insert(base.clone());
    base
}

/// Записывает результат в указанных форматах; возвращает пути созданных файлов.
pub fn save_all(base: &Path, segs: &[Seg], meta: &Meta, formats: &[Format]) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    for f in formats {
        let path = with_ext(base, f.ext());
        std::fs::write(&path, render(segs, meta, *f)).map_err(|e| format!("{}: {}", path.display(), e))?;
        out.push(path);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(a: f64, b: f64, t: &str) -> Seg {
        Seg {
            start: a,
            end: b,
            text: t.into(),
        }
    }
    fn meta() -> Meta<'static> {
        Meta {
            language: "ru",
            duration: 12.5,
        }
    }

    #[test]
    fn srt_format() {
        let s = render(&[seg(1.03, 7.17, " раз "), seg(3661.5, 3662.0, "два")], &meta(), Format::Srt);
        assert_eq!(
            s,
            "1\n00:00:01,030 --> 00:00:07,170\nраз\n\n2\n01:01:01,500 --> 01:01:02,000\nдва\n\n"
        );
    }

    #[test]
    fn vtt_has_header_and_dots() {
        let s = render(&[seg(1.0, 2.5, "a")], &meta(), Format::Vtt);
        assert_eq!(s, "WEBVTT\n\n00:00:01.000 --> 00:00:02.500\na\n\n");
    }

    #[test]
    fn plain_and_timed_skip_empty() {
        let segs = [seg(0.0, 1.0, " а"), seg(1.0, 2.0, "  "), seg(65.0, 66.0, "б ")];
        assert_eq!(render(&segs, &meta(), Format::Txt), "а\nб");
        assert_eq!(render(&segs, &meta(), Format::Timed), "[0:00] а\n[1:05] б");
    }

    #[test]
    fn json_is_escaped() {
        let s = render(&[seg(0.0, 1.0, "он сказал \"да\"\\")], &meta(), Format::Json);
        assert!(s.contains("\"text\": \"он сказал \\\"да\\\"\\\\\""));
        assert!(s.contains("\"language\": \"ru\""));
        assert!(s.contains("\"duration\": 12.500"));
    }

    #[test]
    fn same_stem_does_not_overwrite() {
        let mut used = HashSet::new();
        let a = unique_base(Path::new("/x/jfk.mp3"), &mut used);
        let b = unique_base(Path::new("/x/jfk.wav"), &mut used);
        assert_ne!(a, b);
        assert!(b.to_string_lossy().ends_with("jfk (2)"));
    }

    #[test]
    fn timed_does_not_overwrite_plain() {
        assert_ne!(Format::Txt.ext(), Format::Timed.ext());
    }

    #[test]
    fn dotted_names_keep_their_stem() {
        let mut used = HashSet::new();
        let base = unique_base(Path::new("/x/lecture.part.1.mp4"), &mut used);
        assert_eq!(with_ext(&base, "txt"), Path::new("/x/lecture.part.1.txt"));
    }
}
