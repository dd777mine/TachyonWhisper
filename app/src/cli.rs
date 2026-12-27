// [TachyonWhisper] режим без окна: `tachyon run`, `tachyon info`, `tachyon serve`, справка.
use crate::export::{self, Format, Meta};
use crate::i18n::{Lang, Msg};
use crate::{api, engine, hw};
use std::collections::HashSet;
use std::ffi::OsString;
use std::path::PathBuf;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub struct RunOpts {
    pub files: Vec<PathBuf>,
    pub lang: String,
    pub formats: Vec<Format>,
    pub out: Option<PathBuf>,
    pub to_stdout: bool,
    pub quiet: bool,
}

pub enum Command {
    Gui(Vec<PathBuf>),
    Run(RunOpts),
    Serve(api::Opts),
    Info,
    Help,
    Version,
}

pub const HELP: &str = "\
TachyonWhisper - fast speech-to-text

USAGE:
  tachyon [FILE...]            open the window (files are queued)
  tachyon run [OPTIONS] FILE...  transcribe without a window
  tachyon serve [OPTIONS]      start a local HTTP API
  tachyon info                 show the engine, models and graphics card
  tachyon --help | --version

RUN OPTIONS:
  -l, --lang CODE      speech language: auto (default), ru, en, uk, de, ...
  -f, --format LIST    comma-separated: txt, timed, srt, vtt, json (default: txt)
  -o, --out DIR        directory for the result files (default: next to each input)
      --stdout         print the first format to stdout instead of writing files
  -q, --quiet          no progress on stderr

SERVE OPTIONS:
      --host ADDR      address to listen on (default 127.0.0.1)
      --port N         port (default 8765)
      --token SECRET   require 'Authorization: Bearer SECRET'
      --max-mb N       largest accepted upload in megabytes (default 4096)

EXIT CODES: 0 success, 1 failure, 2 usage error.
";

fn value(args: &mut std::iter::Peekable<std::vec::IntoIter<OsString>>, flag: &str) -> Result<String, String> {
    args.next()
        .map(|v| v.to_string_lossy().into_owned())
        .ok_or_else(|| format!("{flag} needs a value"))
}

pub fn parse(args: Vec<OsString>) -> Result<Command, String> {
    let first = args.first().map(|a| a.to_string_lossy().into_owned()).unwrap_or_default();
    match first.as_str() {
        "--help" | "-h" | "help" => return Ok(Command::Help),
        "--version" | "-V" => return Ok(Command::Version),
        "info" => return Ok(Command::Info),
        "run" | "serve" => {}
        s if s.starts_with('-') => return Err(format!("unknown option {s}")),
        _ => return Ok(Command::Gui(args.into_iter().map(PathBuf::from).collect())),
    }
    let mut it = args.into_iter().skip(1).collect::<Vec<_>>().into_iter().peekable();
    if first == "serve" {
        let mut o = api::Opts::default();
        while let Some(a) = it.next() {
            let a = a.to_string_lossy().into_owned();
            match a.as_str() {
                "--host" => o.host = value(&mut it, &a)?,
                "--port" => o.port = value(&mut it, &a)?.parse().map_err(|_| "--port needs a number".to_string())?,
                "--token" => o.token = Some(value(&mut it, &a)?),
                "--max-mb" => o.max_mb = value(&mut it, &a)?.parse().map_err(|_| "--max-mb needs a number".to_string())?,
                other => return Err(format!("unknown option {other}")),
            }
        }
        return Ok(Command::Serve(o));
    }
    let mut o = RunOpts {
        files: vec![],
        lang: "auto".into(),
        formats: vec![Format::Txt],
        out: None,
        to_stdout: false,
        quiet: false,
    };
    while let Some(a) = it.next() {
        let s = a.to_string_lossy().into_owned();
        match s.as_str() {
            "-l" | "--lang" => o.lang = value(&mut it, &s)?,
            "-f" | "--format" => {
                let v = value(&mut it, &s)?;
                o.formats = v
                    .split(',')
                    .map(|k| Format::from_key(k).ok_or_else(|| format!("unknown format '{k}'")))
                    .collect::<Result<_, _>>()?;
            }
            "-o" | "--out" => o.out = Some(PathBuf::from(value(&mut it, &s)?)),
            "--stdout" => o.to_stdout = true,
            "-q" | "--quiet" => o.quiet = true,
            f if f.starts_with('-') => return Err(format!("unknown option {f}")),
            _ => o.files.push(PathBuf::from(a)),
        }
    }
    if o.files.is_empty() {
        return Err("no input files".into());
    }
    if o.to_stdout && o.files.len() > 1 {
        return Err("--stdout takes a single file".into());
    }
    Ok(Command::Run(o))
}

/// Windows: у приложения без консольной подсистемы подключаем консоль родителя, чтобы вывод был виден в терминале.
pub fn attach_console() {
    #[cfg(windows)]
    {
        extern "system" {
            fn AttachConsole(pid: u32) -> i32;
        }
        // SAFETY: вызов WinAPI без указателей; ошибка (нет родительской консоли) безвредна
        unsafe {
            AttachConsole(0xFFFF_FFFF);
        }
    }
}

fn setup_or_exit(lang: Lang) -> Result<(engine::Setup, hw::Shared), i32> {
    let gpu = hw::query();
    match engine::setup(gpu.as_ref()) {
        Ok(s) => Ok((s, std::sync::Arc::new(std::sync::Mutex::new(gpu)))),
        Err(m) => {
            eprintln!("error: {}", m.text(lang));
            Err(1)
        }
    }
}

pub fn run(o: RunOpts) -> i32 {
    let ui = Lang::detect();
    let (setup, _) = match setup_or_exit(ui) {
        Ok(x) => x,
        Err(code) => return code,
    };
    let mut used = HashSet::new();
    let mut failed = 0;
    for src in &o.files {
        let name = src.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if !src.is_file() {
            eprintln!("error: {name}: file not found");
            failed += 1;
            continue;
        }
        let mut last = 0u32;
        let res = engine::transcribe(&setup, src, &o.lang, |ev| {
            if let engine::Event::Progress(p) = ev {
                if !o.quiet && *p >= last + 10 {
                    last = *p - *p % 10;
                    eprintln!("{name}: {p}%");
                }
            }
        });
        let (segs, secs) = match res {
            Ok(r) => r,
            Err(m) => {
                eprintln!("error: {name}: {}", m.text(ui));
                failed += 1;
                continue;
            }
        };
        if segs.is_empty() {
            eprintln!("warning: {name}: {}", Msg::NoSpeech.text(ui));
        }
        let meta = Meta {
            language: &o.lang,
            duration: secs,
        };
        if o.to_stdout {
            println!("{}", export::render(&segs, &meta, o.formats[0]));
            continue;
        }
        let base = match &o.out {
            Some(dir) => {
                let _ = std::fs::create_dir_all(dir);
                export::unique_base(&dir.join(src.file_name().unwrap_or_default()), &mut used)
            }
            None => export::unique_base(&std::path::absolute(src).unwrap_or_else(|_| src.clone()), &mut used),
        };
        match export::save_all(&base, &segs, &meta, &o.formats) {
            Ok(paths) => {
                for p in paths {
                    println!("{}", p.display());
                }
            }
            Err(e) => {
                eprintln!("error: {name}: {}", Msg::SaveFailed(e).text(ui));
                failed += 1;
            }
        }
    }
    i32::from(failed > 0)
}

pub fn info() -> i32 {
    let ui = Lang::detect();
    println!("TachyonWhisper {VERSION}");
    let gpu = hw::query();
    match &gpu {
        Some(g) => println!(
            "gpu:    {} ({} / {} MB used, compute {})",
            g.name, g.vram_used_mb, g.vram_total_mb, g.cc
        ),
        None => println!("gpu:    not found"),
    }
    match engine::setup(gpu.as_ref()) {
        Ok(s) => {
            println!(
                "mode:   {}{}",
                crate::i18n::t(Lang::En, s.mode.title),
                if s.mode.verified { "" } else { " (untested)" }
            );
            println!("engine: {}", s.cli.display());
            println!("model:  {}", s.model.display());
            println!(
                "vad:    {}",
                s.vad
                    .as_ref()
                    .map_or("not found (silence is not cut)".into(), |p| p.display().to_string())
            );
            0
        }
        Err(m) => {
            println!("status: {}", m.text(ui));
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<OsString> {
        v.iter().map(OsString::from).collect()
    }

    #[test]
    fn bare_files_open_the_window() {
        assert!(matches!(parse(args(&["a.mp3", "b.wav"])).unwrap(), Command::Gui(f) if f.len() == 2));
        assert!(matches!(parse(args(&[])).unwrap(), Command::Gui(f) if f.is_empty()));
    }

    #[test]
    fn run_options() {
        let Command::Run(o) = parse(args(&["run", "-l", "ru", "-f", "srt,json", "-o", "out", "x.mp3"])).unwrap() else {
            panic!()
        };
        assert_eq!(o.lang, "ru");
        assert_eq!(o.formats, vec![Format::Srt, Format::Json]);
        assert_eq!(o.out, Some(PathBuf::from("out")));
    }

    #[test]
    fn usage_errors() {
        assert!(parse(args(&["run"])).is_err());
        assert!(parse(args(&["run", "-f", "doc", "x"])).is_err());
        assert!(parse(args(&["run", "--stdout", "a", "b"])).is_err());
        assert!(parse(args(&["--bogus"])).is_err());
        assert!(parse(args(&["serve", "--port", "abc"])).is_err());
    }

    #[test]
    fn serve_defaults() {
        let Command::Serve(o) = parse(args(&["serve", "--port", "9000", "--token", "t"])).unwrap() else {
            panic!()
        };
        assert_eq!((o.host.as_str(), o.port, o.token.as_deref()), ("127.0.0.1", 9000, Some("t")));
    }
}
