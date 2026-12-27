// [TachyonWhisper] поиск файлов движка и запуск расшифровки отдельным процессом whisper-cli.
// Модуль не знает про окно: о событиях сообщает через канал и функцию `Notify`.
use crate::i18n::{Msg, K};
use crate::{
    audio,
    hw::Gpu,
    modes::{Mode, MODES},
};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex};

/// Вызывается после каждого события; окно использует её, чтобы перерисоваться.
pub type Notify = Arc<dyn Fn() + Send + Sync>;

pub fn no_notify() -> Notify {
    Arc::new(|| {})
}

#[derive(Clone, Debug)]
pub struct Seg {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

pub enum Event {
    /// этап до первых процентов
    Stage(K),
    Duration(f64),
    Progress(u32),
    Seg(Seg),
    Done,
    Failed(Msg),
}

pub struct Setup {
    pub cli: PathBuf,
    pub model: PathBuf,
    pub vad: Option<PathBuf>,
    pub enc_blob: Option<PathBuf>,
    pub dec_blob: Option<PathBuf>,
    pub mode: &'static Mode,
}

pub fn hide_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

fn exe(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    }
}

/// Ищет исполняемый файл движка: переменная окружения, затем папки рядом с программой и выше, затем `extra`.
fn find_bin(name: &str, env: &str, extra: &[PathBuf]) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os(env).map(PathBuf::from).filter(|p| p.exists()) {
        return Some(p);
    }
    let name = exe(name);
    let mut dir = std::env::current_exe().ok()?.parent().map(Path::to_path_buf);
    for _ in 0..6 {
        let d = dir?;
        for rel in ["", "bin", "build-cuda/bin", "build-cpu/bin", "build/bin"] {
            let p = d.join(rel).join(&name);
            if p.exists() {
                return Some(p);
            }
        }
        dir = d.parent().map(Path::to_path_buf);
    }
    extra.iter().map(|d| d.join(&name)).find(|p| p.exists())
}

fn home() -> Option<PathBuf> {
    std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from)
}

fn model_dirs() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = Vec::new();
    if let Some(d) = std::env::var_os("TACHYON_MODELS") {
        v.push(d.into());
    }
    if let Ok(me) = std::env::current_exe() {
        let mut dir = me.parent();
        for _ in 0..6 {
            if let Some(d) = dir {
                v.push(d.join("models"));
                dir = d.parent();
            }
        }
    }
    if let Some(h) = home() {
        v.push(h.join("whisper"));
        v.push(h.join("vega-lab"));
    }
    v.into_iter().filter(|d| d.is_dir()).collect()
}

fn find_file(dirs: &[PathBuf], names: &[&str]) -> Option<PathBuf> {
    names.iter().find_map(|n| dirs.iter().map(|d| d.join(n)).find(|p| p.is_file()))
}

/// Выбор режима под железо и поиск всех нужных файлов.
pub fn setup(gpu: Option<&Gpu>) -> Result<Setup, Msg> {
    let dirs = model_dirs();
    let mode = MODES.iter().find(|m| (m.matches)(gpu)).ok_or(Msg::NoEngine)?;
    let cli = if mode.server {
        let extra: Vec<PathBuf> = home().into_iter().map(|h| h.join("vega-lab/bin")).collect();
        find_bin("whisper-server-vega", "TACHYON_SERVER", &extra).ok_or(Msg::NoVegaFiles)?
    } else {
        find_bin("whisper-cli", "TACHYON_CLI", &[]).ok_or(Msg::NoEngine)?
    };
    let model = find_file(&dirs, mode.model_files).ok_or_else(|| Msg::NoModel {
        files: mode.model_files.join(" / "),
        mode: mode_name(mode),
    })?;
    let (enc_blob, dec_blob) = if mode.server {
        match (find_file(&dirs, &["vega_enc_v2.bin"]), find_file(&dirs, &["vega_dec.bin"])) {
            (Some(e), Some(d)) => (Some(e), Some(d)),
            _ => return Err(Msg::NoVegaFiles),
        }
    } else if mode.blobs {
        let e = find_file(&dirs, &["Whisper-Turbo-W4A4-QAT.bin"]);
        let d = find_file(&dirs, &["Whisper-Turbo-WDEC.wd4"]);
        if e.is_none() || d.is_none() {
            return Err(Msg::NoBlobs);
        }
        (e, d)
    } else {
        (None, None)
    };
    let vad = find_file(&dirs, &["ggml-silero-v5.1.2.bin"]);
    Ok(Setup {
        cli,
        model,
        vad,
        enc_blob,
        dec_blob,
        mode,
    })
}

/// Короткое неизменяемое имя режима для сообщений об ошибках.
fn mode_name(m: &Mode) -> &'static str {
    crate::i18n::t(crate::i18n::Lang::En, m.title)
}

/// `[00:01:02.030 --> 00:01:07.170]   текст` -> сегмент
pub fn parse_seg(line: &str) -> Option<Seg> {
    let rest = line.trim_start().strip_prefix('[')?;
    let (times, text) = rest.split_once(']')?;
    let (a, b) = times.split_once("-->")?;
    Some(Seg {
        start: parse_ts(a)?,
        end: parse_ts(b)?,
        text: text.trim().to_string(),
    })
}

fn parse_ts(s: &str) -> Option<f64> {
    let mut it = s.trim().split(':');
    let h: f64 = it.next()?.parse().ok()?;
    let m: f64 = it.next()?.parse().ok()?;
    let sec: f64 = it.next()?.replace(',', ".").parse().ok()?;
    Some(h * 3600.0 + m * 60.0 + sec)
}

/// `whisper_print_progress_callback: progress =  45%` -> 45
pub fn parse_progress(line: &str) -> Option<u32> {
    let rest = line.split("progress =").nth(1)?;
    rest.trim().trim_end_matches('%').trim().parse().ok()
}

fn threads() -> String {
    std::thread::available_parallelism()
        .map(|n| n.get().min(12))
        .unwrap_or(4)
        .to_string()
}

/// Запускает расшифровку в фоне. События идут в `tx`; `slot` хранит процесс, чтобы его можно было остановить.
pub fn run(setup: &Setup, src: PathBuf, lang: String, tx: Sender<Event>, slot: Arc<Mutex<Option<Child>>>, notify: Notify) {
    if setup.mode.server {
        return run_server(setup, src, lang, tx, slot, notify);
    }
    let mut cmd = Command::new(&setup.cli);
    cmd.arg("-m").arg(&setup.model).args(["-l", &lang, "-pp", "-t", &threads()]);
    if let Some(v) = &setup.vad {
        cmd.arg("--vad").arg("-vm").arg(v);
    }
    cmd.args(setup.mode.extra);
    if let Some(e) = &setup.enc_blob {
        cmd.env("WENC_W4A4_FILE", e);
    }
    if let Some(d) = &setup.dec_blob {
        cmd.env("WDEC_FILE", d);
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(Stdio::null());
    hide_window(&mut cmd);

    std::thread::spawn(move || {
        let send = |e: Event| {
            let _ = tx.send(e);
            notify();
        };
        send(Event::Stage(K::StageAudio));
        let prep = match audio::prepare(&src) {
            Ok(p) => p,
            Err(e) => return send(Event::Failed(e)),
        };
        send(Event::Duration(prep.secs));
        send(Event::Stage(K::StageLoad));
        cmd.arg("-f").arg(&prep.wav);
        let cleanup = |p: &audio::Prepared| {
            if p.temp {
                let _ = std::fs::remove_file(&p.wav);
            }
        };
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                cleanup(&prep);
                return send(Event::Failed(Msg::SpawnFailed(e.to_string())));
            }
        };
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        *slot.lock().unwrap() = Some(child);

        // stderr: проценты и сообщения об отказе
        let tx2 = tx.clone();
        let notify2 = notify.clone();
        let errs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let errs2 = errs.clone();
        let t_err = std::thread::spawn(move || {
            let Some(se) = stderr else { return };
            for raw in BufReader::new(se).split(b'\n').flatten() {
                let line = String::from_utf8_lossy(&raw).trim().to_string();
                if let Some(p) = parse_progress(&line) {
                    let _ = tx2.send(Event::Progress(p.min(100)));
                } else if line.contains("Prologue encoded") {
                    let _ = tx2.send(Event::Stage(K::StageDecode));
                } else if (line.contains("[Wispher-Custom]") && (line.contains("не поддерж") || line.contains("только на")))
                    || line.starts_with("error")
                {
                    errs2.lock().unwrap().push(line.replace("[Wispher-Custom] ", ""));
                }
                notify2();
            }
        });
        send(Event::Stage(K::StageEncode));
        if let Some(so) = stdout {
            for raw in BufReader::new(so).split(b'\n').flatten() {
                if let Some(seg) = parse_seg(&String::from_utf8_lossy(&raw)) {
                    send(Event::Seg(seg));
                }
            }
        }
        let _ = t_err.join();
        let status = slot.lock().unwrap().take().and_then(|mut c| c.wait().ok());
        cleanup(&prep);
        match status {
            Some(s) if s.success() => send(Event::Done),
            _ => {
                let msg = errs.lock().unwrap().first().cloned().unwrap_or_default();
                send(Event::Failed(Msg::EngineFailed(msg)))
            }
        }
    });
}

/// Аргументы whisper-server-vega: те же, с которыми сервер работал в бою (`-p 64`, VAD с теми же порогами).
fn server_args(s: &Setup, port: u16) -> Vec<std::ffi::OsString> {
    let mut a: Vec<std::ffi::OsString> = vec!["-m".into(), s.model.clone().into()];
    if let (Some(e), Some(d)) = (&s.enc_blob, &s.dec_blob) {
        a.extend(["--vega-enc".into(), e.clone().into(), "--vega-dec".into(), d.clone().into()]);
    }
    if let Some(v) = &s.vad {
        a.extend(["--vad".into(), "-vm".into(), v.clone().into()]);
        for x in ["-vt", "0.55", "-vspd", "250", "-vsd", "64", "-vp", "15", "-vo", "0.0"] {
            a.push(x.into());
        }
    }
    for x in ["-l", "auto", "--host", "127.0.0.1", "--port", &port.to_string(), "-p", "64"] {
        a.push(x.into());
    }
    a
}

/// Расшифровка через whisper-server (AMD Vega): сервер запускается на свободном порту на время одного файла.
fn run_server(setup: &Setup, src: PathBuf, lang: String, tx: Sender<Event>, slot: Arc<Mutex<Option<Child>>>, notify: Notify) {
    let bin = setup.cli.clone();
    let mut cmd = Command::new(&bin);
    let port = crate::server_backend::free_port();
    if let Some(p) = port {
        cmd.args(server_args(setup, p));
    }
    cmd.stdout(Stdio::null()).stderr(Stdio::null()).stdin(Stdio::null());
    hide_window(&mut cmd);
    std::thread::spawn(move || {
        let send = |e: Event| {
            let _ = tx.send(e);
            notify();
        };
        send(Event::Stage(K::StageAudio));
        let prep = match audio::prepare(&src) {
            Ok(p) => p,
            Err(e) => return send(Event::Failed(e)),
        };
        send(Event::Duration(prep.secs));
        send(Event::Stage(K::StageLoad));
        let finish = |p: &audio::Prepared| {
            if let Some(mut c) = slot.lock().unwrap().take() {
                let _ = c.kill();
                let _ = c.wait();
            }
            if p.temp {
                let _ = std::fs::remove_file(&p.wav);
            }
        };
        let Some(port) = port else {
            finish(&prep);
            return send(Event::Failed(Msg::SpawnFailed("no free port".into())));
        };
        match cmd.spawn() {
            Ok(c) => *slot.lock().unwrap() = Some(c),
            Err(e) => {
                finish(&prep);
                return send(Event::Failed(Msg::SpawnFailed(e.to_string())));
            }
        }
        let alive = || slot.lock().unwrap().as_mut().is_some_and(|c| matches!(c.try_wait(), Ok(None)));
        if !crate::server_backend::wait_ready(port, std::time::Duration::from_secs(180), alive) {
            finish(&prep);
            return send(Event::Failed(Msg::EngineFailed(String::new())));
        }
        send(Event::Stage(K::StageDecode));
        let result = std::fs::read(&prep.wav).map_err(|e| e.to_string()).and_then(|wav| {
            use crate::server_backend::{split_wav, transcribe, MAX_CHUNK_SECS};
            let Some(chunks) = split_wav(&wav, MAX_CHUNK_SECS) else {
                return transcribe(port, &wav, &lang);
            };
            // очень длинная запись: по куску за запрос, сдвигая метки времени; прогресс — по готовым кускам
            let n = chunks.len();
            let mut all = Vec::new();
            for (i, c) in chunks.iter().enumerate() {
                let mut segs = transcribe(port, &c.wav, &lang)?;
                for s in &mut segs {
                    s.start += c.offset;
                    s.end += c.offset;
                }
                all.extend(segs);
                send(Event::Progress(((i + 1) * 100 / n) as u32));
            }
            Ok(all)
        });
        finish(&prep);
        match result {
            Ok(segs) => {
                for s in segs {
                    send(Event::Seg(s));
                }
                send(Event::Done);
            }
            Err(m) => send(Event::Failed(Msg::EngineFailed(m))),
        }
    });
}

pub fn stop(slot: &Arc<Mutex<Option<Child>>>) {
    if let Some(c) = slot.lock().unwrap().as_mut() {
        let _ = c.kill();
    }
}

/// Расшифровка с ожиданием результата: для режима без окна и HTTP API.
/// `on_event` получает этапы и проценты; возвращает сегменты и длительность записи.
pub fn transcribe(setup: &Setup, src: &Path, lang: &str, mut on_event: impl FnMut(&Event)) -> Result<(Vec<Seg>, f64), Msg> {
    let (tx, rx) = channel();
    run(
        setup,
        src.to_path_buf(),
        lang.to_string(),
        tx,
        Arc::new(Mutex::new(None)),
        no_notify(),
    );
    let (mut segs, mut secs) = (Vec::new(), 0.0);
    for ev in rx {
        on_event(&ev);
        match ev {
            Event::Seg(s) => segs.push(s),
            Event::Duration(d) => secs = d,
            Event::Done => return Ok((segs, secs)),
            Event::Failed(m) => return Err(m),
            _ => {}
        }
    }
    Err(Msg::EngineFailed(String::new()))
}

pub fn open_folder(file: &Path) {
    let dir = file.parent().unwrap_or(Path::new("."));
    #[cfg(windows)]
    let _ = Command::new("explorer")
        .arg(format!("/select,{}", file.display()))
        .spawn()
        .or_else(|_| Command::new("explorer").arg(dir).spawn());
    #[cfg(target_os = "macos")]
    let _ = Command::new("open").arg(dir).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = Command::new("xdg-open").arg(dir).spawn();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seg_line() {
        let s = parse_seg("[00:01:02.030 --> 00:01:07.170]   привет мир").unwrap();
        assert!((s.start - 62.03).abs() < 1e-6 && (s.end - 67.17).abs() < 1e-6);
        assert_eq!(s.text, "привет мир");
        assert!(parse_seg("whisper_full: что-то").is_none());
    }

    #[test]
    fn progress_line() {
        assert_eq!(parse_progress("whisper_print_progress_callback: progress =  45%"), Some(45));
        assert_eq!(parse_progress("другая строка"), None);
    }
}
