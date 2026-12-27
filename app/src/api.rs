// [TachyonWhisper] локальный HTTP API без внешних зависимостей: `tachyon serve`.
//   GET  /health                      -> {"status":"ok"}
//   GET  /info                        -> версия, режим, видеокарта, занят ли движок
//   POST /transcribe?lang=ru&format=json&name=talk.mp3   (тело — байты файла)
// Одновременно обрабатывается один файл: остальные получают 503 и Retry-After.
use crate::export::{self, Format, Meta};
use crate::i18n::{Lang, Msg};
use crate::{cli, engine, hw};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub struct Opts {
    pub host: String,
    pub port: u16,
    pub token: Option<String>,
    pub max_mb: u64,
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            host: "127.0.0.1".into(),
            port: 8765,
            token: None,
            max_mb: 4096,
        }
    }
}

struct Shared {
    setup: engine::Setup,
    gpu: hw::Shared,
    token: Option<String>,
    max_bytes: u64,
    worker: Mutex<()>,
}

struct Request {
    method: String,
    path: String,
    query: Vec<(String, String)>,
    headers: Vec<(String, String)>,
    /// байты тела, уже прочитанные вместе с заголовками
    leftover: Vec<u8>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
    fn param(&self, name: &str) -> Option<&str> {
        self.query.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
}

fn url_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len() => match u8::from_str_radix(&s[i + 1..i + 3], 16) {
                Ok(v) => {
                    out.push(v);
                    i += 2;
                }
                Err(_) => out.push(b'%'),
            },
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_request(head: &str, leftover: Vec<u8>) -> Option<Request> {
    let mut lines = head.split("\r\n");
    let mut first = lines.next()?.split(' ');
    let method = first.next()?.to_string();
    let target = first.next()?;
    let (path, q) = target.split_once('?').unwrap_or((target, ""));
    let query = q
        .split('&')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let (k, v) = p.split_once('=').unwrap_or((p, ""));
            (url_decode(k), url_decode(v))
        })
        .collect();
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_lowercase(), v.trim().to_string()))
        .collect();
    Some(Request {
        method,
        path: path.to_string(),
        query,
        headers,
        leftover,
    })
}

fn respond(s: &mut TcpStream, code: u16, reason: &str, mime: &str, body: &str, extra: &str) {
    let head = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nConnection: close\r\n{extra}\r\n",
        body.len()
    );
    let _ = s.write_all(head.as_bytes());
    let _ = s.write_all(body.as_bytes());
}

fn json_err(s: &mut TcpStream, code: u16, reason: &str, msg: &str, extra: &str) {
    let body = format!("{{\"error\": {}}}", json_quote(msg));
    respond(s, code, reason, "application/json; charset=utf-8", &body, extra);
}

fn json_quote(s: &str) -> String {
    export::json_string(s)
}

fn read_head(s: &mut TcpStream) -> Option<(String, Vec<u8>)> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let n = s.read(&mut chunk).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..pos]).into_owned();
            return Some((head, buf[pos + 4..].to_vec()));
        }
        if buf.len() > 16 * 1024 {
            return None;
        }
    }
}

/// Расширение для временного файла берём из `name`, только буквы и цифры: ffmpeg определяет формат и по содержимому.
fn safe_ext(name: &str) -> String {
    let ext: String = name
        .rsplit_once('.')
        .map(|(_, e)| e)
        .unwrap_or("")
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(5)
        .collect();
    if ext.is_empty() {
        "bin".into()
    } else {
        ext
    }
}

fn authorized(sh: &Shared, req: &Request) -> bool {
    match &sh.token {
        None => true,
        Some(t) => req
            .header("authorization")
            .and_then(|h| h.strip_prefix("Bearer "))
            .is_some_and(|v| v == t),
    }
}

fn handle(mut s: TcpStream, sh: Arc<Shared>) {
    let _ = s.set_read_timeout(Some(Duration::from_secs(120)));
    let Some((head, leftover)) = read_head(&mut s) else { return };
    let Some(req) = parse_request(&head, leftover) else {
        return json_err(&mut s, 400, "Bad Request", "malformed request", "");
    };
    if req.path == "/health" && req.method == "GET" {
        return respond(&mut s, 200, "OK", "application/json", "{\"status\": \"ok\"}", "");
    }
    if !authorized(&sh, &req) {
        return json_err(
            &mut s,
            401,
            "Unauthorized",
            "missing or wrong bearer token",
            "WWW-Authenticate: Bearer\r\n",
        );
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/info") => {
            let g = sh.gpu.lock().unwrap().clone();
            let gpu = match g {
                Some(g) => format!(
                    "{{\"name\": {}, \"utilization\": {}, \"vram_used_mb\": {}, \"vram_total_mb\": {}, \"temperature_c\": {}, \"power_w\": {}}}",
                    json_quote(&g.name), g.util, g.vram_used_mb, g.vram_total_mb, g.temp_c, g.power_w
                ),
                None => "null".into(),
            };
            let busy = sh.worker.try_lock().is_err();
            let body = format!(
                "{{\"version\": {}, \"mode\": {}, \"verified\": {}, \"busy\": {}, \"gpu\": {}}}",
                json_quote(cli::VERSION),
                json_quote(crate::i18n::t(Lang::En, sh.setup.mode.title)),
                sh.setup.mode.verified,
                busy,
                gpu
            );
            respond(&mut s, 200, "OK", "application/json; charset=utf-8", &body, "");
        }
        ("POST", "/transcribe") => transcribe(&mut s, &sh, req),
        (_, "/info" | "/transcribe") => json_err(&mut s, 405, "Method Not Allowed", "wrong method", ""),
        _ => json_err(&mut s, 404, "Not Found", "unknown path", ""),
    }
}

fn transcribe(s: &mut TcpStream, sh: &Shared, req: Request) {
    let lang = req.param("lang").unwrap_or("auto").to_string();
    if !lang.chars().all(|c| c.is_ascii_alphabetic()) || lang.len() > 8 {
        return json_err(s, 400, "Bad Request", "invalid lang", "");
    }
    let Some(fmt) = Format::from_key(req.param("format").unwrap_or("json")) else {
        return json_err(s, 400, "Bad Request", "format must be one of: txt, timed, srt, vtt, json", "");
    };
    let Some(len) = req.header("content-length").and_then(|v| v.parse::<u64>().ok()).filter(|n| *n > 0) else {
        return json_err(
            s,
            411,
            "Length Required",
            "send the file as the request body with Content-Length",
            "",
        );
    };
    if len > sh.max_bytes {
        return json_err(s, 413, "Payload Too Large", "file is larger than --max-mb", "");
    }
    let Ok(_slot) = sh.worker.try_lock() else {
        return json_err(s, 503, "Service Unavailable", "engine is busy, retry later", "Retry-After: 2\r\n");
    };

    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp: PathBuf = std::env::temp_dir().join(format!(
        "tachyon_api_{}_{}.{}",
        std::process::id(),
        stamp,
        safe_ext(req.param("name").unwrap_or(""))
    ));
    let stored = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        let first = (req.leftover.len() as u64).min(len) as usize;
        f.write_all(&req.leftover[..first])?;
        let mut left = len - first as u64;
        let mut buf = vec![0u8; 1 << 20];
        while left > 0 {
            let want = left.min(buf.len() as u64) as usize;
            let n = s.read(&mut buf[..want])?;
            if n == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            f.write_all(&buf[..n])?;
            left -= n as u64;
        }
        Ok(())
    })();
    if stored.is_err() {
        let _ = std::fs::remove_file(&tmp);
        return json_err(s, 400, "Bad Request", "the upload was interrupted", "");
    }

    let res = engine::transcribe(&sh.setup, &tmp, &lang, |_| {});
    let _ = std::fs::remove_file(&tmp);
    match res {
        Ok((segs, secs)) => {
            let body = export::render(
                &segs,
                &Meta {
                    language: &lang,
                    duration: secs,
                },
                fmt,
            );
            respond(s, 200, "OK", fmt.mime(), &body, "");
        }
        Err(Msg::FfmpegFailed(_)) => json_err(
            s,
            422,
            "Unprocessable Entity",
            "the file could not be decoded as audio or video",
            "",
        ),
        Err(m) => json_err(s, 500, "Internal Server Error", &m.text(Lang::En), ""),
    }
}

pub fn serve(o: Opts) -> i32 {
    let gpu = hw::query();
    let setup = match engine::setup(gpu.as_ref()) {
        Ok(s) => s,
        Err(m) => {
            eprintln!("error: {}", m.text(Lang::detect()));
            return 1;
        }
    };
    let listener = match TcpListener::bind((o.host.as_str(), o.port)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: cannot listen on {}:{}: {e}", o.host, o.port);
            return 1;
        }
    };
    if o.token.is_none() && o.host != "127.0.0.1" && o.host != "localhost" {
        eprintln!(
            "warning: listening on {} without --token: anyone on the network can use this server",
            o.host
        );
    }
    println!(
        "TachyonWhisper {} API: http://{}:{}  ({})",
        cli::VERSION,
        o.host,
        o.port,
        crate::i18n::t(Lang::En, setup.mode.title)
    );
    let gpu_shared = hw::spawn(engine::no_notify());
    let shared = Arc::new(Shared {
        setup,
        gpu: gpu_shared,
        token: o.token,
        max_bytes: o.max_mb * 1024 * 1024,
        worker: Mutex::new(()),
    });
    for stream in listener.incoming().flatten() {
        let sh = shared.clone();
        std::thread::spawn(move || handle(stream, sh));
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_percent_and_plus() {
        assert_eq!(url_decode("talk%20one+two.mp3"), "talk one two.mp3");
        assert_eq!(url_decode("100%"), "100%");
        assert_eq!(url_decode("%zz"), "%zz");
    }

    #[test]
    fn request_parsing() {
        let r = parse_request(
            "POST /transcribe?lang=ru&format=srt&name=a%20b.mp3 HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\nAuthorization: Bearer k",
            vec![1, 2],
        )
        .unwrap();
        assert_eq!((r.method.as_str(), r.path.as_str()), ("POST", "/transcribe"));
        assert_eq!(r.param("lang"), Some("ru"));
        assert_eq!(r.param("name"), Some("a b.mp3"));
        assert_eq!(r.header("content-length"), Some("5"));
        assert_eq!(r.header("authorization"), Some("Bearer k"));
        assert_eq!(r.leftover, vec![1, 2]);
    }

    #[test]
    fn extension_is_sanitised() {
        assert_eq!(safe_ext("talk.MP3"), "MP3");
        assert_eq!(safe_ext("evil.mp3/../x"), "x");
        assert_eq!(safe_ext("noext"), "bin");
    }
}
