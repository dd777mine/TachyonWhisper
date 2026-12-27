// [TachyonWhisper] расшифровка через whisper-server: так работает ускоренный движок AMD Vega (`whisper-server-vega`).
// Окно запускает сервер на свободном локальном порту, шлёт один файл на /inference и разбирает verbose_json.
use crate::engine::Seg;
use crate::json;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

/// Свободный порт на localhost (узнаём у системы и отпускаем).
pub fn free_port() -> Option<u16> {
    TcpListener::bind(("127.0.0.1", 0)).ok()?.local_addr().ok().map(|a| a.port())
}

/// Ждёт, пока сервер начнёт принимать соединения.
pub fn wait_ready(port: u16, limit: Duration, alive: impl Fn() -> bool) -> bool {
    let t0 = Instant::now();
    while t0.elapsed() < limit {
        if !alive() {
            return false;
        }
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    false
}

fn multipart(boundary: &str, wav: &[u8], lang: &str) -> Vec<u8> {
    let mut b = Vec::with_capacity(wav.len() + 1024);
    let mut field = |name: &str, value: &str| {
        b.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").as_bytes());
    };
    field("response_format", "verbose_json");
    field("temperature", "0");
    field("language", lang);
    b.extend_from_slice(
        format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n")
            .as_bytes(),
    );
    b.extend_from_slice(wav);
    b.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    b
}

fn dechunk(mut body: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let pos = body.windows(2).position(|w| w == b"\r\n")?;
        let size = usize::from_str_radix(std::str::from_utf8(&body[..pos]).ok()?.split(';').next()?.trim(), 16).ok()?;
        body = &body[pos + 2..];
        if size == 0 {
            return Some(out);
        }
        out.extend_from_slice(body.get(..size)?);
        body = body.get(size + 2..)?;
    }
}

/// Отправляет WAV на сервер и возвращает сегменты. Блокирует поток до готовности ответа.
pub fn transcribe(port: u16, wav: &[u8], lang: &str) -> Result<Vec<Seg>, String> {
    let boundary = "----tachyon7d1f3b";
    let body = multipart(boundary, wav, lang);
    let mut s = TcpStream::connect(("127.0.0.1", port)).map_err(|e| e.to_string())?;
    s.set_read_timeout(Some(Duration::from_secs(4 * 3600))).ok();
    let head = format!(
        "POST /inference HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    s.write_all(head.as_bytes())
        .and_then(|_| s.write_all(&body))
        .map_err(|e| e.to_string())?;
    let mut resp = Vec::new();
    s.read_to_end(&mut resp).map_err(|e| e.to_string())?;
    let cut = resp.windows(4).position(|w| w == b"\r\n\r\n").ok_or("пустой ответ сервера")?;
    let head = String::from_utf8_lossy(&resp[..cut]).to_lowercase();
    let status_ok = head.lines().next().is_some_and(|l| l.contains(" 200"));
    let raw = &resp[cut + 4..];
    let payload = if head.contains("transfer-encoding: chunked") {
        dechunk(raw).ok_or("неполный ответ сервера")?
    } else {
        raw.to_vec()
    };
    let text = String::from_utf8_lossy(&payload);
    if !status_ok {
        return Err(text.chars().take(300).collect());
    }
    parse_segments(&text)
}

pub fn parse_segments(text: &str) -> Result<Vec<Seg>, String> {
    let j = json::parse(text).ok_or("сервер вернул не JSON")?;
    if let Some(e) = j.get("error").and_then(|e| e.as_str()) {
        return Err(e.to_string());
    }
    let segs = j.get("segments").and_then(|s| s.as_arr()).ok_or("в ответе нет сегментов")?;
    Ok(segs
        .iter()
        .filter_map(|s| {
            Some(Seg {
                start: s.get("start")?.as_f64()?,
                end: s.get("end")?.as_f64()?,
                text: s.get("text")?.as_str()?.trim().to_string(),
            })
        })
        .collect())
}

/// Самый длинный кусок, который отправляется серверу Vega за один запрос. Сервер выделяет в видеопамяти буфер под весь файл:
/// 3,3 часа (761 МБ) дают `HIP out of memory`, час проходит. 50 минут — с запасом.
pub const MAX_CHUNK_SECS: usize = 3000;
const RATE: usize = 16000;

pub struct Chunk {
    /// начало куска в исходной записи, секунды
    pub offset: f64,
    pub wav: Vec<u8>,
}

fn data_range(wav: &[u8]) -> Option<(usize, usize)> {
    let mut i = 12;
    while i + 8 <= wav.len() {
        let size = u32::from_le_bytes(wav[i + 4..i + 8].try_into().ok()?) as usize;
        if &wav[i..i + 4] == b"data" {
            let start = i + 8;
            return Some((start, start.saturating_add(size).min(wav.len())));
        }
        i = i.saturating_add(8 + size + (size & 1));
    }
    None
}

fn wav_from(samples: &[i16]) -> Vec<u8> {
    let bytes = samples.len() * 2;
    let mut w = Vec::with_capacity(44 + bytes);
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&((36 + bytes) as u32).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes()); // PCM
    w.extend_from_slice(&1u16.to_le_bytes()); // моно
    w.extend_from_slice(&(RATE as u32).to_le_bytes());
    w.extend_from_slice(&(RATE as u32 * 2).to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&(bytes as u32).to_le_bytes());
    for s in samples {
        w.extend_from_slice(&s.to_le_bytes());
    }
    w
}

/// Режет длинную запись (WAV 16 кГц моно PCM16) на куски не длиннее `max_secs`; границу ищет в самой тихой
/// полусекунде за последние 20 секунд перед пределом, чтобы не рвать слова. Короткая запись — `None`.
pub fn split_wav(wav: &[u8], max_secs: usize) -> Option<Vec<Chunk>> {
    let (start, end) = data_range(wav)?;
    let samples: Vec<i16> = wav[start..end]
        .windows(2)
        .step_by(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]))
        .collect();
    let max = max_secs * RATE;
    if samples.len() <= max {
        return None;
    }
    let (win, step, back) = (RATE / 2, RATE / 10, 20 * RATE);
    let mut out = Vec::new();
    let mut pos = 0;
    while samples.len() - pos > max {
        let target = pos + max;
        let mut best = (u64::MAX, target);
        let mut at = target - back.min(max / 2);
        while at + win <= target {
            let e: u64 = samples[at..at + win].iter().map(|v| v.unsigned_abs() as u64).sum();
            if e < best.0 {
                best = (e, at + win / 2);
            }
            at += step;
        }
        out.push(Chunk {
            offset: pos as f64 / RATE as f64,
            wav: wav_from(&samples[pos..best.1]),
        });
        pos = best.1;
    }
    out.push(Chunk {
        offset: pos as f64 / RATE as f64,
        wav: wav_from(&samples[pos..]),
    });
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_from_verbose_json() {
        let s = parse_segments(r#"{"segments":[{"start":0.5,"end":2.0,"text":" Привет"},{"start":2.0,"end":3.0,"text":" мир"}]}"#).unwrap();
        assert_eq!(s.len(), 2);
        assert_eq!(s[0].text, "Привет");
        assert!((s[1].start - 2.0).abs() < 1e-9);
        assert!(parse_segments(r#"{"error":"busy"}"#).unwrap_err().contains("busy"));
        assert!(parse_segments("<html>").is_err());
    }

    #[test]
    fn chunked_body() {
        assert_eq!(dechunk(b"4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n").unwrap(), b"Wikipedia");
    }

    #[test]
    fn multipart_has_all_parts() {
        let m = String::from_utf8(multipart("B", b"RIFF", "ru")).unwrap();
        for part in [
            "name=\"response_format\"",
            "name=\"language\"\r\n\r\nru",
            "name=\"file\"",
            "RIFF",
            "--B--",
        ] {
            assert!(m.contains(part), "{part}");
        }
    }

    /// Живая проверка против запущенного whisper-server: TACHYON_TEST_PORT и TACHYON_TEST_WAV.
    /// `cargo test -- --ignored`
    #[test]
    #[ignore]
    fn live_server() {
        let port: u16 = std::env::var("TACHYON_TEST_PORT").unwrap().parse().unwrap();
        let wav = std::fs::read(std::env::var("TACHYON_TEST_WAV").unwrap()).unwrap();
        let segs = transcribe(port, &wav, "auto").unwrap();
        assert!(!segs.is_empty());
        println!("{segs:?}");
    }

    #[test]
    fn short_file_is_not_split() {
        assert!(split_wav(&wav_from(&vec![1i16; RATE * 10]), 60).is_none());
    }

    #[test]
    fn long_file_is_cut_in_the_quiet_place() {
        // 150 с шума, тишина в районе 55-56 с; предел куска 60 с
        let mut v = vec![5000i16; RATE * 150];
        for s in v.iter_mut().skip(RATE * 55).take(RATE) {
            *s = 0;
        }
        let chunks = split_wav(&wav_from(&v), 60).unwrap();
        assert_eq!(chunks.len(), 3);
        assert!((chunks[1].offset - 55.5).abs() < 0.6, "граница {}", chunks[1].offset);
        let total: usize = chunks.iter().map(|c| (c.wav.len() - 44) / 2).sum();
        assert_eq!(total, v.len());
        assert!(chunks.iter().all(|c| (c.wav.len() - 44) / 2 <= 60 * RATE));
    }
}
