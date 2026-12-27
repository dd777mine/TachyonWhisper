// [TachyonWhisper] подготовка звука: WAV 16 кГц моно PCM16 берётся как есть, всё остальное переводит ffmpeg.
use crate::i18n::Msg;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;

pub struct Prepared {
    pub wav: PathBuf,
    pub secs: f64,
    pub temp: bool,
}

/// Длительность WAV 16 кГц моно PCM16 или `None`, если формат другой.
fn wav16_secs(p: &Path) -> Option<f64> {
    let mut f = File::open(p).ok()?;
    let mut head = [0u8; 12];
    f.read_exact(&mut head).ok()?;
    if &head[0..4] != b"RIFF" || &head[8..12] != b"WAVE" {
        return None;
    }
    let mut ok = false;
    loop {
        let mut ch = [0u8; 8];
        f.read_exact(&mut ch).ok()?;
        let size = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]) as u64;
        if &ch[0..4] == b"fmt " {
            let mut fmt = vec![0u8; size.min(64) as usize];
            f.read_exact(&mut fmt).ok()?;
            let tag = u16::from_le_bytes([fmt[0], fmt[1]]);
            let chans = u16::from_le_bytes([fmt[2], fmt[3]]);
            let rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
            let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
            ok = tag == 1 && chans == 1 && rate == 16000 && bits == 16;
            f.seek(SeekFrom::Current(size as i64 - fmt.len() as i64 + (size & 1) as i64)).ok()?;
        } else if &ch[0..4] == b"data" {
            return if ok { Some(size as f64 / 32000.0) } else { None };
        } else {
            f.seek(SeekFrom::Current((size + (size & 1)) as i64)).ok()?;
        }
    }
}

pub fn prepare(src: &Path) -> Result<Prepared, Msg> {
    if let Some(secs) = wav16_secs(src) {
        return Ok(Prepared {
            wav: src.to_path_buf(),
            secs,
            temp: false,
        });
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = std::env::temp_dir().join(format!("tachyon_{}_{}.wav", std::process::id(), stamp));
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-nostdin", "-loglevel", "error", "-y", "-i"])
        .arg(src)
        .args(["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"])
        .arg(&tmp);
    crate::engine::hide_window(&mut cmd);
    let out = cmd.output().map_err(|_| Msg::NeedFfmpeg)?;
    if !out.status.success() {
        let _ = std::fs::remove_file(&tmp);
        let tail: Vec<String> = String::from_utf8_lossy(&out.stderr)
            .lines()
            .rev()
            .take(2)
            .map(|l| l.trim().to_string())
            .collect();
        return Err(Msg::FfmpegFailed(tail.into_iter().rev().collect::<Vec<_>>().join(" ")));
    }
    let size = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
    Ok(Prepared {
        wav: tmp,
        secs: size.saturating_sub(44) as f64 / 32000.0,
        temp: true,
    })
}
