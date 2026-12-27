// [TachyonWhisper] показатели видеокарты: NVIDIA — через nvidia-smi, AMD на Linux — через sysfs драйвера amdgpu.
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Clone, Debug, Default)]
pub struct Gpu {
    pub name: String,
    /// compute capability NVIDIA («7.5» — Turing); у AMD — «amd»
    pub cc: String,
    pub util: u32,
    pub vram_used_mb: u32,
    pub vram_total_mb: u32,
    pub temp_c: u32,
    pub power_w: u32,
    pub clock_mhz: u32,
}

pub type Shared = Arc<Mutex<Option<Gpu>>>;

fn num(s: &str) -> u32 {
    s.trim().parse::<f32>().map(|v| v.round() as u32).unwrap_or(0)
}

fn nvidia() -> Option<Gpu> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,compute_cap,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm",
        "--format=csv,noheader,nounits",
    ]);
    crate::engine::hide_window(&mut cmd);
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let line = text.lines().next()?;
    let f: Vec<&str> = line.split(',').map(str::trim).collect();
    if f.len() < 8 {
        return None;
    }
    Some(Gpu {
        name: f[0].to_string(),
        cc: f[1].to_string(),
        util: num(f[2]),
        vram_used_mb: num(f[3]),
        vram_total_mb: num(f[4]),
        temp_c: num(f[5]),
        power_w: num(f[6]),
        clock_mhz: num(f[7]),
    })
}

#[cfg(target_os = "linux")]
fn amd() -> Option<Gpu> {
    use std::fs;
    let read = |p: &std::path::Path| fs::read_to_string(p).ok().map(|s| s.trim().to_string());
    for entry in fs::read_dir("/sys/class/drm").ok()?.flatten() {
        let dev = entry.path().join("device");
        if read(&dev.join("vendor")).as_deref() != Some("0x1002") || !dev.join("gpu_busy_percent").exists() {
            continue;
        }
        let mut g = Gpu {
            name: "AMD GPU".into(),
            cc: "amd".into(),
            ..Default::default()
        };
        g.util = num(&read(&dev.join("gpu_busy_percent")).unwrap_or_default());
        g.vram_used_mb = (read(&dev.join("mem_info_vram_used"))
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0)
            / 1048576) as u32;
        g.vram_total_mb = (read(&dev.join("mem_info_vram_total"))
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0)
            / 1048576) as u32;
        // у встроенной графики (APU) своей видеопамяти мало, а работает она через системную (GTT): показываем её
        if g.vram_total_mb < 2048 {
            let gtt_total = read(&dev.join("mem_info_gtt_total"))
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0)
                / 1048576;
            if gtt_total > 0 {
                g.vram_total_mb = gtt_total as u32;
                g.vram_used_mb = (read(&dev.join("mem_info_gtt_used"))
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0)
                    / 1048576) as u32;
            }
        }
        if let Some(h) = fs::read_dir(dev.join("hwmon")).ok().and_then(|mut d| d.next()).and_then(|e| e.ok()) {
            g.temp_c = read(&h.path().join("temp1_input")).map(|s| num(&s) / 1000).unwrap_or(0);
            g.power_w = read(&h.path().join("power1_average"))
                .or_else(|| read(&h.path().join("power1_input")))
                .map(|s| num(&s) / 1_000_000)
                .unwrap_or(0);
        }
        return Some(g);
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn amd() -> Option<Gpu> {
    None
}

/// Один опрос: NVIDIA, затем AMD; `None` — видеокарта не найдена.
pub fn query() -> Option<Gpu> {
    // TACHYON_NO_GPU=1 — принудительно режим процессора (для проверки и для машин, где видеокарта мешает)
    if std::env::var_os("TACHYON_NO_GPU").is_some_and(|v| v != "0") {
        return None;
    }
    nvidia().or_else(amd)
}

/// Фоновое обновление раз в секунду.
pub fn spawn(notify: crate::engine::Notify) -> Shared {
    let shared: Shared = Arc::new(Mutex::new(query()));
    let s2 = shared.clone();
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_secs(1));
        *s2.lock().unwrap() = query();
        notify();
    });
    shared
}
