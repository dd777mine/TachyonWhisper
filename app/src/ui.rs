// [TachyonWhisper] окно приложения: ожидание, расшифровка, готово. Вся логика движка — в engine.rs.
use crate::engine::{self, Event, Notify, Seg, Setup};
use crate::export::{self, Format, Meta};
use crate::hw;
use crate::i18n::{t, Lang, Msg, K, SPEECH};
use crate::settings::Settings;
use eframe::egui;
use egui::{Align, Color32, Layout, RichText};
use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::process::Child;
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const RED: Color32 = Color32::from_rgb(200, 60, 60);

struct Job {
    src: PathBuf,
    rx: Receiver<Event>,
    slot: Arc<Mutex<Option<Child>>>,
    started: Instant,
    stage: K,
    secs: f64,
    pct: Option<u32>,
    first_pct: Option<(Instant, u32)>,
    segs: Vec<Seg>,
}

struct Done {
    src: PathBuf,
    segs: Vec<Seg>,
    secs: f64,
    took: f64,
    saved: Result<Vec<PathBuf>, Msg>,
    view: Format,
    text: String,
    copied_at: Option<Instant>,
    /// результат последнего «Сохранить как»: (сообщение, ошибка?)
    note: Option<(String, bool)>,
}

enum State {
    Idle,
    Running(Job),
    Done(Box<Done>),
    Failed(Msg),
}

/// Действия, выбранные пользователем за кадр; применяются после отрисовки.
enum Act {
    None,
    Stop,
    Again,
    Copy,
    SaveAs,
    Reveal(PathBuf),
    View(Format),
}

pub struct App {
    setup: Result<Setup, Msg>,
    gpu: hw::Shared,
    notify: Notify,
    settings: Settings,
    state: State,
    queue: VecDeque<PathBuf>,
    total: usize,
    used: HashSet<PathBuf>,
    /// служебное: TACHYON_SHOT=<файл.ppm>:<секунды> — сохранить снимок окна и выйти (проверка внешнего вида)
    shot: Option<(PathBuf, f64)>,
    born: Instant,
}

fn shot_env() -> Option<(PathBuf, f64)> {
    let v = std::env::var("TACHYON_SHOT").ok()?;
    let (path, secs) = v.rsplit_once(':')?;
    Some((PathBuf::from(path), secs.parse().ok()?))
}

fn name_of(p: &std::path::Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

fn eta_text(l: Lang, s: u64) -> String {
    match l {
        Lang::Ru => format!("осталось около {s} с"),
        Lang::En => format!("about {s} s left"),
        Lang::Uk => format!("залишилось близько {s} с"),
    }
}

fn file_n_of(l: Lang, i: usize, n: usize) -> String {
    match l {
        Lang::Ru => format!("файл {i} из {n}"),
        Lang::En => format!("file {i} of {n}"),
        Lang::Uk => format!("файл {i} з {n}"),
    }
}

fn speech_label(code: &str, l: Lang) -> String {
    if code == "auto" {
        return t(l, K::Auto).to_string();
    }
    SPEECH
        .iter()
        .find(|(c, _)| *c == code)
        .map(|(_, n)| n.to_string())
        .unwrap_or_else(|| code.to_string())
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, files: Vec<PathBuf>) -> Self {
        cc.egui_ctx.all_styles_mut(|s| {
            s.spacing.item_spacing = egui::vec2(8.0, 8.0);
            s.spacing.button_padding = egui::vec2(14.0, 6.0);
        });
        let ctx = cc.egui_ctx.clone();
        let notify: Notify = Arc::new(move || ctx.request_repaint());
        let gpu = hw::spawn(notify.clone());
        let setup = engine::setup(gpu.lock().unwrap().as_ref());
        let mut app = App {
            setup,
            gpu,
            notify,
            settings: Settings::load(),
            state: State::Idle,
            queue: VecDeque::new(),
            total: 0,
            used: HashSet::new(),
            shot: shot_env(),
            born: Instant::now(),
        };
        app.add_files(files);
        app
    }

    fn lang(&self) -> Lang {
        self.settings.ui_lang
    }

    fn add_files(&mut self, files: Vec<PathBuf>) {
        let files: Vec<PathBuf> = files
            .into_iter()
            .filter(|p| p.is_file())
            .map(|p| std::path::absolute(&p).unwrap_or(p))
            .collect();
        if files.is_empty() {
            return;
        }
        let busy = matches!(self.state, State::Running(_));
        if !busy {
            self.total = 0;
            self.used.clear();
        }
        self.total += files.len();
        self.queue.extend(files);
        if !busy {
            self.start_next();
        }
    }

    fn start_next(&mut self) {
        let Some(src) = self.queue.pop_front() else { return };
        let setup = match &self.setup {
            Ok(s) => s,
            Err(e) => {
                self.state = State::Failed(e.clone());
                return;
            }
        };
        let (tx, rx) = channel();
        let slot = Arc::new(Mutex::new(None));
        engine::run(
            setup,
            src.clone(),
            self.settings.speech.clone(),
            tx,
            slot.clone(),
            self.notify.clone(),
        );
        self.state = State::Running(Job {
            src,
            rx,
            slot,
            started: Instant::now(),
            stage: K::StageAudio,
            secs: 0.0,
            pct: None,
            first_pct: None,
            segs: Vec::new(),
        });
    }

    fn pump(&mut self) {
        let mut finished: Option<Result<(), Msg>> = None;
        if let State::Running(job) = &mut self.state {
            while let Ok(ev) = job.rx.try_recv() {
                match ev {
                    Event::Stage(s) => {
                        if job.pct.is_none() {
                            job.stage = s;
                        }
                    }
                    Event::Duration(d) => job.secs = d,
                    Event::Progress(p) => {
                        job.stage = K::StageDecode;
                        job.pct = Some(p);
                        job.first_pct.get_or_insert((Instant::now(), p));
                    }
                    Event::Seg(s) => job.segs.push(s),
                    Event::Done => finished = Some(Ok(())),
                    Event::Failed(e) => finished = Some(Err(e)),
                }
            }
        }
        let Some(res) = finished else { return };
        let State::Running(job) = std::mem::replace(&mut self.state, State::Idle) else {
            return;
        };
        match res {
            Ok(()) => self.finish(job),
            Err(e) => {
                self.queue.clear();
                self.state = State::Failed(e);
            }
        }
    }

    fn finish(&mut self, job: Job) {
        let meta = Meta {
            language: &self.settings.speech,
            duration: job.secs,
        };
        let saved = if job.segs.is_empty() {
            Err(Msg::NoSpeech)
        } else if self.settings.auto_save {
            let base = export::unique_base(&job.src, &mut self.used);
            export::save_all(&base, &job.segs, &meta, &[Format::Txt, Format::Srt]).map_err(Msg::SaveFailed)
        } else {
            Ok(Vec::new())
        };
        let view = self.settings.format;
        let text = export::render(&job.segs, &meta, view);
        self.state = State::Done(Box::new(Done {
            src: job.src,
            secs: job.secs,
            took: job.started.elapsed().as_secs_f64(),
            segs: job.segs,
            saved,
            view,
            text,
            copied_at: None,
            note: None,
        }));
        if !self.queue.is_empty() {
            self.start_next();
        }
    }

    fn pick_files(&mut self) {
        let title = t(self.lang(), K::PickDialog);
        if let Some(files) = rfd::FileDialog::new().set_title(title).pick_files() {
            self.add_files(files);
        }
    }

    fn header(&mut self, ui: &mut egui::Ui) {
        let l = self.lang();
        ui.horizontal(|ui| {
            ui.label(RichText::new("TachyonWhisper").size(18.0).strong());
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let before = self.settings.ui_lang;
                egui::ComboBox::from_id_salt("ui_lang")
                    .selected_text(before.native_name())
                    .width(110.0)
                    .show_ui(ui, |ui| {
                        for lang in Lang::ALL {
                            ui.selectable_value(&mut self.settings.ui_lang, lang, lang.native_name());
                        }
                    });
                if self.settings.ui_lang != before {
                    self.settings.save();
                }
                let (color, text) = match &self.setup {
                    Err(_) => (RED, t(l, K::NeedSetup).to_string()),
                    Ok(s) => {
                        let busy = matches!(self.state, State::Running(_));
                        let c = if busy {
                            Color32::from_rgb(220, 150, 30)
                        } else {
                            Color32::from_rgb(40, 160, 90)
                        };
                        let note = if s.mode.verified {
                            String::new()
                        } else {
                            format!(" ({})", t(l, K::Unverified))
                        };
                        (c, format!("{}{}", t(l, s.mode.title), note))
                    }
                };
                ui.label(RichText::new(text).small().weak());
                let (dot, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter().circle_filled(dot.center(), 4.0, color);
            });
        });
    }

    fn hardware(&self, ui: &mut egui::Ui) {
        let l = self.lang();
        let g = self.gpu.lock().unwrap().clone();
        let (gb, ghz, w, c) = match l {
            Lang::Ru => ("ГБ", "ГГц", "Вт", "°C"),
            Lang::En => ("GB", "GHz", "W", "°C"),
            Lang::Uk => ("ГБ", "ГГц", "Вт", "°C"),
        };
        ui.horizontal_wrapped(|ui| match g {
            Some(g) => {
                ui.label(RichText::new(&g.name).small().weak());
                ui.label(RichText::new(format!("{} {}%", t(l, K::GpuLoad), g.util)).small());
                if g.vram_total_mb > 0 {
                    let used = g.vram_used_mb as f32 / 1024.0;
                    ui.label(
                        RichText::new(format!(
                            "{} {used:.1} / {:.0} {gb}",
                            t(l, K::GpuMemory),
                            g.vram_total_mb as f32 / 1024.0
                        ))
                        .small(),
                    );
                }
                if g.temp_c > 0 {
                    ui.label(RichText::new(format!("{} {c}", g.temp_c)).small());
                }
                if g.power_w > 0 {
                    ui.label(RichText::new(format!("{} {w}", g.power_w)).small());
                }
                if g.clock_mhz > 0 {
                    ui.label(RichText::new(format!("{:.2} {ghz}", g.clock_mhz as f32 / 1000.0)).small());
                }
            }
            None => {
                ui.label(RichText::new(t(l, K::NoGpu)).small().weak());
            }
        });
    }

    fn drop_zone(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let l = self.lang();
        let hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());
        let size = egui::vec2(ui.available_width(), (ui.available_height() - 90.0).max(120.0));
        let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
        let stroke = if hovering || resp.hovered() {
            Color32::from_rgb(60, 120, 220)
        } else {
            ui.visuals().widgets.noninteractive.bg_stroke.color
        };
        ui.painter()
            .rect_stroke(rect, 8.0, egui::Stroke::new(1.5, stroke), egui::StrokeKind::Inside);
        let c = rect.center();
        ui.painter().text(
            c - egui::vec2(0.0, 10.0),
            egui::Align2::CENTER_CENTER,
            t(l, K::DropTitle),
            egui::FontId::proportional(16.0),
            ui.visuals().strong_text_color(),
        );
        ui.painter().text(
            c + egui::vec2(0.0, 14.0),
            egui::Align2::CENTER_CENTER,
            t(l, K::DropHint),
            egui::FontId::proportional(13.0),
            ui.visuals().weak_text_color(),
        );
        if resp.clicked() {
            self.pick_files();
        }
    }

    fn speech_picker(&mut self, ui: &mut egui::Ui) {
        let l = self.lang();
        ui.label(RichText::new(t(l, K::SpeechLang)).small().weak());
        let before = self.settings.speech.clone();
        egui::ComboBox::from_id_salt("speech")
            .selected_text(speech_label(&before, l))
            .height(320.0)
            .show_ui(ui, |ui| {
                for (code, _) in SPEECH {
                    ui.selectable_value(&mut self.settings.speech, code.to_string(), speech_label(code, l));
                }
            });
        if self.settings.speech != before {
            self.settings.save();
        }
    }

    fn autosave_box(&mut self, ui: &mut egui::Ui) {
        let before = self.settings.auto_save;
        let label = t(self.lang(), K::AutoSave);
        ui.checkbox(&mut self.settings.auto_save, label);
        if self.settings.auto_save != before {
            self.settings.save();
        }
    }

    fn running_view(&self, ui: &mut egui::Ui, job: &Job) -> Act {
        let l = self.lang();
        ui.horizontal(|ui| {
            ui.label(RichText::new(name_of(&job.src)).strong());
            if self.total > 1 {
                ui.label(
                    RichText::new(file_n_of(l, self.total - self.queue.len(), self.total))
                        .small()
                        .weak(),
                );
            }
        });
        let frac = job.pct.map(|p| p as f32 / 100.0);
        let bar = match frac {
            Some(f) => egui::ProgressBar::new(f).text(format!("{}%", job.pct.unwrap_or(0))),
            None => egui::ProgressBar::new(0.0).animate(true).text(t(l, job.stage)),
        };
        ui.add(bar);
        let mut info = vec![t(l, job.stage).to_string()];
        if job.secs > 0.0 {
            let done = frac.map_or(0.0, |f| f as f64 * job.secs);
            info.push(format!("{} / {}", export::clock(done), export::clock(job.secs)));
        }
        if let Some((t0, p0)) = job.first_pct {
            if let Some(p) = job.pct.filter(|p| *p > p0 + 4) {
                let rate = t0.elapsed().as_secs_f64() / (p - p0) as f64;
                info.push(eta_text(l, (rate * (100 - p) as f64).ceil() as u64));
            }
        }
        ui.label(RichText::new(info.join(" · ")).small().weak());
        let h = (ui.available_height() - 44.0).max(60.0);
        ui.allocate_ui(egui::vec2(ui.available_width(), h), |ui| {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                let row_h = ui.text_style_height(&egui::TextStyle::Body) + 4.0;
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .stick_to_bottom(true)
                    .show_rows(ui, row_h, job.segs.len(), |ui, range| {
                        for s in &job.segs[range] {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(export::clock(s.start)).monospace().small().weak());
                                ui.add(egui::Label::new(s.text.as_str()).truncate());
                            });
                        }
                    });
            });
        });
        if ui.button(t(l, K::Stop)).clicked() {
            Act::Stop
        } else {
            Act::None
        }
    }

    fn done_view(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) -> Act {
        let l = self.lang();
        let State::Done(d) = &self.state else { return Act::None };
        let mut act = Act::None;
        ui.label(RichText::new(format!("{}: {} {}", name_of(&d.src), t(l, K::DoneIn), export::clock(d.took))).strong());
        match &d.saved {
            Ok(paths) if !paths.is_empty() => {
                let names: Vec<String> = paths.iter().map(|p| name_of(p)).collect();
                ui.label(
                    RichText::new(format!("{}: {}", t(l, K::SavedNextTo), names.join(", ")))
                        .small()
                        .weak(),
                );
            }
            Err(m) => {
                ui.label(RichText::new(m.text(l)).small().color(RED));
            }
            _ => {}
        }
        if let Some((msg, is_err)) = &d.note {
            let r = RichText::new(msg.as_str()).small();
            ui.label(if *is_err { r.color(RED) } else { r.weak() });
        }
        ui.horizontal(|ui| {
            let copied = d.copied_at.is_some_and(|t0| t0.elapsed() < Duration::from_secs(2));
            let copy_label = if copied { t(l, K::Copied) } else { t(l, K::Copy) };
            if ui.button(copy_label).clicked() {
                act = Act::Copy;
            }
            if ui.button(t(l, K::SaveAs)).clicked() {
                act = Act::SaveAs;
            }
            if let Ok(paths) = &d.saved {
                if let Some(p) = paths.first() {
                    if ui.button(t(l, K::ShowInFolder)).clicked() {
                        act = Act::Reveal(p.clone());
                    }
                }
            }
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new(t(l, K::Format)).small().weak());
            let mut view = d.view;
            egui::ComboBox::from_id_salt("format")
                .selected_text(t(l, d.view.label()))
                .width(260.0)
                .show_ui(ui, |ui| {
                    for f in Format::ALL {
                        ui.selectable_value(&mut view, f, t(l, f.label()));
                    }
                });
            if view != d.view {
                act = Act::View(view);
            }
        });
        let h = (ui.available_height() - 44.0).max(60.0);
        ui.allocate_ui(egui::vec2(ui.available_width(), h), |ui| {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                let lines: Vec<&str> = d.text.lines().collect();
                if lines.len() <= 600 {
                    // короткий текст: перенос строк и выделение мышью
                    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                        ui.add(egui::Label::new(d.text.as_str()).wrap().selectable(true));
                    });
                } else {
                    // длинный текст (часы записи): рисуем только видимые строки
                    let row_h = ui.text_style_height(&egui::TextStyle::Body) + 4.0;
                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show_rows(ui, row_h, lines.len(), |ui, range| {
                            for line in &lines[range] {
                                ui.add(egui::Label::new(*line).truncate());
                            }
                        });
                }
            });
        });
        ui.horizontal(|ui| {
            if ui.button(t(l, K::AnotherFile)).clicked() {
                act = Act::Again;
            }
            self.speech_picker_ro(ui, ctx);
        });
        act
    }

    /// Выбор языка речи рядом с кнопкой «Ещё файл» (общая функция, но без заимствования `self.state`).
    fn speech_picker_ro(&self, ui: &mut egui::Ui, _ctx: &egui::Context) {
        let l = self.lang();
        ui.label(RichText::new(t(l, K::SpeechLang)).small().weak());
        ui.label(RichText::new(speech_label(&self.settings.speech, l)).small());
    }

    fn apply(&mut self, act: Act) {
        let l = self.lang();
        match act {
            Act::None => {}
            Act::Stop => {
                if let State::Running(job) = &self.state {
                    engine::stop(&job.slot);
                }
                self.queue.clear();
                self.state = State::Idle;
            }
            Act::Again => {
                self.state = State::Idle;
                self.pick_files();
            }
            Act::Reveal(p) => engine::open_folder(&p),
            Act::View(f) => {
                self.settings.format = f;
                self.settings.save();
                let lang = self.settings.speech.clone();
                if let State::Done(d) = &mut self.state {
                    d.view = f;
                    d.text = export::render(
                        &d.segs,
                        &Meta {
                            language: &lang,
                            duration: d.secs,
                        },
                        f,
                    );
                }
            }
            Act::Copy => {
                if let State::Done(d) = &mut self.state {
                    d.copied_at = Some(Instant::now());
                    // текст копируется через системный буфер обмена в конце кадра (см. ui)
                }
            }
            Act::SaveAs => {
                let lang = self.settings.speech.clone();
                if let State::Done(d) = &mut self.state {
                    let stem = d
                        .src
                        .file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "transcript".into());
                    let picked = rfd::FileDialog::new()
                        .set_title(t(l, K::SaveDialog))
                        .set_file_name(format!("{stem}.{}", d.view.ext()))
                        .add_filter("text", &[d.view.ext().rsplit('.').next().unwrap_or("txt")])
                        .set_directory(d.src.parent().unwrap_or(std::path::Path::new(".")))
                        .save_file();
                    if let Some(path) = picked {
                        let body = export::render(
                            &d.segs,
                            &Meta {
                                language: &lang,
                                duration: d.secs,
                            },
                            d.view,
                        );
                        d.note = Some(match std::fs::write(&path, body) {
                            Ok(()) => (format!("{}: {}", t(l, K::Saved), path.display()), false),
                            Err(e) => (Msg::SaveFailed(e.to_string()).text(l), true),
                        });
                    }
                }
            }
        }
    }
}

impl eframe::App for App {
    /// Закрытие окна во время расшифровки не должно оставлять движок работать в фоне и занимать видеокарту.
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        if let State::Running(job) = &self.state {
            engine::stop(&job.slot);
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.pump();
        if let Some((path, secs)) = self.shot.clone() {
            if self.born.elapsed().as_secs_f64() >= secs {
                self.shot = None;
                let ctx2 = ctx.clone();
                ctx.request_screenshot(move |img| {
                    let [w, h] = img.resolution();
                    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
                    for px in img.as_raw().chunks(4) {
                        out.extend_from_slice(&px[..3]);
                    }
                    let _ = std::fs::write(&path, out);
                    ctx2.send_viewport_cmd(egui::ViewportCommand::Close);
                });
            }
            ctx.request_repaint_after(Duration::from_millis(200));
        }
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        self.add_files(dropped);
        if matches!(self.state, State::Running(_)) {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
        if let State::Done(d) = &self.state {
            if d.copied_at.is_some_and(|t0| t0.elapsed() < Duration::from_secs(2)) {
                ctx.request_repaint_after(Duration::from_millis(300));
            }
        }

        egui::Panel::top("top").show(ui, |ui| {
            ui.add_space(4.0);
            self.header(ui);
            ui.add_space(4.0);
        });
        egui::Panel::bottom("hw").show(ui, |ui| {
            ui.add_space(2.0);
            self.hardware(ui);
            ui.add_space(2.0);
        });
        let mut act = Act::None;
        egui::CentralPanel::default().show(ui, |ui| {
            let l = self.lang();
            if let Err(m) = &self.setup {
                ui.add_space(20.0);
                ui.label(RichText::new(t(l, K::NeedSetup)).strong());
                ui.label(m.text(l));
                return;
            }
            match &self.state {
                State::Idle => {
                    self.drop_zone(ui, &ctx);
                    ui.horizontal(|ui| self.speech_picker(ui));
                    self.autosave_box(ui);
                }
                State::Failed(m) => {
                    ui.label(RichText::new(t(l, K::Failed)).strong().color(RED));
                    ui.label(m.text(l));
                    if ui.button(t(l, K::PickOther)).clicked() {
                        act = Act::Again;
                    }
                }
                State::Running(job) => act = self.running_view(ui, job),
                State::Done(_) => act = self.done_view(ui, &ctx),
            }
        });
        if matches!(act, Act::Copy) {
            if let State::Done(d) = &self.state {
                ctx.copy_text(d.text.clone());
            }
        }
        self.apply(act);
    }
}
