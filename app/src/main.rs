// [TachyonWhisper] точка входа: окно (без аргументов или с файлами), `run` без окна, `serve` — локальный API.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

use eframe::egui;

mod api;
mod audio;
mod cli;
mod engine;
mod export;
mod hw;
mod i18n;
mod json;
mod modes;
mod server_backend;
mod settings;
mod ui;

fn main() {
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    let cmd = match cli::parse(args) {
        Ok(c) => c,
        Err(e) => {
            cli::attach_console();
            eprintln!("error: {e}\n\n{}", cli::HELP);
            std::process::exit(2);
        }
    };
    let code = match cmd {
        cli::Command::Help => {
            cli::attach_console();
            print!("{}", cli::HELP);
            0
        }
        cli::Command::Version => {
            cli::attach_console();
            println!("tachyon {}", cli::VERSION);
            0
        }
        cli::Command::Info => {
            cli::attach_console();
            cli::info()
        }
        cli::Command::Run(o) => {
            cli::attach_console();
            cli::run(o)
        }
        cli::Command::Serve(o) => {
            cli::attach_console();
            api::serve(o)
        }
        cli::Command::Gui(files) => gui(files),
    };
    std::process::exit(code);
}

fn gui(files: Vec<std::path::PathBuf>) -> i32 {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("TachyonWhisper")
            .with_inner_size([640.0, 580.0])
            .with_min_inner_size([480.0, 440.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    match eframe::run_native("TachyonWhisper", options, Box::new(move |cc| Ok(Box::new(ui::App::new(cc, files))))) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}
