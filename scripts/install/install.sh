#!/usr/bin/env bash
# [TachyonWhisper] Установка на Linux одной командой: проверяет железо и нужные пакеты, собирает движок и окно.
#   ./scripts/install/install.sh            проверить, предложить недостающее, собрать
#   ./scripts/install/install.sh --check    только проверить, ничего не ставить и не собирать
#   ./scripts/install/install.sh --yes      на все вопросы отвечать «да»
set -euo pipefail

CHECK=0; YES=0; SKIP_ENGINE=0; SKIP_APP=0
for a in "$@"; do
  case "$a" in
    --check) CHECK=1 ;; --yes) YES=1 ;; --skip-engine) SKIP_ENGINE=1 ;; --skip-app) SKIP_APP=1 ;;
    -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
    *) echo "неизвестный параметр: $a" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
G=$'\e[32m'; Y=$'\e[33m'; R=$'\e[31m'; C=$'\e[36m'; N=$'\e[0m'
ok()   { echo "  ${G}[ок]${N}  $1"; }
miss() { echo "  ${Y}[нет]${N} $1"; }
ask()  { [ "$YES" = 1 ] && return 0; read -r -p "$1 [y/N] " r; [[ "$r" =~ ^[yYдД] ]]; }
have() { command -v "$1" >/dev/null 2>&1; }

# --- видеокарта -> режим ----------------------------------------------------------------------
GPU=""; CC=""; AMD=0
if have nvidia-smi; then
  line="$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null | head -1 || true)"
  GPU="${line%%,*}"; CC="$(echo "${line##*,}" | tr -d ' ')"
fi
for d in /sys/class/drm/card*/device; do
  [ "$(cat "$d/vendor" 2>/dev/null)" = "0x1002" ] && AMD=1
done
# быстрый режим: Turing (проверен), Ampere и Ada (не проверены)
TURING=0; case "$CC" in 7.5|8.*) TURING=1 ;; esac

echo "${C}=== TachyonWhisper: установка ===${N}"
if [ "$TURING" = 1 ]; then
  echo "${G}Видеокарта: $GPU (compute $CC) -> быстрый режим, нужна сборка с CUDA${N}"
  [ "$CC" = "7.5" ] || echo "${Y}  На этой видеокарте быстрый режим не проверялся, но должен работать.${N}"
elif [ -n "$GPU" ]; then
  echo "${Y}Видеокарта: $GPU (compute $CC). Быстрый режим только для RTX 20xx, 30xx и 40xx: соберу движок для процессора.${N}"
elif [ "$AMD" = 1 ]; then
  echo "${G}Видеокарта AMD -> ускоренный движок Vega 8 (ROCm): окно запускает whisper-server-vega.${N}"
  echo "${Y}Он собирается отдельно: architectures/vega/build_server_rocm.sh (нужен docker, образ rocm/dev-ubuntu-24.04:6.3.4). Нужны файлы vega_enc_v2.bin и vega_dec.bin в models/ или ~/vega-lab, и Whisper-Turbo-W4P.bin из Releases.${N}"
else
  echo "${Y}Видеокарта не найдена -> движок для процессора.${N}"
fi

# --- пакеты ----------------------------------------------------------------------------------
. /etc/os-release 2>/dev/null || true
case "${ID_LIKE:-${ID:-}}" in
  *debian*|*ubuntu*) PM="sudo apt-get install -y"; PKG_BUILD="build-essential cmake ninja-build pkg-config"; PKG_WIN="libxkbcommon-dev libwayland-dev libgtk-3-dev libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev"; PKG_FF="ffmpeg" ;;
  *fedora*|*rhel*)   PM="sudo dnf install -y"; PKG_BUILD="gcc-c++ make cmake ninja-build pkgconf"; PKG_WIN="libxkbcommon-devel wayland-devel gtk3-devel"; PKG_FF="ffmpeg-free" ;;
  *arch*)            PM="sudo pacman -S --needed"; PKG_BUILD="base-devel cmake ninja"; PKG_WIN="libxkbcommon wayland gtk3"; PKG_FF="ffmpeg" ;;
  *)                 PM=""; PKG_BUILD="g++, make, cmake, ninja"; PKG_WIN="libxkbcommon, wayland, gtk3 (разработческие файлы)"; PKG_FF="ffmpeg" ;;
esac

PKGS=()
if have g++ && have cmake && have ninja; then ok "компилятор, CMake, Ninja"; else miss "компилятор, CMake, Ninja"; PKGS+=($PKG_BUILD); fi
if have ffmpeg; then ok "ffmpeg"; else miss "ffmpeg (для mp3, mp4 и т. п.; WAV 16 кГц без него)"; PKGS+=($PKG_FF); fi
if [ "$SKIP_APP" = 0 ]; then
  if have cargo; then ok "Rust"; else miss "Rust (ставится через https://rustup.rs)"; fi
  if have pkg-config && pkg-config --exists xkbcommon gtk+-3.0 2>/dev/null; then ok "библиотеки окна"; else miss "библиотеки окна (xkbcommon, gtk3)"; PKGS+=($PKG_WIN); fi
fi
if [ "$TURING" = 1 ]; then
  if have nvcc; then ok "CUDA Toolkit"; else miss "CUDA Toolkit (nvcc): https://developer.nvidia.com/cuda-downloads"; fi
fi

MODELS="$ROOT/models"
# модели ищем там же, где и окно: TACHYON_MODELS, models в проекте, ~/whisper
find_model() { for d in "${TACHYON_MODELS:-}" "$MODELS" "$HOME/whisper"; do [ -n "$d" ] && [ -f "$d/$1" ] && return 0; done; return 1; }
HAVE_FAST=0; find_model Whisper-Turbo-W4P.bin && find_model Whisper-Turbo-W4A4-QAT.bin && find_model Whisper-Turbo-WDEC.wd4 && HAVE_FAST=1
HAVE_STOCK=0; { find_model ggml-large-v3-turbo-q5_0.bin || find_model ggml-large-v3-turbo-q8_0.bin || find_model ggml-large-v3-turbo.bin; } && HAVE_STOCK=1
HAVE_VAD=0; find_model ggml-silero-v5.1.2.bin && HAVE_VAD=1
if [ "$TURING" = 1 ]; then
  [ "$HAVE_FAST" = 1 ] && ok "модель и веса быстрого режима" || miss "файлы быстрого режима в models/ (4 файла со страницы Releases, см. README)"
else
  [ "$HAVE_STOCK" = 1 ] && ok "обычная модель Whisper" || miss "обычная модель ggml-large-v3-turbo-q5_0.bin (574 МБ), предложу скачать"
fi
[ "$HAVE_VAD" = 1 ] || miss "ggml-silero-v5.1.2.bin (детектор речи, 0,9 МБ)"

if [ "$CHECK" = 1 ]; then echo; echo "${C}Проверка закончена, ничего не изменено.${N}"; exit 0; fi

# --- установка недостающего -------------------------------------------------------------------
if [ "${#PKGS[@]}" -gt 0 ]; then
  echo; echo "${C}Недостающие пакеты:${N} ${PKGS[*]}"
  if [ -z "$PM" ]; then echo "${R}Не знаю менеджер пакетов этой системы: поставьте их вручную и запустите снова.${N}"; exit 1; fi
  if ask "Выполнить: $PM ${PKGS[*]} ?"; then $PM "${PKGS[@]}"; else echo "${R}Без них сборка невозможна.${N}"; exit 1; fi
fi
if [ "$SKIP_APP" = 0 ] && ! have cargo; then
  if ask "Установить Rust (rustup, скрипт с https://sh.rustup.rs)?"; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y; . "$HOME/.cargo/env"
  else echo "${R}Без Rust окно не собрать.${N}"; exit 1; fi
fi
if [ "$TURING" = 1 ] && ! have nvcc; then echo "${R}Нужен CUDA Toolkit для сборки быстрого режима.${N}"; exit 1; fi

# --- движок -----------------------------------------------------------------------------------
if [ "$SKIP_ENGINE" = 0 ]; then
  if [ "$TURING" = 1 ]; then DIR=build-cuda; CUDA="-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${CC/./} -DGGML_CUDA_GRAPHS=ON"
  else DIR=build-cpu; CUDA="-DGGML_CUDA=OFF"; fi
  echo; echo "${C}Сборка движка в $DIR/bin (несколько минут)...${N}"
  cmake -S . -B "$DIR" -G Ninja $CUDA -DCMAKE_BUILD_TYPE=Release
  cmake --build "$DIR" -j"$(nproc)"
fi

# --- окно -------------------------------------------------------------------------------------
if [ "$SKIP_APP" = 0 ]; then
  echo; echo "${C}Сборка окна...${N}"
  (cd app && cargo build --release)
fi

# --- недостающие модели -----------------------------------------------------------------------
mkdir -p "$MODELS"
download() { # имя url размер
  if ask "Скачать $1 ($3) с $(echo "$2" | awk -F/ '{print $3}')?"; then curl -L --fail -o "$MODELS/$1" "$2"; fi
}
[ "$HAVE_VAD" = 1 ] || download ggml-silero-v5.1.2.bin https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin "0,9 МБ"
if [ "$TURING" = 0 ] && [ "$HAVE_STOCK" = 0 ]; then
  download ggml-large-v3-turbo-q5_0.bin https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin "574 МБ"
fi

echo; echo "${G}=== Готово ===${N}"
if [ -x app/target/release/tachyon ]; then
  app/target/release/tachyon info || true
  echo; echo "${C}Запуск: app/target/release/tachyon   (окно)   или   tachyon run файл.mp3${N}"
fi
[ "$TURING" = 1 ] && [ "$HAVE_FAST" = 0 ] && echo "${Y}Осталось положить в models/ четыре файла быстрого режима (страница Releases).${N}"
exit 0
