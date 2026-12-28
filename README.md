# ⚡ TachyonWhisper

**English** | [Русский](README.ru.md)

**An hour of speech in 4 seconds** on a laptop GPU (RTX 2070 Super Mobile, turbo power mode, model already loaded; conditions are in [Speed](#speed)).

A fast inference engine for Whisper large-v3-turbo: a fork of [whisper.cpp](https://github.com/ggml-org/whisper.cpp) with its own CUDA kernels for Turing tensor cores, 4-bit weights and batched decoding.

## Requirements

- Windows 10/11 or Linux.
- For the fast mode: an **NVIDIA Turing GPU (RTX 20xx, compute capability 7.5)**. Tested only on an RTX 2070 Super Mobile with 8 GB. Other Turing cards should work but have not been tried; cards with 6 GB and the GTX 16xx series (no tensor cores) are untested.
- RTX 30xx and 40xx have tensor cores too, but the kernels are written and tested for Turing only. On them, and on any other hardware except Vega 8, the program switches to the CPU and the regular model.
- To build: Visual Studio 2019 Build Tools (C++), CUDA Toolkit, CMake, Ninja and [Rust](https://rustup.rs).
- `ffmpeg` in `PATH` for anything other than 16 kHz mono WAV.

## Quick start

**One-command install**: it checks the hardware and tools, offers to install what is missing, builds the engine and the window, and downloads the small files (asking first). The installer's messages are in Russian.

```bat
:: Windows (PowerShell)
.\scripts\install\install.ps1          :: add -Check to only check, without changing anything
```

```bash
# Linux
./scripts/install/install.sh            # --check: check only, --yes: answer yes
```

The mode is chosen automatically:

| Hardware | Mode |
|---|---|
| NVIDIA Turing (RTX 20xx) | fast: CUDA build, needs the 4 files from Releases (below) |
| other NVIDIA, or no GPU | CPU and the regular `ggml-large-v3-turbo-q5_0.bin` model: works everywhere, but much slower than real time, about 0.6× on a laptop i7-10750H (an hour of audio takes about 1 h 40 min). The installer offers to download the model (574 MB). `TACHYON_NO_GPU=1` forces this mode |
| AMD Vega 8 (Linux, ROCm) | accelerated Vega engine: the window starts `whisper-server-vega` itself (built separately, see [AMD Vega 8](#amd-vega-8-linux-rocm)) |

Manual install:

1. Build the engine: `scripts\build\build_turing_cuda.bat` (Windows, Turing) or `scripts/build/build_linux_cuda.sh`; for the CPU, a regular CMake build without `-DGGML_CUDA=ON`.
2. Build the window: `cd app && cargo build --release`.
3. Put these files into `models\`:

   | File | What it is |
   |---|---|
   | `Whisper-Turbo-W4P.bin` | model (fast mode) |
   | `Whisper-Turbo-W4A4-QAT.bin` | encoder weights (fast mode) |
   | `Whisper-Turbo-WDEC.wd4` | decoder weights (fast mode) |
   | `ggml-silero-v5.1.2.bin` | voice activity detector (Silero VAD, 2 MB) |

4. Run `app\target\release\tachyon.exe` (`app/target/release/tachyon` on Linux) and **drag and drop** audio or video onto the window. `tachyon info` shows what was found and what is missing.

The window handles a queue of files, 26 speech languages, an interface in English, Russian and Ukrainian (follows the system language), output as **txt, timestamped txt, srt, vtt, json**, and Copy, Save as and Show in folder buttons. Settings are remembered.

## Command line

```bat
tachyon run talk.mp3                            :: talk.txt next to the file
tachyon run -l ru -f srt,vtt,json -o out *.mp4  :: several formats into the out folder
tachyon run --stdout -f json -q talk.wav        :: result to stdout, no progress
tachyon info                                    :: what was found: GPU, mode, model
```

Exit codes: `0` success, `1` transcription error, `2` bad arguments. See `tachyon --help`.

## Local HTTP API

```bat
tachyon serve --port 8765 --token SECRET
```

| Request | Response |
|---|---|
| `GET /health` | `{"status": "ok"}` (no token) |
| `GET /info` | version, mode, GPU, whether the engine is busy |
| `POST /transcribe?lang=en&format=json&name=talk.mp3` | request body is the file bytes; the response is the result in the chosen format (`txt`, `timed`, `srt`, `vtt`, `json`) |

```bash
curl -H "Authorization: Bearer SECRET" --data-binary @talk.mp3 "http://127.0.0.1:8765/transcribe?format=srt"
```

It listens on `127.0.0.1` only unless another `--host` is given; with an open address and no `--token` the program warns you. Files are processed one at a time: while the engine is busy, other requests get `503` with `Retry-After`. Errors come as `{"error": "..."}` with codes `400`, `401`, `411`, `413`, `422`.

### Drag-and-drop script and engine command line

```bat
.\tachyon.cmd talk.mp3
.\tachyon.cmd D:\Recordings -Lang en -Formats txt,srt,vtt
build-cuda\bin\whisper-cli.exe -m models\Whisper-Turbo-W4P.bin -f talk.wav
build-cuda\bin\whisper-server.exe -m models\Whisper-Turbo-W4P.bin
```

Weight files lying next to the model are picked up automatically, and batched mode turns on by itself.

## Prebuilt programs

The Releases page has archives with the window and command line (`tachyon.exe` for Windows, `tachyon` for Linux) and checksums. Rust is only needed to build them. The engine (`whisper-cli`) and the models are not in the archives: the installer in `scripts/install` builds the engine.

## Speed

Measured on an RTX 2070 Super Mobile. The "4 seconds per hour" record was taken on the author's laptop in turbo power mode (maximum TDP), with the model already loaded (server) and without VAD chunk overlap (`-vo 0`). Another laptop, TDP or cooling will give different numbers.

A regular full run (`tachyon run` or `whisper-cli`, including model loading, default power mode):

| Recording | Time | Times faster than real time |
|---|---|---|
| 1 hour of dense speech (audiobook) | 7–8 s | about 450–500× |
| 3.3 hours of conversation (many pauses) | 16–17 s | about 700–750× |

Speed depends on speech density: the voice activity detector cuts out pauses, so recordings with pauses go faster than continuous speech. The first run after a reboot takes longer (loading the model into video memory).

### Compared with faster-whisper (numbers from the video)

Same GPU and same model, the card cooled to 55 °C or lower before every run, quiet laptop power mode, time of the whole process (2026-11-30, faster-whisper 1.2.1, INT8, beam 1, batch 32):

| Recording | TachyonWhisper | faster-whisper | Difference |
|---|---|---|---|
| Conversation, 3.3 h | 14.15 s | about 130 s | about 9× |
| Audiobook "Childhood", 3.51 h | 21.65 s | about 169 s | about 8× |

Without cooling and in the default power mode the same conversation takes 16–17 s (table above).

Close other programs that use video memory (Ollama, local speech recognition servers): with Ollama running, one of our book runs took 238 s instead of the usual 22–23.

### Check it yourself

The book is in the public domain: ["Childhood" by Tolstoy, a LibriVox reading in Russian](https://archive.org/details/childhood_russian_librivox) (28 mp3 files, 64 kbit/s, about 3.5 hours). Download, join into one file and transcribe:

```powershell
Get-ChildItem *_64kb.mp3 | Sort-Object Name | ForEach-Object { "file '$($_.Name)'" } | Set-Content -Encoding ascii list.txt
ffmpeg -f concat -safe 0 -i list.txt -ac 1 -ar 16000 detstvo.wav
tachyon run -l ru detstvo.wav
```

We get about 22 s and 23.1% WER against the Wikisource text (the readers' announcements and the French and German lines are excluded from the reference).

## Accuracy, honestly

The speed comes from compressing the weights to 4 bits, and that costs accuracy. All measurements are on Russian speech. WER (lower is better), with human-made reference text:

| Recording | TachyonWhisper | faster-whisper (int8, beam 1) |
|---|---|---|
| Phone calls (Open STT `asr_calls_2_val`, 4.6 h joined) | 39.0% | 34.4% |
| Audiobook (Tolstoy "Childhood", 3.5 h) | 23.3% | 20.8% |

How it was measured: one run per recording (2026-12-03), the same text normalization for everyone, WER counted by words. The phone calls are 4000 random utterances from the [Open STT](https://github.com/snakers4/open_stt) `asr_calls_2_val` set (manual transcription, CC BY-NC 4.0 license), joined with 2 s pauses; the reference spells numbers as words, which slightly inflates everyone's error (by about 0.8 points). Neither dataset is included in the repository.

There is no human transcription of the long live conversation (3.3 h), so closeness to stock whisper.cpp (large-v3-turbo, beam 5) is compared instead. This is divergence from it, not error against a human:

| Engine | Divergence from stock |
|---|---|
| TachyonWhisper | about 26% |
| faster-whisper FP16, beam 5 / INT8, beam 5 | 27.6% / 27.1% |
| faster-whisper INT8, beam 1 / FP16, beam 1 | 28.9% / 31.0% |

Stock itself, with a single decoding attempt, diverges from itself by 20.4%.

**Important caveat: our encoder was fine-tuned on this same recording**, so the advantage here is overstated and does not carry over to other recordings. On recordings the model has not seen (phone calls and the book, table above), faster-whisper is more accurate.

If you need maximum accuracy, use regular Whisper. If you need a draft transcript of hours of audio very fast, this is for you.

## Weights and what they were trained on

The weights are Whisper large-v3-turbo compressed to 4 bits. The encoder (`Whisper-Turbo-W4A4-QAT.bin`) was fine-tuned with quantization-aware training on one 3.3-hour recording of the author's own conversation: the 4-bit model learned to reproduce the outputs of the full-precision model, no transcripts were used. The recording itself is not published.

## Limitations

- **large-v3-turbo** only, and only in this project's formats; another model on the GPU gets a clear refusal.
- Greedy decoding only: `-bs` and `-bo` have no effect on the fast path.
- The W4P model does not run on the CPU (`-ng`); use the regular `ggml-large-v3-turbo` for that.
- No word-level timestamps and no speaker diarization.

## AMD Vega 8 (Linux, ROCm)

A port to the integrated GPU of the Ryzen 7 5700U (ROCm/HIP), tested only on this chip and only on Linux. About 27× real time, running on the GPU, not the CPU. The code is in `architectures/vega/`.

The `whisper-server-vega` server is built by `architectures/vega/build_server_rocm.sh` (docker, image `rocm/dev-ubuntu-24.04:6.3.4`). Next to the `ggml-large-v3-turbo.bin` model you need `vega_enc_v2.bin` and `vega_dec.bin` (in `models/` or `~/vega-lab`). On AMD the window and `tachyon run` start this server themselves on a free port for the duration of one file, with the same settings as production (`-p 64`, VAD). Verified on Vega 8 (Linux, ROCm): the window (frames in xvfb), `tachyon info`, `tachyon run`, `tachyon serve`. A 3.3-hour recording took 356 s including server start (about 33× real time; a recording with pauses), 1 hour of continuous speech about 250 s through the server. The window splits recordings longer than 50 minutes at quiet spots (otherwise the Vega server runs out of video memory) and shows progress by finished pieces; short files have no percentage.

## License

MIT. Based on [whisper.cpp / ggml](https://github.com/ggml-org/whisper.cpp) (MIT, The ggml authors). The weights are derived from Whisper (MIT, OpenAI).
