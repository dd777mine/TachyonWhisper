# ⚡ TachyonWhisper

**English** | [Русский](README.ru.md)

**An hour of speech in 4 seconds** on a laptop GPU, the RTX 2070 Super Mobile.

That is the recognition time for one hour of live conversation: 4.15 s, with the model already in memory, turbo power mode and no chunk overlap (`-vo 0`). A regular full run without turbo takes longer: 6.6 to 8 s per hour of dense speech. See [Speed](#speed).

TachyonWhisper is speech recognition with the Whisper large-v3-turbo model on custom CUDA kernels: a fork of [whisper.cpp](https://github.com/ggml-org/whisper.cpp) with 4-bit weights and batched decoding.

## Hardware

| Hardware | What you get | Tested on |
|---|---|---|
| NVIDIA Turing (RTX 20xx, compute capability 7.5) | fast mode on the GPU | only RTX 2070 Super Mobile 8 GB, Windows 11 |
| RTX 30xx and 40xx (compute capability 8.x) | fast mode on the GPU | **not tested**, should work |
| Other NVIDIA (GTX 10xx and older, RTX 50xx), or no GPU | CPU and the regular model, much slower | CPU mode on an i7-10750H |
| AMD Vega 8 (gfx90c) | a separate engine on the GPU, Linux only | Ryzen 7 5700U |

- Other Turing cards, including 6 GB ones, should work but have not been tried.
- GTX 16xx cards also report 7.5, so the program will turn fast mode on, but they have no tensor cores and nothing has been tested there. If it fails, set `TACHYON_NO_GPU=1`.
- RTX 30xx and 40xx run the same fast kernels and weight files as Turing. I have no such card, so I have only checked that the kernels compile. If you get garbage instead of text, set `TACHYON_NO_GPU=1` and please open an issue. RTX 40xx needs CUDA Toolkit 11.8 or newer.
- On Linux with an NVIDIA card the engine builds, but recognition in fast mode has not been tested.

## Install

```bash
git clone https://github.com/dd777mine/TachyonWhisper.git
cd TachyonWhisper
```

There is no prebuilt engine to download: it is built on your machine.

You need a C++ compiler (Visual Studio Build Tools or GCC), CMake, Ninja, [Rust](https://rustup.rs) and, for an RTX card, the CUDA Toolkit. `ffmpeg` in `PATH` is needed for anything other than 16 kHz mono WAV.

The installer checks the hardware and tools, offers to install what is missing, builds the engine and the window, and offers to download the voice activity detector (and, without an RTX card, the CPU model). Its messages are in Russian.

```powershell
# Windows
.\scripts\install\install.ps1          # with -Check it only checks and changes nothing
```

```bash
# Linux
./scripts/install/install.sh            # --check: check only, --yes: answer yes
```

On Windows a full install from a fresh clone worked on my laptop (the compiler and CUDA were already there). On Linux with an NVIDIA card the engine build and `--check` have been tested, not the whole installer. If something goes wrong, build by hand (below) and open an issue.

### Files for the fast mode

Download them from [Releases](https://github.com/dd777mine/TachyonWhisper/releases) into the `models\` folder in the project root. Checksums are in `SHA256SUMS.txt`.

| File | Size | What it is |
|---|---|---|
| `Whisper-Turbo-W4P.bin` | 474 MB | model |
| `Whisper-Turbo-W4A4-QAT.bin` | 362 MB | encoder weights |
| `Whisper-Turbo-WDEC.wd4` | 220 MB | decoder weights |
| `ggml-silero-v5.1.2.bin` | 0.9 MB | voice activity detector (Silero VAD) |

### Manual build

In an "x64 Native Tools" prompt (Windows) or a regular shell (Linux):

```bash
# RTX 20xx / 30xx / 40xx. Set the architecture to your card's compute capability: 75, 86, 89...
cmake -S . -B build-cuda -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_CUDA_GRAPHS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda

# no GPU
cmake -S . -B build-cpu -G Ninja -DGGML_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu

# window and command line
cd app
cargo build --release
```

The program looks for the engine in `build-cuda/bin`, `build-cpu/bin` and `build/bin`; set `TACHYON_CLI` for another path.

CPU mode needs the regular [`ggml-large-v3-turbo-q5_0.bin`](https://huggingface.co/ggerganov/whisper.cpp) model (574 MB) in `models/`. On a laptop i7-10750H (6 cores), transcription with timestamps runs at about 0.6× real time: an hour of audio takes about 1 h 40 min. `TACHYON_NO_GPU=1` forces this mode.

## Usage

Window: run `app\target\release\tachyon.exe` (`app/target/release/tachyon` on Linux) and drag audio or video onto it. It has a file queue, 26 speech languages, an interface in English, Russian and Ukrainian, and txt, timestamped txt, srt, vtt and json output.

Command line:

```bat
tachyon run talk.mp3                            :: talk.txt next to the file
tachyon run -l en -f srt,vtt,json -o out a.mp4  :: several formats into the out folder
tachyon run --stdout -f json -q talk.wav        :: result to stdout, no progress
tachyon info                                    :: what was found: GPU, mode, model
```

On Windows, PowerShell and an interactive cmd do not wait for the program to finish. To wait for the result, append `| Out-Host` in PowerShell or use `start /wait` in cmd (batch files wait anyway).

The language is detected automatically by default (`-l auto`). Exit codes: `0` success, `1` transcription error, `2` bad arguments.

Fast mode only: you can drop a file or folder straight onto `tachyon.cmd` in the project root. The engine can also be called directly:

```bat
build-cuda\bin\whisper-cli.exe -m models\Whisper-Turbo-W4P.bin -f talk.wav
build-cuda\bin\whisper-server.exe -m models\Whisper-Turbo-W4P.bin
```

Weight files lying next to the model are picked up automatically.

### Local HTTP API

```bash
tachyon serve --port 8765 --token SECRET
curl -H "Authorization: Bearer SECRET" --data-binary @talk.mp3 "http://127.0.0.1:8765/transcribe?lang=en&format=srt&name=talk.mp3"
```

| Request | Response |
|---|---|
| `GET /health` | `{"status": "ok"}`, no token |
| `GET /info` | version, mode, GPU, whether the engine is busy |
| `POST /transcribe?lang=en&format=json&name=talk.mp3` | the request body is the file bytes; the response is `txt`, `timed`, `srt`, `vtt` or `json` |

The server listens on `127.0.0.1` only by default. If you open it to the network (`--host`), set `--token`: the connection is plain HTTP without encryption. Files are processed one at a time; while the engine is busy the answer is `503` with `Retry-After`. The upload limit is 4096 MB (`--max-mb`).

### Prebuilt archives

Releases contain the built window and command line (`tachyon` for Windows and Linux), so you do not need Rust. The engine and models are not in the archives.

## Speed

All measurements were made on my laptop with an RTX 2070 Super Mobile. Another laptop, power mode or cooling will give different numbers.

A regular full run, including model loading, without turbo power mode:

| Recording | Cooled card | Without cooling pauses | Times faster than real time |
|---|---|---|---|
| 1 hour of dense speech (audiobook) | 6.6 s | 7–8 s | 450–550 |
| 3.3 hours of conversation (many pauses) | 14 s | 16–17 s | 700–840 |

A hot laptop is slower; a cooled card means 55 °C or lower before the run.

The voice activity detector cuts out pauses, so recordings with pauses go faster than continuous speech.

The "4 seconds per hour" in the headline is 4.15 s of pure recognition of an hour of conversation on a server with the model loaded, in turbo mode, with `-vo 0`. The whole server request takes about 4.9 s.

### Compared with faster-whisper

Same GPU and same model, the card cooled to 55 °C or lower before every run, no turbo mode, time of the whole process (faster-whisper 1.2.1, INT8, beam 1, batch 32):

| Recording | TachyonWhisper | faster-whisper | Difference |
|---|---|---|---|
| Conversation, 3.3 h | 14.15 s | about 130 s | about 9× |
| Audiobook "Childhood", 3.51 h | 21.65 s | about 169 s | about 8× |

Close programs that use video memory (Ollama, speech recognition servers): with Ollama running, one book run took 238 s instead of 22.

## Accuracy

The speed comes from compressing the weights to 4 bits, and that costs accuracy. **faster-whisper is more accurate.** All measurements are on Russian speech with human-made reference text, WER (share of wrong words, lower is better):

| Recording | TachyonWhisper | faster-whisper (INT8, beam 1) |
|---|---|---|
| Phone calls, 4.6 h | 38.7% | 34.4% |
| Audiobook "Childhood", 3.5 h | 23.2% | 20.8% |

One run per recording, the same text normalization for both. The phone calls are 4000 random utterances from the [Open STT](https://github.com/snakers4/open_stt) `asr_calls_2_val` set (CC BY-NC 4.0), joined with 2 s pauses; the reference spells numbers as words, which slightly inflates everyone's error. The readers' announcements and the French and German lines are excluded from the book reference. The datasets are not in the repository.

There is no human transcription of the long live conversation (3.3 h), so what is measured there is divergence from stock whisper.cpp (large-v3-turbo, beam 5), not error:

| Engine | Divergence from stock |
|---|---|
| TachyonWhisper | about 26% |
| faster-whisper FP16 beam 5 / INT8 beam 5 | 27.6% / 27.1% |
| faster-whisper INT8 beam 1 / FP16 beam 1 | 28.9% / 31.0% |

Do not read this table as an accuracy advantage: **our encoder was fine-tuned on this very recording**. On recordings the model has not seen (table above), faster-whisper is more accurate.

If you need maximum accuracy, use regular Whisper. If you need a fast draft of hours of audio, this is for you.

### Check it yourself

["Childhood" by Tolstoy, a LibriVox reading in Russian](https://archive.org/details/childhood_russian_librivox) is in the public domain, 28 mp3 files (64 kbit/s), about 3.5 hours:

```powershell
Get-ChildItem *_64kb.mp3 | Sort-Object Name | ForEach-Object { "file '$($_.Name)'" } | Set-Content -Encoding ascii list.txt
ffmpeg -f concat -safe 0 -i list.txt -ac 1 -ar 16000 detstvo.wav
tachyon run -l ru detstvo.wav
```

## Weights and what they were trained on

The weights are Whisper large-v3-turbo compressed to 4 bits. The encoder was fine-tuned with quantization-aware training on one 3.3-hour recording of my own conversation: the 4-bit model learned to reproduce the outputs of the full-precision model, no transcripts were used. I do not publish the recording.

## Limitations

- large-v3-turbo only, in this project's formats; another model in fast mode gets a clear refusal.
- Greedy decoding only: `-bs` and `-bo` have no effect in fast mode.
- The W4P model does not run on the CPU.
- No word-level timestamps and no speaker diarization.

## AMD Vega 8 (Linux, ROCm)

A port to the integrated GPU of the Ryzen 7 5700U, tested only on this chip and only on Linux. The code is in `architectures/vega/`. A 3.3-hour recording with pauses took 356 s including server start (about 33× real time), an hour of continuous speech about 250 s.

The Vega weight files are not in Releases: you make them from the release files and the regular fp16 [`ggml-large-v3-turbo.bin`](https://huggingface.co/ggerganov/whisper.cpp) model (1.6 GB). Python and numpy are required:

```bash
python architectures/vega/enc_export.py models/Whisper-Turbo-W4A4-QAT.bin models/ggml-large-v3-turbo.bin models/vega_enc_v2.bin
python architectures/vega/dec_export.py models/Whisper-Turbo-WDEC.wd4 models/Whisper-Turbo-W4A4-QAT.bin models/vega_dec.bin
```

The `whisper-server-vega` server is built by `architectures/vega/build_server_rocm.sh <project root> <output path>` inside the `rocm/dev-ubuntu-24.04:6.3.4` image; running it needs ROCm too. Put the server into the project's `bin/` or set `TACHYON_SERVER`. `ggml-large-v3-turbo.bin` and `ggml-silero-v5.1.2.bin` must be in `models/` next to the weights. The window and `tachyon run` start the server themselves for the duration of a file; recordings longer than 50 minutes are split at quiet spots.

## License

MIT. Based on [whisper.cpp / ggml](https://github.com/ggml-org/whisper.cpp) (MIT, The ggml authors). The weights are derived from Whisper (MIT, OpenAI).
