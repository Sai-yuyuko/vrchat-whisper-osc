# vrchat-whisper-osc

> **日本語概要**: Faster-Whisper（CTranslate2 / CUDA 対応）を用いたローカル音声認識と VRChat OSC チャットボックス字幕送信ツールです。マイク録音または音声ファイルから文字起こしを行い、UTF-16 144 単位の上限に合わせて安全にトリミングしたうえで `/chatbox/input` へ送信します（CLI・Tkinter GUI 両対応）。

A local speech-to-text and VRChat OSC chatbox captioning tool powered by [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [sounddevice](https://python-sounddevice.readthedocs.io/), and [python-osc](https://github.com/attwad/python-osc). Record from a microphone or import an audio file, transcribe locally on GPU (CUDA 12) or CPU, and dispatch UTF-16-safe captions to VRChat's `/chatbox/input` endpoint.

## Features

- **Local Faster-Whisper ASR**: Runs completely offline after initial model download, with CUDA `float16` acceleration and CPU `int8` fallback.
- **VRChat OSC Chatbox Compliance**: Normalizes whitespace and truncates text by UTF-16 code units (handling CJK characters and emoji surrogate pairs within VRChat's 144-unit limit).
- **Safe Audio Capture & Persistence**: Worker-thread PCM recording keeps PortAudio callbacks free of file I/O. Every utterance is saved as WAV + TXT + atomic JSON metadata, preserved even if OSC delivery fails.
- **Desktop GUI & CLI**: Includes a Tkinter desktop window (`vrc-captions-gui`), an interactive push-to-record terminal loop (`vrc-record`), and a direct text/audio OSC CLI (`vrc-caption`).
- **Optional Traditional-to-Simplified Normalization**: Automatically uses OpenCC (`t2s.json`) when installed (`pip install -e ".[opencc]"`).

## Installation

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux / macOS: source .venv/bin/activate

# Base installation (CPU or system-provided CUDA)
python -m pip install -e ".[dev]"

# Optional: install NVIDIA CUDA 12 runtime libraries via pip
python -m pip install -e ".[cuda]"

# Optional: enable OpenCC Traditional-to-Simplified Chinese normalization
python -m pip install -e ".[opencc]"
```

Enable **OSC** inside VRChat (`Action Menu -> Options -> OSC -> Enabled`) before sending captions.

## Usage

### Desktop GUI

```bash
vrc-captions-gui --model tiny --device cuda
```

Use `--device cpu` if no NVIDIA GPU is available, or `--local-only` to prevent network access after caching models under `./models`.

### Interactive Terminal Recorder

```bash
# List available microphones
vrc-record --list-devices

# Start press-Enter-to-record loop (add --dry-run to transcribe without sending OSC)
vrc-record --model small --device cuda --language auto
```

### Direct OSC / File Transcription CLI

```bash
# Preview a text caption without sending
vrc-caption text "Hello VRChat!" --dry-run

# Send a text caption immediately
vrc-caption text "Hello VRChat!" --send

# Transcribe an audio file and send
vrc-caption audio sample.wav --model tiny --device cpu --send
```

### Environment & GPU Verification

```bash
python scripts/check_install.py
python scripts/verify_gpu.py path/to/sample.wav --model tiny
```

## Architecture

```text
Microphone / Audio File
        |
        v
recorder.py (worker-thread PCM -> WAV + atomic JSON + silence check)
        |
        v
faster-whisper (VAD + CTranslate2 CUDA/CPU transcription)
        |
        v
osc.py (UTF-16 144-unit truncation -> UDP 127.0.0.1:9000 /chatbox/input)
        ^
        |
engine.py (thread-safe state machine + event queue) <--> gui.py (Tkinter UI)
```

## Testing

Unit tests mock audio capture, Whisper inference, and UDP sockets, so they run offline in CI without a GPU, microphone, or PortAudio library:

```bash
python -m pytest -v
```

## License

Released under the [MIT License](LICENSE). Third-party dependencies (`faster-whisper`, `ctranslate2`, `sounddevice`, `python-osc`, `numpy`, and optional NVIDIA CUDA / OpenCC packages) retain their respective licenses. This repository distributes source code only and does not ship model weights or prebuilt binaries.
