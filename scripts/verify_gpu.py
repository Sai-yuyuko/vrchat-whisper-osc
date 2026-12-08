"""Run a real CUDA transcription check on a local audio file without CPU fallback."""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path

import ctranslate2
from faster_whisper import WhisperModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Path to a short test audio file (WAV/FLAC/MP3)")
    parser.add_argument("--model", default="tiny", help="Whisper model name or local path")
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--language", default="en")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    if not args.audio.is_file():
        parser.error(f"Audio file not found: {args.audio}")

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    device_count = ctranslate2.get_cuda_device_count()
    if device_count <= 0:
        raise RuntimeError("No CUDA device detected.")

    compute_types = sorted(ctranslate2.get_supported_compute_types("cuda"))
    started = time.perf_counter()
    model = WhisperModel(
        args.model,
        device="cuda",
        compute_type="float16",
        download_root=str(args.model_dir),
        local_files_only=args.local_only,
    )
    load_seconds = time.perf_counter() - started
    if model.model.device != "cuda":
        raise RuntimeError(f"Expected CUDA device, got {model.model.device}")

    started = time.perf_counter()
    segments, info = model.transcribe(
        str(args.audio),
        language=None if args.language == "auto" else args.language,
        beam_size=1,
        vad_filter=False,
        condition_on_previous_text=False,
    )
    text = " ".join(segment.text.strip() for segment in segments).strip()
    inference_seconds = time.perf_counter() - started

    report = {
        "python": platform.python_version(),
        "faster_whisper": version("faster-whisper"),
        "ctranslate2": version("ctranslate2"),
        "cuda_device_count": device_count,
        "cuda_compute_types": compute_types,
        "model": args.model,
        "device": model.model.device,
        "compute_type": model.model.compute_type,
        "model_load_seconds": round(load_seconds, 3),
        "audio_seconds": round(info.duration, 3),
        "inference_seconds": round(inference_seconds, 3),
        "transcript": text,
    }
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
