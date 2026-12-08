"""Inspect local Python, faster-whisper, CTranslate2, and CUDA availability."""
from __future__ import annotations

import argparse
import inspect
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import ctranslate2
from faster_whisper import WhisperModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    params = inspect.signature(WhisperModel.transcribe).parameters
    report = {
        "python": platform.python_version(),
        "interpreter": sys.executable,
        "faster_whisper": version("faster-whisper"),
        "ctranslate2": version("ctranslate2"),
        "initial_prompt": "initial_prompt" in params,
        "hotwords": "hotwords" in params,
        "cpu_compute_types": sorted(ctranslate2.get_supported_compute_types("cpu")),
        "cuda_device_count": ctranslate2.get_cuda_device_count(),
        "model_cached": args.model_dir.is_dir() and any(args.model_dir.rglob("model.bin")),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
