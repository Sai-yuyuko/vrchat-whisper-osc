"""Thread-safe background recording and Whisper ASR controller shared by the GUI."""
from __future__ import annotations

import queue
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vrchat_whisper_osc.osc import DEFAULT_MODEL, send_caption
from vrchat_whisper_osc.recorder import (
    MicrophoneRecorder,
    process_recording,
    resolve_microphone,
    save_recording,
)


def _create_simplifier():
    """Return an OpenCC Traditional-to-Simplified converter if OpenCC is installed."""
    try:
        from opencc import OpenCC
        return OpenCC("t2s.json")
    except ImportError:
        return None


class CaptionEngine:
    def __init__(
        self,
        *,
        model_name: str = DEFAULT_MODEL,
        model_dir: str | Path = "models",
        device: str = "cuda",
        compute_type: str | None = None,
        local_files_only: bool = False,
        port: int = 9000,
        output_dir: str | Path = "recordings",
        normalize_zh: bool = True,
        model_loader=None,
        recorder_factory=None,
        microphone_resolver=None,
        audio_decoder=None,
        sender=send_caption,
    ):
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.state = "new"
        self.model = None
        self.recorder = None
        self.model_name = model_name
        self.model_dir = Path(model_dir)
        self.device = device
        self.compute_type = compute_type or ("float16" if device == "cuda" else "int8")
        self.local_files_only = local_files_only
        self.output_dir = Path(output_dir)
        self.port = port
        self.closing = threading.Event()
        self._lock = threading.Lock()
        self._loader = model_loader or self._load_whisper
        self._recorder_factory = recorder_factory or MicrophoneRecorder
        self._microphone_resolver = microphone_resolver or resolve_microphone
        self._audio_decoder = audio_decoder
        self._sender = sender
        self._simplifier = _create_simplifier() if normalize_zh else None
        self._options = None

    def _load_whisper(self, model_name: str):
        from faster_whisper import WhisperModel

        return WhisperModel(
            str(model_name),
            device=self.device,
            compute_type=self.compute_type,
            download_root=str(self.model_dir),
            local_files_only=self.local_files_only,
        )

    def _state(self, state: str) -> None:
        with self._lock:
            self.state = state
        self.events.put(("state", state))

    def _spawn(self, callback) -> None:
        threading.Thread(target=callback, daemon=True).start()

    def _finish(self) -> None:
        self._state("closed" if self.closing.is_set() else "idle")

    def load(self) -> None:
        if self.state not in ("new", "error"):
            return
        self._state("loading")

        def worker():
            try:
                self.model = self._loader(self.model_name)
                self._finish()
                self.events.put(("ready", None))
            except Exception as error:
                self._state("closed" if self.closing.is_set() else "error")
                self.events.put(("error", str(error)))

        self._spawn(worker)

    def _configure(self, language: str, auto_send: bool) -> None:
        self._options = SimpleNamespace(
            model=str(self.model_name),
            device=self.device,
            language=language,
            port=self.port,
            dry_run=not auto_send,
        )

    def start(self, input_device: int | None = None, language: str = "auto", auto_send: bool = True) -> None:
        if self.state != "idle" or self.closing.is_set():
            return
        self._configure(language, auto_send)
        self._state("starting")

        def worker():
            try:
                microphone = self._microphone_resolver(input_device)
                recorder = self._recorder_factory(*microphone, max_seconds=30)
                recorder.start()
                self.recorder = recorder
                if self.closing.is_set():
                    recorder.stop()
                    self.recorder = None
                    self._state("closed")
                else:
                    self.events.put(("microphone", microphone[1]))
                    self._state("recording")
            except Exception as error:
                self._finish()
                self.events.put(("error", str(error)))

        self._spawn(worker)

    def stop(self, cancel: bool = False) -> None:
        if self.state != "recording":
            return
        self._state("stopping" if cancel else "processing")
        recorder = self.recorder

        def worker():
            try:
                pcm, capture = recorder.stop()
                self.recorder = None
                if cancel or self.closing.is_set():
                    self._finish()
                    self.events.put(("cancelled", None))
                    return
                self._process(pcm, capture)
            except Exception as error:
                self.recorder = None
                self._finish()
                self.events.put(("error", str(error)))

        self._spawn(worker)

    def import_audio(self, path: str | Path, language: str = "auto", auto_send: bool = True) -> None:
        if self.state != "idle" or self.closing.is_set():
            return
        self._configure(language, auto_send)
        self._state("processing")

        def worker():
            try:
                decoder = self._audio_decoder
                if decoder is None:
                    from faster_whisper import decode_audio
                    decoder = decode_audio
                audio = decoder(str(path))
                pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
                capture = {
                    "sample_rate": 16000,
                    "channels": 1,
                    "sample_width_bytes": 2,
                    "duration_seconds": len(audio) / 16000,
                    "input_device_name": "Audio file",
                    "overflow_blocks": 0,
                    "source": "imported_file",
                    "source_file": str(path),
                }
                if self.closing.is_set():
                    self._finish()
                    return
                self._process(pcm, capture)
            except Exception as error:
                self._finish()
                self.events.put(("error", str(error)))

        self._spawn(worker)

    def _process(self, pcm: bytes, capture: dict) -> None:
        audio_path, metadata = save_recording(pcm, capture, self.output_dir)
        converter = self._simplifier.convert if self._simplifier is not None else None
        if converter is not None:
            metadata["transcript_normalization"] = "opencc:t2s"
        self.events.put(("saved", str(audio_path)))
        if self.closing.is_set():
            self._options.dry_run = True
        try:
            result = process_recording(
                self.model,
                audio_path,
                pcm,
                metadata,
                self._options,
                convert_transcript=converter,
                sender=self._sender,
            )
        except Exception:
            self.events.put(("preserved", str(audio_path)))
            raise
        self._finish()
        self.events.put(("result", result))

    def poll_recording_finished(self) -> None:
        recorder = self.recorder
        if self.state == "recording" and recorder is not None:
            thread = getattr(recorder, "_thread", None)
            if thread is not None and not thread.is_alive():
                self.stop()

    def close(self) -> None:
        self.closing.set()
        if self._options is not None:
            self._options.dry_run = True
        if self.state == "recording":
            self.stop(cancel=True)
        elif self.state in ("new", "idle", "error"):
            self._state("closed")
