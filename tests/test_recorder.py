"""Unit tests for WAV persistence, metadata writing, transcription pipeline, and CLI loop."""
from __future__ import annotations

import json
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from vrchat_whisper_osc.recorder import process_recording, run_loop, save_recording


class FakeModel:
    def __init__(self, text: str = "hello world", language: str = "en"):
        self.text = text
        self.language = language
        self.calls = 0

    def transcribe(self, audio_path, **kwargs):
        self.calls += 1
        segments = [SimpleNamespace(text=self.text)] if self.text else []
        return segments, SimpleNamespace(language=self.language)


class FakeRecorder:
    def __init__(self, device, name, rate, max_seconds=30.0, *, pcm: bytes):
        self.device = device
        self.name = name
        self.rate = rate
        self.max_seconds = max_seconds
        self.pcm = pcm
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True
        return self.pcm, {
            "input_device": self.device,
            "input_device_name": self.name,
            "sample_rate": self.rate,
            "channels": 1,
            "sample_width_bytes": 2,
            "duration_seconds": len(self.pcm) / (2 * self.rate),
            "overflow_blocks": 0,
            "limit_reached": False,
            "source": "microphone",
        }


def _tone_pcm(sample_rate: int = 16000, seconds: float = 0.2) -> bytes:
    t = np.linspace(0, seconds, int(sample_rate * seconds), endpoint=False)
    signal = (0.25 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
    return signal.tobytes()


def _make_args(output_dir, *, dry_run: bool = False):
    return SimpleNamespace(
        model="tiny",
        device="cpu",
        language="auto",
        port=9000,
        max_seconds=30.0,
        output_dir=output_dir,
        dry_run=dry_run,
    )


def test_save_recording_writes_valid_wav_and_json(tmp_path):
    pcm = _tone_pcm()
    capture = {"sample_rate": 16000, "duration_seconds": 0.2, "overflow_blocks": 0}
    audio_path, metadata = save_recording(pcm, capture, tmp_path)

    assert audio_path.is_file()
    with wave.open(str(audio_path), "rb") as reader:
        assert reader.getnchannels() == 1
        assert reader.getsampwidth() == 2
        assert reader.getframerate() == 16000
        assert reader.readframes(reader.getnframes()) == pcm

    saved_meta = json.loads(audio_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert saved_meta["status"] == "recorded"
    assert saved_meta["sample_id"] == metadata["sample_id"]


def test_save_recording_rejects_empty_or_odd_pcm(tmp_path):
    with pytest.raises(ValueError, match="No audio"):
        save_recording(b"", {"sample_rate": 16000}, tmp_path)
    with pytest.raises(ValueError, match="Invalid"):
        save_recording(b"\x00\x01\x02", {"sample_rate": 16000}, tmp_path)


def test_process_recording_handles_silence_without_calling_asr(tmp_path):
    pcm = b"\x00\x00" * 1600
    audio_path, metadata = save_recording(pcm, {"sample_rate": 16000, "duration_seconds": 0.1}, tmp_path)
    model = FakeModel()

    result = process_recording(model, audio_path, pcm, metadata, _make_args(tmp_path, dry_run=True))
    assert result["status"] == "silent"
    assert model.calls == 0
    assert audio_path.with_suffix(".txt").read_text(encoding="utf-8") == ""


def test_process_recording_normalizes_and_preserves_on_osc_error(tmp_path):
    pcm = _tone_pcm()
    audio_path, metadata = save_recording(pcm, {"sample_rate": 16000, "duration_seconds": 0.2}, tmp_path)
    model = FakeModel(text="Hello World", language="en")

    def failing_sender(*args, **kwargs):
        raise OSError("network down")

    with pytest.raises(OSError, match="network down"):
        process_recording(
            model,
            audio_path,
            pcm,
            metadata,
            _make_args(tmp_path, dry_run=False),
            convert_transcript=str.lower,
            sender=failing_sender,
        )

    assert audio_path.is_file()
    assert audio_path.with_suffix(".txt").read_text(encoding="utf-8") == "hello world"
    saved_meta = json.loads(audio_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert saved_meta["status"] == "failed"
    assert saved_meta["raw_transcript"] == "Hello World"
    assert saved_meta["transcript"] == "hello world"


def test_run_loop_records_and_transcribes_then_quits(tmp_path):
    pcm = _tone_pcm()
    model = FakeModel(text="testing loop", language="en")
    sent = []

    def fake_sender(text, port=9000, send=False, dry_run=False):
        sent.append((text, port, send, dry_run))
        return {"text": text, "truncated": False, "dry_run": dry_run}

    responses = iter(["", "", "q"])
    run_loop(
        model,
        _make_args(tmp_path, dry_run=False),
        (0, "Mock Mic", 16000),
        prompt=lambda _: next(responses),
        recorder_factory=lambda *a, **kw: FakeRecorder(*a, pcm=pcm, **kw),
        sender=fake_sender,
    )
    assert sent == [("testing loop", 9000, True, False)]
