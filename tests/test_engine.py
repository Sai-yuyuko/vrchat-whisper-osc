"""Unit tests for the threaded CaptionEngine state machine."""
from __future__ import annotations

import queue
from types import SimpleNamespace

import numpy as np

from vrchat_whisper_osc.engine import CaptionEngine


class FakeModel:
    def transcribe(self, audio_path, **kwargs):
        return [SimpleNamespace(text="engine test")], SimpleNamespace(language="en")


class FakeRecorder:
    def __init__(self, device, name, rate, max_seconds=30):
        self.rate = rate
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True
        t = np.linspace(0, 0.1, int(self.rate * 0.1), endpoint=False)
        pcm = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2").tobytes()
        return pcm, {
            "sample_rate": self.rate,
            "channels": 1,
            "sample_width_bytes": 2,
            "duration_seconds": 0.1,
            "overflow_blocks": 0,
            "source": "microphone",
        }


def _wait_for_event(engine: CaptionEngine, target_kind: str, target_value=None, timeout: float = 3.0):
    seen = []
    while True:
        kind, data = engine.events.get(timeout=timeout)
        seen.append((kind, data))
        if kind == target_kind and (target_value is None or data == target_value):
            return data, seen


def test_engine_load_record_and_transcribe(tmp_path):
    sent = []

    def fake_sender(text, port=9000, send=False, dry_run=False):
        sent.append((text, port, dry_run))
        return {"text": text, "truncated": False, "dry_run": dry_run}

    engine = CaptionEngine(
        model_name="tiny",
        device="cpu",
        output_dir=tmp_path,
        normalize_zh=False,
        model_loader=lambda _: FakeModel(),
        recorder_factory=FakeRecorder,
        microphone_resolver=lambda _: (0, "Fake Mic", 16000),
        sender=fake_sender,
    )

    engine.load()
    _wait_for_event(engine, "ready")
    assert engine.state == "idle"

    engine.start(input_device=0, language="en", auto_send=True)
    _wait_for_event(engine, "state", "recording")

    engine.stop(cancel=False)
    result, _ = _wait_for_event(engine, "result")
    assert result["transcript"] == "engine test"
    assert result["status"] == "osc_sent"
    assert sent == [("engine test", 9000, False)]
    assert engine.state == "idle"


def test_engine_cancel_and_close(tmp_path):
    engine = CaptionEngine(
        model_name="tiny",
        device="cpu",
        output_dir=tmp_path,
        normalize_zh=False,
        model_loader=lambda _: FakeModel(),
        recorder_factory=FakeRecorder,
        microphone_resolver=lambda _: (0, "Fake Mic", 16000),
    )

    engine.load()
    _wait_for_event(engine, "ready")

    engine.start()
    _wait_for_event(engine, "state", "recording")

    engine.stop(cancel=True)
    _wait_for_event(engine, "cancelled")
    assert engine.state == "idle"

    engine.close()
    _wait_for_event(engine, "state", "closed")
    assert engine.closing.is_set()


def test_engine_import_audio_dry_run(tmp_path):
    sent = []

    def fake_sender(text, port=9000, send=False, dry_run=False):
        sent.append((text, dry_run))
        return {"text": text, "truncated": False, "dry_run": dry_run}

    fake_audio = (0.2 * np.sin(2 * np.pi * 440 * np.linspace(0, 0.1, 1600))).astype(np.float32)
    engine = CaptionEngine(
        model_name="tiny",
        device="cpu",
        output_dir=tmp_path,
        normalize_zh=False,
        model_loader=lambda _: FakeModel(),
        audio_decoder=lambda _: fake_audio,
        sender=fake_sender,
    )

    engine.load()
    _wait_for_event(engine, "ready")

    engine.import_audio(tmp_path / "sample.wav", language="en", auto_send=False)
    result, _ = _wait_for_event(engine, "result")
    assert result["status"] == "transcribed_dry_run"
    assert sent == [("engine test", True)]


def test_engine_load_error_recovers(tmp_path):
    attempts = 0

    def flaky_loader(_):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("model missing")
        return FakeModel()

    engine = CaptionEngine(
        model_name="tiny",
        device="cpu",
        output_dir=tmp_path,
        normalize_zh=False,
        model_loader=flaky_loader,
    )

    engine.load()
    err, _ = _wait_for_event(engine, "error")
    assert "model missing" in str(err)
    assert engine.state == "error"

    engine.load()
    _wait_for_event(engine, "ready")
    assert engine.state == "idle"
