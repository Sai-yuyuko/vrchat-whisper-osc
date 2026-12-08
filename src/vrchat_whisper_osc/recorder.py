"""Press Enter to record, Enter to stop, transcribe with Whisper, and send to VRChat OSC."""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from vrchat_whisper_osc.osc import DEFAULT_MODEL, send_caption


def _import_sounddevice():
    import sounddevice as sd
    return sd


def list_microphones() -> None:
    sd = _import_sounddevice()
    default = sd.default.device[0]
    hostapis = sd.query_hostapis()
    print("Available input devices (* marks the current default):")
    for index, info in enumerate(sd.query_devices()):
        if info["max_input_channels"]:
            marker = "*" if index == default else " "
            host = hostapis[info["hostapi"]]["name"]
            print(f"{marker} {index:2d}: {info['name']} [{host}]")


def resolve_microphone(index: int | None = None) -> tuple[int, str, int]:
    sd = _import_sounddevice()
    if index is None:
        index = int(sd.default.device[0])
    if index < 0:
        raise ValueError("No default microphone found. Connect a device and try again.")
    info = sd.query_devices(index, kind="input")
    # Record at a rate supported by the device; Whisper resamples the WAV.
    native = int(round(info["default_samplerate"]))
    last_error = None
    for rate in dict.fromkeys((native, 48000, 44100, 16000)):
        try:
            sd.check_input_settings(device=index, channels=1, dtype="int16", samplerate=rate)
            return index, info["name"], rate
        except sd.PortAudioError as error:
            last_error = error
    raise ValueError(f"The microphone does not support the required audio format: {last_error}")


class MicrophoneRecorder:
    """Read PCM audio in a worker thread to keep the audio callback free of file I/O."""

    def __init__(self, device: int, device_name: str, sample_rate: int, max_seconds: float = 30.0):
        self.device = device
        self.device_name = device_name
        self.sample_rate = sample_rate
        self.max_frames = int(sample_rate * max_seconds)
        self._stop = threading.Event()
        self._chunks: list[bytes] = []
        self._stream = None
        self._thread: threading.Thread | None = None
        self._error: Exception | None = None
        self._overflow_blocks = 0
        self._limit_reached = False

    def start(self) -> None:
        sd = _import_sounddevice()
        self._stream = sd.RawInputStream(
            device=self.device,
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=1024,
        )
        try:
            self._stream.start()
        except BaseException:
            self._stream.close()
            raise
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        frames = 0
        try:
            while not self._stop.is_set() and frames < self.max_frames:
                block, overflow = self._stream.read(min(1024, self.max_frames - frames))
                data = bytes(block)
                self._chunks.append(data)
                frames += len(data) // 2
                self._overflow_blocks += int(overflow)
            if frames >= self.max_frames and not self._stop.is_set():
                self._limit_reached = True
                print("\nMaximum recording duration reached; recording stopped. Press Enter to transcribe.", flush=True)
        except Exception as error:
            if not self._stop.is_set():
                self._error = error
                print(f"\nMicrophone error occurred; press Enter for details: {error}", flush=True)
        finally:
            self._stream.stop(ignore_errors=True)

    def stop(self) -> tuple[bytes, dict]:
        self._stop.set()
        try:
            if self._thread is not None:
                self._thread.join(timeout=2)
                if self._thread.is_alive():
                    self._stream.abort(ignore_errors=True)
                    self._thread.join(timeout=2)
                if self._thread.is_alive():
                    raise RuntimeError(
                        "The microphone did not stop in time. Close the app and reconnect the device."
                    )
        finally:
            if self._stream is not None:
                self._stream.close(ignore_errors=True)
        if self._error is not None:
            raise RuntimeError(f"Recording failed: {self._error}")
        pcm = b"".join(self._chunks)
        return pcm, {
            "input_device": self.device,
            "input_device_name": self.device_name,
            "sample_rate": self.sample_rate,
            "channels": 1,
            "sample_width_bytes": 2,
            "duration_seconds": len(pcm) / (2 * self.sample_rate),
            "overflow_blocks": self._overflow_blocks,
            "limit_reached": self._limit_reached,
            "source": "microphone",
        }


def write_metadata(path: Path, metadata: dict) -> None:
    """Atomically write recording metadata to JSON."""
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def save_recording(pcm: bytes, capture: dict, output_dir: Path) -> tuple[Path, dict]:
    """Persist mono 16-bit PCM audio as a WAV file alongside its initial metadata JSON."""
    if not pcm:
        raise ValueError("No audio recorded. Wait a moment before stopping the recording.")
    if len(pcm) % 2:
        raise ValueError("Invalid recording data length.")
    created = datetime.now(timezone.utc)
    stem = created.strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:6]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_path = output_dir / f"{stem}.wav"
    with audio_path.open("xb") as handle:
        with wave.open(handle, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(capture["sample_rate"])
            writer.writeframes(pcm)
    metadata = {
        "sample_id": stem,
        "created_at_utc": created.isoformat(),
        "audio_file": str(audio_path),
        "capture": capture,
        "status": "recorded",
    }
    write_metadata(audio_path.with_suffix(".json"), metadata)
    return audio_path, metadata


def process_recording(
    model,
    audio_path: Path,
    pcm: bytes,
    metadata: dict,
    args,
    *,
    convert_transcript=None,
    sender=send_caption,
) -> dict:
    """Transcribe a saved WAV and send to OSC; preserve WAV and transcript even on OSC failure."""
    metadata.update({
        "model": str(args.model),
        "device": args.device,
        "compute_type": "float16" if args.device == "cuda" else "int8",
        "language_setting": args.language,
        "vad_filter": True,
        "condition_on_previous_text": False,
    })
    try:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        metadata["rms"] = float(np.sqrt(np.mean(samples * samples)))
        metadata["peak"] = float(np.max(np.abs(samples)))
        if metadata["peak"] == 0:
            metadata.update(status="silent", transcript="", asr_seconds=0.0)
            audio_path.with_suffix(".txt").write_text("", encoding="utf-8")
            print("Recording is completely silent; no caption sent. Check your microphone or mute switch.")
            return metadata
        if metadata["rms"] < 0.001:
            print("Note: recording level is very low; check microphone gain if accuracy is poor.")
        print("Transcribing...", flush=True)
        started = time.perf_counter()
        segments, info = model.transcribe(
            str(audio_path),
            language=None if args.language == "auto" else args.language,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        metadata.update({
            "detected_language": info.language,
            "asr_seconds": round(time.perf_counter() - started, 4),
        })
        if convert_transcript is not None:
            metadata["raw_transcript"] = text
            text = convert_transcript(text)
        metadata["transcript"] = text
        audio_path.with_suffix(".txt").write_text(text, encoding="utf-8")
        if not text:
            metadata["status"] = "no_speech"
            print("No speech detected; no caption sent. Recording preserved.")
            return metadata
        print(f"Transcript: {text}", flush=True)
        metadata["caption"] = sender(text, port=args.port, send=True, dry_run=args.dry_run)
        metadata["status"] = "transcribed_dry_run" if args.dry_run else "osc_sent"
        if args.dry_run:
            print("Dry run: transcript saved without sending OSC.")
        else:
            print("Caption sent. Check VRChat to confirm display.")
        if metadata["caption"]["truncated"]:
            print("Chatbox text was shortened; full transcript is saved in the TXT file.")
        return metadata
    except Exception as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_metadata(audio_path.with_suffix(".json"), metadata)


def clear_pending_keys() -> None:
    """Discard Enter presses buffered while ASR was busy; piped input remains intact."""
    if os.name == "nt" and sys.stdin.isatty():
        import msvcrt

        while msvcrt.kbhit():
            msvcrt.getwch()


def run_loop(model, args, microphone, prompt=input, recorder_factory=MicrophoneRecorder, sender=send_caption) -> None:
    while True:
        try:
            command = prompt("\nPress Enter to start recording, or enter 'q' to quit: ").strip().lower()
        except EOFError:
            return
        if command in ("q", "quit", "exit"):
            return
        if command:
            print("Press Enter to start, or enter 'q' to quit.")
            continue
        recorder = recorder_factory(*microphone, max_seconds=args.max_seconds)
        try:
            recorder.start()
            try:
                command = prompt("[Recording] Speak now, then press Enter to stop (or 'q' to cancel): ").strip().lower()
            finally:
                pcm, capture = recorder.stop()
            if command in ("q", "quit", "exit"):
                print("Recording cancelled.")
                return
            audio_path, metadata = save_recording(pcm, capture, args.output_dir)
            print(f"Saved recording: {audio_path.name} ({capture['duration_seconds']:.1f} s)")
            try:
                process_recording(model, audio_path, pcm, metadata, args, sender=sender)
            except Exception as error:
                print(f"Processing failed: {error}\nOriginal recording preserved at: {audio_path}")
            if capture["overflow_blocks"]:
                print("Note: audio buffer overflow occurred; consider recording again.")
        except EOFError:
            print("\nInput stream ended; recording stopped.")
            return
        except (ValueError, OSError, RuntimeError) as error:
            print(f"Error: {error}")
        clear_pending_keys()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-devices", action="store_true", help="List available input microphones")
    parser.add_argument("--input-device", type=int, help="Microphone device ID")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Whisper model name or local path")
    parser.add_argument("--model-dir", type=Path, default=Path("models"), help="Model cache directory")
    parser.add_argument("--local-only", action="store_true", help="Load model from local cache only")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--language", choices=("auto", "en", "zh", "ja"), default="auto")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--output-dir", type=Path, default=Path("recordings"))
    parser.add_argument("--dry-run", action="store_true", help="Save recordings/transcripts without sending OSC")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535.")
    if not 0.5 <= args.max_seconds <= 120:
        parser.error("Maximum recording duration must be between 0.5 and 120 seconds.")
    try:
        if args.list_devices:
            list_microphones()
            return
        microphone = resolve_microphone(args.input_device)
        print("VRChat Whisper Voice Captions")
        print(f"Microphone: {microphone[1]} (device {microphone[0]}, {microphone[2]} Hz)")
        print(f"Saving recordings and transcripts to: {args.output_dir}")
        print("Press Enter in this terminal to record. Wait for transcription to finish before the next sentence.")
        print("Loading Whisper model (loaded once per session)...", flush=True)
        from faster_whisper import WhisperModel

        model = WhisperModel(
            args.model,
            device=args.device,
            compute_type="float16" if args.device == "cuda" else "int8",
            download_root=str(args.model_dir),
            local_files_only=args.local_only,
        )
        print("Model ready.", flush=True)
        run_loop(model, args, microphone)
    except KeyboardInterrupt:
        print("\nStopped.")
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Startup failed: {error}", file=sys.stderr)
        print("Run with --list-devices to inspect microphones, and pass --input-device to select one.", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
