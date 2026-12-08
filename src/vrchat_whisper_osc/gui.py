"""Button-based VRChat Whisper captioning desktop window."""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, ttk
from tkinter.scrolledtext import ScrolledText

from vrchat_whisper_osc.engine import CaptionEngine
from vrchat_whisper_osc.osc import DEFAULT_MODEL, send_caption

LANGUAGE_MAP = {
    "Auto-detect": "auto",
    "English": "en",
    "Chinese": "zh",
    "Japanese": "ja",
}


def configure_logs(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    stream = (log_dir / "gui.log").open("a", encoding="utf-8", buffering=1)
    sys.stdout = stream
    sys.stderr = stream


def _open_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        os.startfile(str(path))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


class CaptionApp:
    def __init__(self, root: tk.Tk, engine: CaptionEngine | None = None, auto_load: bool = True):
        self.root = root
        self.engine = engine or CaptionEngine()
        self.last_text = ""
        self.record_started: float | None = None
        self.device_ids: list[int] = []

        self.status = tk.StringVar(value="Loading speech recognition model...")
        self.timer = tk.StringVar(value="00:00")
        self.language = tk.StringVar(value="Auto-detect")
        self.auto_send = tk.BooleanVar(value=True)
        self.details = tk.StringVar(value="Recordings and full transcripts are saved automatically.")

        self.root.title("VRC Voice Captions")
        self.root.geometry("850x680")
        self.root.minsize(760, 620)
        self.root.configure(bg="#f4f6fb")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f4f6fb")
        style.configure("TLabel", background="#f4f6fb", foreground="#263249", font=("Segoe UI", 10))
        style.configure("TButton", font=("Segoe UI", 10), padding=(10, 7))
        style.configure("TCheckbutton", background="#f4f6fb", font=("Segoe UI", 10))
        style.configure("TCombobox", padding=5, font=("Segoe UI", 10))
        style.configure("Horizontal.TProgressbar", background="#2563eb", troughcolor="#e3e9f3")

        frame = ttk.Frame(root, padding=(28, 22))
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(6, weight=1)

        ttk.Label(frame, text="VRC Voice Captions", font=("Segoe UI", 22, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(
            frame,
            text="Speak a sentence and display it as a caption in VRChat.",
            foreground="#65728b",
        ).grid(row=1, column=0, sticky="w", pady=(3, 18))

        settings = ttk.Frame(frame)
        settings.grid(row=2, column=0, sticky="ew")
        settings.columnconfigure(1, weight=1)

        ttk.Label(settings, text="Microphone").grid(row=0, column=0, sticky="w", padx=(0, 12))
        self.microphone = ttk.Combobox(settings, state="readonly", width=52)
        self.microphone.grid(row=0, column=1, sticky="ew")
        self.refresh_button = ttk.Button(settings, text="Refresh", command=self.refresh_microphones)
        self.refresh_button.grid(row=0, column=2, padx=(8, 0))

        ttk.Label(settings, text="Language").grid(row=1, column=0, sticky="w", padx=(0, 12), pady=10)
        self.language_box = ttk.Combobox(
            settings,
            textvariable=self.language,
            state="readonly",
            values=tuple(LANGUAGE_MAP.keys()),
            width=15,
        )
        self.language_box.grid(row=1, column=1, sticky="w", pady=10)

        self.auto_box = ttk.Checkbutton(
            settings, text="Automatically send captions to VRChat", variable=self.auto_send
        )
        self.auto_box.grid(row=2, column=1, sticky="w", pady=(0, 14))

        controls = ttk.Frame(frame)
        controls.grid(row=3, column=0, sticky="ew")
        controls.columnconfigure(0, weight=1)

        self.record_button = tk.Button(
            controls,
            text="Loading model...",
            command=self.toggle_record,
            font=("Segoe UI", 16, "bold"),
            fg="white",
            bg="#2563eb",
            activebackground="#1d4ed8",
            activeforeground="white",
            disabledforeground="#e4eaf4",
            relief="flat",
            borderwidth=0,
            padx=24,
            pady=15,
            cursor="hand2",
            state="disabled",
        )
        self.record_button.grid(row=0, column=0, sticky="ew")

        self.cancel_button = ttk.Button(
            controls, text="Cancel recording", command=lambda: self.engine.stop(cancel=True), state="disabled"
        )
        self.cancel_button.grid(row=0, column=1, padx=(12, 18))

        ttk.Label(controls, textvariable=self.timer, font=("Consolas", 24), foreground="#465671").grid(row=0, column=2)

        state_frame = ttk.Frame(frame)
        state_frame.grid(row=4, column=0, sticky="ew", pady=(12, 12))
        self.status_label = ttk.Label(state_frame, textvariable=self.status, foreground="#2563eb", wraplength=750)
        self.status_label.pack(anchor="w")
        self.progress = ttk.Progressbar(state_frame, mode="indeterminate")
        self.progress.pack(fill="x", pady=(8, 0))

        ttk.Label(frame, text="Transcript", font=("Segoe UI", 11, "bold")).grid(row=5, column=0, sticky="w", pady=(4, 8))
        self.transcript = ScrolledText(
            frame,
            height=7,
            wrap="word",
            font=("Segoe UI", 13),
            bg="white",
            fg="#18253b",
            relief="flat",
            borderwidth=0,
            padx=14,
            pady=12,
        )
        self.transcript.grid(row=6, column=0, sticky="nsew")
        self.transcript.configure(state="disabled")

        ttk.Label(frame, textvariable=self.details, foreground="#65728b", wraplength=750).grid(
            row=7, column=0, sticky="w", pady=(9, 12)
        )

        actions = ttk.Frame(frame)
        actions.grid(row=8, column=0, sticky="ew")
        self.import_button = ttk.Button(actions, text="Import audio", command=self.import_audio)
        self.import_button.pack(side="left")
        self.copy_button = ttk.Button(actions, text="Copy text", command=self.copy_text, state="disabled")
        self.copy_button.pack(side="left", padx=8)
        self.send_button = ttk.Button(actions, text="Send caption", command=self.send_text, state="disabled")
        self.send_button.pack(side="left")
        ttk.Button(actions, text="Open recordings", command=self.open_folder).pack(side="right")

        footer = f"Whisper {self.engine.model_name} | {self.engine.device.upper()} | Up to 30 seconds per recording"
        ttk.Label(frame, text=footer, foreground="#7e8aa0", font=("Segoe UI", 9)).grid(
            row=9, column=0, sticky="w", pady=(14, 0)
        )

        self.refresh_microphones()
        self.root.after(80, self.poll)
        if auto_load:
            self.engine.load()

    def refresh_microphones(self) -> None:
        try:
            import sounddevice as sd

            devices = sd.query_devices()
            hosts = sd.query_hostapis()
            self.device_ids = [i for i, info in enumerate(devices) if info["max_input_channels"]]
            self.microphone["values"] = [
                f"{devices[i]['name']} - {hosts[devices[i]['hostapi']]['name']}" for i in self.device_ids
            ]
            default = int(sd.default.device[0])
            if self.device_ids:
                self.microphone.current(self.device_ids.index(default) if default in self.device_ids else 0)
            else:
                self.status.set("No microphone found. Connect one and click Refresh, or import an audio file.")
        except Exception as error:
            self.status.set(f"Could not list microphones: {error}")

    def selected_language(self) -> str:
        return LANGUAGE_MAP[self.language.get()]

    def toggle_record(self) -> None:
        state = self.engine.state
        if state == "recording":
            self.engine.stop()
        elif state == "error":
            self.engine.load()
        elif state == "idle":
            selected = self.microphone.current()
            if selected < 0:
                self.show_error("Please select an available microphone first.")
                return
            self.engine.start(self.device_ids[selected], self.selected_language(), self.auto_send.get())

    def import_audio(self) -> None:
        if self.engine.state != "idle":
            return
        path = filedialog.askopenfilename(
            title="Select an audio file",
            filetypes=[("Audio files", "*.wav *.flac *.mp3 *.m4a *.ogg"), ("All files", "*.*")],
        )
        if path:
            self.engine.import_audio(path, self.selected_language(), self.auto_send.get())

    def copy_text(self) -> None:
        if self.last_text:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.last_text)
            self.status.set("Full transcript copied.")

    def send_text(self) -> None:
        if not self.last_text or self.engine.state != "idle":
            return
        try:
            result = send_caption(self.last_text, port=self.engine.port, send=True)
            suffix = " Long captions have been shortened." if result["truncated"] else ""
            self.status.set("Caption sent. Check VRChat to confirm it appears." + suffix)
        except Exception as error:
            self.show_error(str(error))

    def open_folder(self) -> None:
        _open_directory(self.engine.output_dir)

    def show_error(self, text: str) -> None:
        self.status.set(text)
        self.status_label.configure(foreground="#b42332")

    def update_state(self, state: str) -> None:
        idle = state == "idle" and not self.engine.closing.is_set()
        recording = state == "recording"
        self.microphone.configure(state="readonly" if idle else "disabled")
        self.language_box.configure(state="readonly" if idle else "disabled")
        self.refresh_button.configure(state="normal" if idle else "disabled")
        self.auto_box.configure(state="normal" if idle else "disabled")
        self.import_button.configure(state="normal" if idle else "disabled")
        self.send_button.configure(state="normal" if idle and self.last_text else "disabled")
        self.copy_button.configure(state="normal" if self.last_text else "disabled")
        self.cancel_button.configure(state="normal" if recording else "disabled")
        labels = {
            "loading": "Loading model...",
            "starting": "Opening microphone...",
            "recording": "Stop and transcribe",
            "processing": "Transcribing...",
            "stopping": "Cancelling...",
            "error": "Reload model",
        }
        self.record_button.configure(
            text=labels.get(state, "Start recording"),
            state="normal" if idle or recording or state == "error" else "disabled",
            bg="#dc3545" if recording else "#2563eb",
        )
        self.progress.stop()
        if state in ("loading", "starting", "processing", "stopping"):
            self.progress.start(12)
        self.status_label.configure(foreground="#2563eb")
        messages = {
            "loading": "Loading the model. Please wait...",
            "starting": "Opening the selected microphone...",
            "recording": "Recording. Click 'Stop and transcribe' when you finish speaking.",
            "processing": "Transcribing your audio. Please wait...",
            "stopping": "Stopping recording...",
            "idle": "Ready. Click 'Start recording' and say a sentence.",
        }
        if state in messages:
            self.status.set(messages[state])
        if recording:
            self.record_started = time.perf_counter()
        elif state != "starting":
            self.record_started = None
        if state == "closed":
            self.root.destroy()

    def display_result(self, result: dict) -> None:
        self.last_text = result.get("transcript", "")
        self.transcript.configure(state="normal")
        self.transcript.delete("1.0", "end")
        self.transcript.insert("1.0", self.last_text)
        self.transcript.configure(state="disabled")
        state = result.get("status")
        if state == "osc_sent":
            self.status.set("Caption sent. Check VRChat to confirm it appears.")
        elif state == "transcribed_dry_run":
            self.status.set("Transcription complete. Click 'Send caption' or copy the text.")
        else:
            self.status.set("No speech detected. Audio saved. Check the microphone and try again.")
        caption = result.get("caption", {})
        capture = result["capture"]
        details = f"Audio: {capture['duration_seconds']:.1f} s | Transcription: {result.get('asr_seconds', 0):.2f} s"
        if caption.get("truncated"):
            details += " | VRChat caption shortened; full transcript shown here"
        if capture.get("overflow_blocks"):
            details += " | Audio frames were dropped; consider recording again"
        self.details.set(details)
        self.send_button.configure(state="normal" if self.last_text else "disabled")
        self.copy_button.configure(state="normal" if self.last_text else "disabled")

    def poll(self) -> None:
        try:
            while True:
                kind, data = self.engine.events.get_nowait()
                if kind == "state":
                    self.update_state(str(data))
                    if data == "closed":
                        return
                elif kind == "result":
                    self.display_result(data)  # type: ignore[arg-type]
                elif kind == "error":
                    self.show_error(str(data))
                elif kind == "cancelled":
                    self.status.set("Recording cancelled. You can record again.")
                elif kind == "preserved":
                    self.details.set(f"Original recording preserved: {data}")
                elif kind == "saved":
                    self.details.set("Audio saved. Transcribing...")
        except queue.Empty:
            pass
        if self.record_started is not None:
            seconds = int(time.perf_counter() - self.record_started)
            self.timer.set(f"{seconds // 60:02d}:{seconds % 60:02d}")
            self.engine.poll_recording_finished()
        if self.engine.closing.is_set():
            self.status.set("Finishing the current task. The window will close when done...")
        self.root.after(80, self.poll)

    def close(self) -> None:
        self.record_button.configure(state="disabled")
        self.engine.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Whisper model name or local path")
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--output-dir", type=Path, default=Path("recordings"))
    parser.add_argument("--log-dir", type=Path, default=None, help="Optional directory to redirect GUI logs")
    parser.add_argument("--check", action="store_true", help="Create window headlessly, print status JSON, and exit")
    args = parser.parse_args()

    if args.log_dir is not None:
        configure_logs(args.log_dir)

    engine = CaptionEngine(
        model_name=args.model,
        model_dir=args.model_dir,
        device=args.device,
        local_files_only=args.local_only,
        port=args.port,
        output_dir=args.output_dir,
    )
    root = tk.Tk()
    app = CaptionApp(root, engine=engine, auto_load=not args.check)
    if args.check:
        root.withdraw()
        root.update_idletasks()
        result = {
            "tk": tk.TkVersion,
            "title": root.title(),
            "microphone_count": len(app.device_ids),
            "record_button": app.record_button["text"],
            "gui_created": True,
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        root.destroy()
        return
    try:
        root.mainloop()
    except Exception:
        if args.log_dir is not None:
            args.log_dir.mkdir(parents=True, exist_ok=True)
            with (args.log_dir / "gui-crash.log").open("a", encoding="utf-8") as crash:
                traceback.print_exc(file=crash)
        raise


if __name__ == "__main__":
    main()
