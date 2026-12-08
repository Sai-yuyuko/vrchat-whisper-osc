"""Whisper -> local VRChat OSC chatbox. Preview by default; --send sends immediately."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from pythonosc.udp_client import SimpleUDPClient

ADDRESS = "/chatbox/input"
HOST = "127.0.0.1"
DEFAULT_MODEL = "tiny"
DEFAULT_LIMIT = 144


def prepare_caption(text: str, limit: int = DEFAULT_LIMIT) -> tuple[str, bool]:
    """Normalize whitespace and truncate to VRChat's 144 UTF-16 code-unit limit."""
    if limit < 2:
        raise ValueError("Caption limit must be at least 2 UTF-16 code units.")
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        raise ValueError("No text to send.")
    if len(normalized.encode("utf-16-le")) // 2 <= limit:
        return normalized, False
    output: list[str] = []
    units = 0
    for char in normalized:
        size = len(char.encode("utf-16-le")) // 2
        if units + size > limit - 1:
            break
        output.append(char)
        units += size
    return "".join(output).rstrip() + "\u2026", True


def send_caption(
    text: str,
    port: int = 9000,
    send: bool = False,
    dry_run: bool = False,
    *,
    host: str = HOST,
    client_factory=SimpleUDPClient,
) -> dict:
    """Send a caption to VRChat's local OSC chatbox endpoint."""
    caption, truncated = prepare_caption(text)
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535.")
    payload = [caption, bool(send), False]
    result = {
        "host": host,
        "port": port,
        "address": ADDRESS,
        "text": caption,
        "send_immediately": bool(send),
        "notification_sound": False,
        "truncated": truncated,
        "dry_run": bool(dry_run),
    }
    if not dry_run:
        client = client_factory(host, port)
        try:
            client.send_message(ADDRESS, payload)
        finally:
            if hasattr(client, "close"):
                client.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    text_parser = subparsers.add_parser("text", help="Test the chatbox with typed text")
    text_parser.add_argument("text", nargs="?", default="Whisper caption test: Hello!")

    audio_parser = subparsers.add_parser(
        "audio", help="Transcribe an audio file and send the transcript to the chatbox"
    )
    audio_parser.add_argument("audio", type=Path)
    audio_parser.add_argument("--model", default=DEFAULT_MODEL, help="Whisper model name or local path")
    audio_parser.add_argument("--model-dir", type=Path, default=Path("models"))
    audio_parser.add_argument("--local-only", action="store_true", help="Do not download models from Hugging Face")
    audio_parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    audio_parser.add_argument("--language", choices=("auto", "en", "zh", "ja"), default="auto")

    for command_parser in (text_parser, audio_parser):
        command_parser.add_argument(
            "--send",
            action="store_true",
            help="Send immediately; default only opens and populates the VRChat chatbox keyboard",
        )
        command_parser.add_argument("--dry-run", action="store_true", help="Print payload without sending OSC")
        command_parser.add_argument("--port", type=int, default=9000)

    args = parser.parse_args()
    try:
        if args.command == "text":
            text = args.text
        else:
            if not args.audio.is_file():
                raise ValueError(f"Audio file not found: {args.audio}")
            from faster_whisper import WhisperModel

            model = WhisperModel(
                args.model,
                device=args.device,
                compute_type="float16" if args.device == "cuda" else "int8",
                download_root=str(args.model_dir),
                local_files_only=args.local_only,
            )
            segments, info = model.transcribe(
                str(args.audio),
                language=None if args.language == "auto" else args.language,
                condition_on_previous_text=False,
            )
            text = " ".join(segment.text.strip() for segment in segments).strip()
            print("Full transcript:", text)
            print("Detected language:", info.language)
        result = send_caption(text, port=args.port, send=args.send, dry_run=args.dry_run)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.dry_run:
            print("Dry run: no OSC datagram was sent.")
        else:
            print("OSC datagram sent. Check VRChat to confirm display; UDP has no delivery acknowledgement.")
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
