"""Unit tests for UTF-16 caption formatting and OSC chatbox dispatch."""
from __future__ import annotations

import pytest

from vrchat_whisper_osc.osc import ADDRESS, prepare_caption, send_caption


class FakeOSCClient:
    def __init__(self, host: str, port: int, *, fail: bool = False):
        self.host = host
        self.port = port
        self.fail = fail
        self.sent: list[tuple[str, list]] = []
        self.closed = False

    def send_message(self, address: str, payload: list) -> None:
        if self.fail:
            raise OSError("UDP send failed")
        self.sent.append((address, payload))

    def close(self) -> None:
        self.closed = True


def test_prepare_caption_normalizes_whitespace():
    text, truncated = prepare_caption("  hello \n\t  world  ")
    assert text == "hello world"
    assert truncated is False


def test_prepare_caption_rejects_empty_and_invalid_limit():
    with pytest.raises(ValueError, match="No text"):
        prepare_caption("   \n\t ")
    with pytest.raises(ValueError, match="at least 2"):
        prepare_caption("hi", limit=1)


def test_prepare_caption_respects_utf16_code_units_and_surrogate_pairs():
    exact = "a" * 144
    text, truncated = prepare_caption(exact)
    assert text == exact
    assert truncated is False

    # Emoji uses 2 UTF-16 code units (surrogate pair); 73 emojis = 146 units > 144.
    emojis = "\U0001F600" * 73
    short, truncated = prepare_caption(emojis)
    assert truncated is True
    assert short.endswith("\u2026")
    assert len(short.encode("utf-16-le")) // 2 <= 144


def test_send_caption_dry_run_skips_network():
    called = False

    def factory(host, port):
        nonlocal called
        called = True
        return FakeOSCClient(host, port)

    result = send_caption("hello vrchat", port=9000, send=True, dry_run=True, client_factory=factory)
    assert called is False
    assert result["dry_run"] is True
    assert result["send_immediately"] is True
    assert result["address"] == ADDRESS


def test_send_caption_dispatches_and_closes_client():
    clients: list[FakeOSCClient] = []

    def factory(host, port):
        client = FakeOSCClient(host, port)
        clients.append(client)
        return client

    result = send_caption("test caption", port=9001, send=False, dry_run=False, client_factory=factory)
    assert len(clients) == 1
    assert clients[0].port == 9001
    assert clients[0].sent == [(ADDRESS, ["test caption", False, False])]
    assert clients[0].closed is True
    assert result["dry_run"] is False


def test_send_caption_closes_client_on_error_and_validates_port():
    clients: list[FakeOSCClient] = []

    def failing_factory(host, port):
        client = FakeOSCClient(host, port, fail=True)
        clients.append(client)
        return client

    with pytest.raises(OSError, match="UDP send failed"):
        send_caption("hello", client_factory=failing_factory)
    assert clients[0].closed is True

    with pytest.raises(ValueError, match="Port"):
        send_caption("hello", port=0, dry_run=True)
    with pytest.raises(ValueError, match="Port"):
        send_caption("hello", port=70000, dry_run=True)
