"""Offline / air-gap smoke test.

Proves the minimal air-gapped track (``[proxy,code,anyllm]``, no ``[ml]``)
compresses a JSON tool payload with all outbound network blocked — the
guarantee the air-gapped deployment guide depends on. SmartCrusher (the Rust
core) handles JSON arrays with no model and no network; the ML text path
(Kompress) is disabled here, exactly as it is on the minimal track.

If a dependency ever introduces a network call on this path, the
``no_network`` fixture turns it into a hard failure instead of a silent
regression of the offline guarantee.
"""

from __future__ import annotations

import json
import socket

import pytest

_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


@pytest.fixture
def no_network(monkeypatch):
    """Block all outbound network while leaving loopback usable."""
    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect

    def guarded_getaddrinfo(host, *args, **kwargs):
        if host in _LOOPBACK_HOSTS:
            return real_getaddrinfo(host, *args, **kwargs)
        raise OSError(f"network disabled (air-gap test): getaddrinfo({host!r})")

    def guarded_connect(self, address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) else address
        if host in _LOOPBACK_HOSTS:
            return real_connect(self, address, *args, **kwargs)
        raise OSError(f"network disabled (air-gap test): connect({host!r})")

    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    # Keep any stray tiktoken vocab fetch from stalling the test: it should be
    # blocked by the socket guard and fall back to token estimation quickly.
    monkeypatch.setenv("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "2")


def _large_json_tool_messages() -> list[dict]:
    """A 400-row JSON tool result — well over SmartCrusher's crush thresholds."""
    return [
        {"role": "user", "content": "List the open incidents."},
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": json.dumps(
                [
                    {"id": i, "status": "ok", "latency_ms": i, "note": "routine"}
                    for i in range(400)
                ]
            ),
        },
    ]


def test_network_block_fixture_has_teeth(no_network):
    """Sanity check: the fixture genuinely blocks outbound connections."""
    with pytest.raises(OSError):
        socket.getaddrinfo("huggingface.co", 443)


def test_minimal_track_compresses_json_without_network(no_network):
    """SmartCrusher compresses a JSON tool payload with the network cut off."""
    from headroom import OpenAIProvider
    from headroom.transforms import TransformPipeline
    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

    messages = _large_json_tool_messages()
    original_tool_chars = len(messages[1]["content"])

    router = ContentRouter(config=ContentRouterConfig(enable_kompress=False))
    pipeline = TransformPipeline(transforms=[router], provider=OpenAIProvider())

    result = pipeline.apply(messages, "gpt-4o", model_limit=100_000)

    # Real compression happened, entirely offline.
    assert result.tokens_after < result.tokens_before

    # The tool payload shrank; the user's question is preserved verbatim.
    tool_msg = next(m for m in result.messages if m.get("role") == "tool")
    assert len(str(tool_msg["content"])) < original_tool_chars
    user_msg = next(m for m in result.messages if m.get("role") == "user")
    assert user_msg["content"] == "List the open incidents."
