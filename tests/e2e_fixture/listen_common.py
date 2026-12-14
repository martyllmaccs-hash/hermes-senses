"""Shared setup for the listen-trial tiers (FIXTURE: synthetic WAV, blank home, simulated provider).

* :func:`synth_wav` writes a synthetic tone WAV (stdlib only), optionally with a metadata LIST chunk.
* :class:`CodexRedirect` makes the REAL route usable offline: Hermes and the SDK build requests for
  ``https://chatgpt.com/backend-api/codex`` exactly as on the subscription route (provider ``openai-codex``,
  Codex-backend preflight branches), and this redirect rewrites only that host to the loopback fixture server at
  ``httpx.Client.send``. Every other non-loopback host is refused. No byte leaves the machine.
* :func:`desktop_turn` runs a turn the way ``tui_gateway/prompt_turn.py:_invoke_agent`` does: Desktop's per-turn
  notes are prepended to the model input with the installed ``_prepend_note``, ``persist_user_message`` is the
  typed text and ``task_id`` is the session key.
"""

from __future__ import annotations

import math
import os
import shutil
import struct
import wave
from pathlib import Path
from typing import Any, Optional

from tests import harness

REPO = harness.REPO
LISTEN_SRC = REPO / "tests" / "fixtures" / "legacy"
LISTEN_KEY = "senses_listen"
CODEX_URL = "https://chatgpt.com/backend-api/codex"
MODEL = "gpt-6.3-astra"
LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def synth_wav(path: Path, *, seconds: float = 1.0, rate: int = 16000, channels: int = 1, freq: float = 440.0,
              list_chunk: Optional[bytes] = None) -> Path:
    frames = int(seconds * rate)
    pcm = b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * freq * i / rate))) * channels
                   for i in range(frames))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    if list_chunk is not None:                   # append a metadata chunk (e.g. INFO tags) and fix the RIFF size
        data = path.read_bytes()
        chunk = b"LIST" + struct.pack("<I", len(list_chunk)) + list_chunk + (b"\0" if len(list_chunk) & 1 else b"")
        data = data + chunk
        data = data[:4] + struct.pack("<I", len(data) - 8) + data[8:]
        path.write_bytes(data)
    return path


def setup_home(label: str, *, enable: bool = True, main_plugin: bool = False) -> Path:
    home = harness.fresh_home(label)
    os.environ["HERMES_DUMP_REQUESTS"] = "1"          # leak canary: Hermes' own request dumps must stay clean
    os.environ.pop("HERMES_SENSES_FIXTURE_ROUTE", None)
    shutil.copytree(LISTEN_SRC, home / "plugins" / LISTEN_KEY, ignore=shutil.ignore_patterns("__pycache__"))
    enabled = [LISTEN_KEY] if enable else []
    if main_plugin:
        shutil.copytree(harness.PLUGIN_SRC, home / "plugins" / harness.PLUGIN_KEY,
                        ignore=shutil.ignore_patterns("__pycache__"))
        enabled.append(harness.PLUGIN_KEY)
    body = "".join(f"    - {k}\n" for k in enabled)
    (home / "config.yaml").write_text("plugins:\n  enabled:\n" + body if enabled else "plugins:\n  enabled: []\n")
    harness.ensure_hermes_importable()
    return home


class CodexRedirect:
    """Rewrite requests for chatgpt.com to the loopback fixture (sync and async httpx); refuse other hosts."""

    def __init__(self, fixture_base: str) -> None:
        import httpx
        self.target = httpx.URL(fixture_base)
        self.redirected = 0
        self.refused: list[str] = []
        self._saved: Any = None

    def _rewrite(self, request: Any) -> Any:
        import httpx
        host = request.url.host
        if host in LOOPBACK:
            return request
        if host != "chatgpt.com":
            self.refused.append(host)
            raise httpx.ConnectError(f"test redirect: refusing non-loopback host {host}")
        self.redirected += 1
        url = request.url.copy_with(scheme=self.target.scheme, host=self.target.host, port=self.target.port)
        return httpx.Request(request.method, url, headers=request.headers, content=request.read(),
                             extensions=request.extensions)

    def __enter__(self) -> "CodexRedirect":
        """Rewrite at the top of ``send`` (Hermes' own event hooks - zstd compression of Codex bodies - and its
        zstd-replay client subclass still run), and serve loopback URLs from a direct transport: Hermes builds the
        chatgpt.com client with the test's dead egress proxy, which must not apply to the loopback fixture."""
        import httpx
        sync_send, async_send = httpx.Client.send, httpx.AsyncClient.send
        sync_pick, async_pick = httpx.Client._transport_for_url, httpx.AsyncClient._transport_for_url
        direct, adirect = httpx.HTTPTransport(), httpx.AsyncHTTPTransport()
        me = self

        def send(client: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
            return sync_send(client, me._rewrite(request), *args, **kwargs)

        async def asend(client: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
            return await async_send(client, me._rewrite(request), *args, **kwargs)

        def pick(client: Any, url: Any) -> Any:
            return direct if url.host in LOOPBACK else sync_pick(client, url)

        def apick(client: Any, url: Any) -> Any:
            return adirect if url.host in LOOPBACK else async_pick(client, url)
        self._saved = (sync_send, async_send, sync_pick, async_pick)
        httpx.Client.send, httpx.AsyncClient.send = send, asend   # type: ignore[method-assign]
        httpx.Client._transport_for_url, httpx.AsyncClient._transport_for_url = pick, apick   # type: ignore
        return self

    def __exit__(self, *exc: Any) -> None:
        import httpx
        (httpx.Client.send, httpx.AsyncClient.send, httpx.Client._transport_for_url,
         httpx.AsyncClient._transport_for_url) = self._saved      # type: ignore[method-assign]


def make_agent(*, base_url: str = CODEX_URL, provider: str = "openai-codex", model: str = MODEL,
               platform: str = "desktop", toolsets: tuple[str, ...] = ("todo",), session_id: Optional[str] = None):
    from run_agent import AIAgent
    kwargs: dict[str, Any] = {}
    if session_id:
        kwargs["session_id"] = session_id
    return AIAgent(base_url=base_url, api_key="fixture", provider=provider, api_mode="codex_responses",
                   model=model, quiet_mode=True, skip_context_files=True, skip_memory=True,
                   enabled_toolsets=list(toolsets), platform=platform, skip_background_review=True,
                   max_iterations=4, **kwargs)


DESKTOP_NOTES = ("[System: reactions since your last reply: the user reacted 👍 to your previous message.]",
                 "[System: the user is talking to you from the Hermes desktop HUD.]")


def desktop_turn(agent: Any, prompt: Any, history: Optional[list] = None, *, notes: tuple[str, ...] = DESKTOP_NOTES,
                 display_kind: Optional[str] = None) -> dict[str, Any]:
    """One turn exactly as tui_gateway/prompt_turn.py:_prepare_turn_input + _invoke_agent build it."""
    from tui_gateway.session_notifications import _prepend_note
    run_message = prompt
    for note in notes:
        run_message = _prepend_note(run_message, note)
    kwargs: dict[str, Any] = {"conversation_history": list(history or []), "persist_user_message": prompt,
                              "task_id": agent.session_id}
    if display_kind:
        kwargs["persist_user_display_kind"] = display_kind
    return agent.run_conversation(run_message, **kwargs)


def listen_module():
    """The Hermes-loaded copy of the plugin's listen module (one copy per home)."""
    import sys
    from hermes_cli.plugins import _delivery_manager
    callbacks = _delivery_manager()._middleware.get("llm_execution", [])
    mine = [cb for cb in callbacks if getattr(cb, "__senses_listen_middleware__", False)]
    if not mine:
        raise AssertionError("plugin senses_listen was not loaded by Hermes for this home")
    return sys.modules[mine[-1].__module__]


def audio_parts(body: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for item in body.get("input") or []:
        content = item.get("content") if isinstance(item, dict) else None
        if isinstance(content, list):
            out.extend(p for p in content if isinstance(p, dict) and p.get("type") == "input_audio")
        output = item.get("output") if isinstance(item, dict) else None
        if isinstance(output, list):
            out.extend(p for p in output if isinstance(p, dict) and p.get("type") == "input_audio")
    return out
