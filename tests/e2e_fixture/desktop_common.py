"""Shared setup for the Desktop connection E2E tier (FIXTURE: synthetic media, blank home, simulated provider).

The ACTUAL Desktop entry point is driven, not a re-creation of it:

* ``file.attach`` is Hermes' own JSON-RPC handler (``tui_gateway/methods_prompt.py``) called through
  ``tui_gateway.server._methods`` on a session created with the installed ``_init_session`` (source ``desktop``,
  the session's own workspace and profile home). It stages the file exactly as the Desktop app's attach does and
  returns the ``@file:`` ref text the composer inserts.
* A turn is ``tui_gateway.prompt_turn._prepare_turn_input`` (Hermes' ``@``-expansion, HUD/reaction notes, scopes)
  followed by ``_invoke_agent`` (``persist_user_message``, ``task_id`` = session key, ``display_kind``), the same
  two calls ``_run_prompt_submit`` makes, then the turn scopes are released with ``_release_turn_scopes`` and the
  profile scope is reset as ``_post_turn_housekeeping`` does (otherwise the NEXT test's turns would still resolve
  ``HERMES_HOME`` to this test's home).
* The agent is on the real route shape (``openai-codex``, ``https://chatgpt.com/backend-api/codex``,
  ``codex_responses``, ``gpt-6.3-astra``, platform ``desktop``); :class:`listen_common.CodexRedirect` rewrites that
  host to the loopback fixture server and refuses every other non-loopback host.

Passing proves plumbing on the installed Hermes, never perception.
"""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import struct
import sys
import wave
from pathlib import Path
from typing import Any, Optional

from tests import harness
from tests.e2e_fixture import listen_common as L

REPO = harness.REPO
DESKTOP_SRC = REPO / "plugin" / "senses_desktop"
DESKTOP_KEY = "senses_desktop"
SENT = "Hermes Senses sent"
NOTHING = "nothing was sent"


def setup_home(label: str, *, enable: bool = True, trial: bool = False, policy: Optional[dict] = None,
               extra_config: str = "") -> Path:
    home = harness.fresh_home(label)
    os.environ["HERMES_DUMP_REQUESTS"] = "1"          # leak canary: Hermes' own request dumps must stay clean
    os.environ.pop("HERMES_SENSES_FIXTURE_ROUTE", None)
    shutil.copytree(DESKTOP_SRC, home / "plugins" / DESKTOP_KEY, ignore=shutil.ignore_patterns("__pycache__"))
    enabled = [DESKTOP_KEY] if enable else []
    if trial:
        shutil.copytree(L.LISTEN_SRC, home / "plugins" / L.LISTEN_KEY, ignore=shutil.ignore_patterns("__pycache__"))
        enabled.append(L.LISTEN_KEY)
    body = "".join(f"    - {k}\n" for k in enabled)
    (home / "config.yaml").write_text(("plugins:\n  enabled:\n" + body if enabled else "plugins:\n  enabled: []\n")
                                      + extra_config)
    if policy:
        plugin_store().save_policy(str(home), **policy)
    harness.ensure_hermes_importable()
    return home


def plugin_store():
    """The project's store module (same code Hermes loads), imported directly for policy setup and inspection."""
    sys.path.insert(0, str(REPO / "plugin"))
    from senses_desktop import store
    return store


def desktop_module():
    """The Hermes-loaded copy of the plugin's runtime module (one copy per home)."""
    from hermes_cli.plugins import _delivery_manager
    callbacks = _delivery_manager()._middleware.get("llm_execution", [])
    mine = [cb for cb in callbacks if getattr(cb, "__senses_desktop_middleware__", False)]
    if not mine:
        raise AssertionError("plugin senses_desktop was not loaded by Hermes for this home")
    return sys.modules[mine[-1].__module__]


class Desk:
    """One Desktop chat window: a tui_gateway session around a real AIAgent."""

    def __init__(self, home: Path, agent: Any, *, sid: str = "ui1", hud: bool = True,
                 workspace: Optional[Path] = None) -> None:
        from tui_gateway import server
        self.server = server
        self.home = home
        self.agent = agent
        self.sid = sid
        self.ws = workspace or (home / "ws")
        self.ws.mkdir(parents=True, exist_ok=True)
        server._init_session(sid, agent.session_id, agent, [], cwd=str(self.ws), source="desktop",
                             profile_home=str(home), explicit_cwd=True)
        self.session = server._sessions[sid]
        if hud:
            # Desktop HUD surface flag (Hermes adds a HUD note only with more committed surface state; the decoration
            # test uses mark_speech_interrupted(), which _prepare_turn_input always turns into a prepended note).
            self.session["client_surface"] = "hud"
        self.results: list[dict] = []

    def attach(self, path: Path) -> str:
        """Hermes' own ``file.attach`` RPC; returns the ``@file:`` ref text the composer inserts."""
        reply = self.server._methods["file.attach"]("rid", {"session_id": self.sid, "path": str(path)})
        if "result" not in reply:
            raise AssertionError(f"file.attach failed: {reply}")
        return reply["result"]["ref_text"]

    def attach_bytes(self, data: bytes, name: str, mime: str = "audio/aac") -> str:
        url = f"data:{mime};base64," + base64.b64encode(data).decode()
        reply = self.server._methods["file.attach"]("rid", {"session_id": self.sid, "data_url": url, "name": name})
        if "result" not in reply:
            raise AssertionError(f"file.attach failed: {reply}")
        return reply["result"]["ref_text"]

    def turn(self, text: str, *, display_kind: Optional[str] = None) -> dict:
        server, session = self.server, self.session
        st = server._TurnRun(agent=self.agent, one_turn_restore=None, terminal_callback=None, receipt_committed=False)
        try:
            prepared = server._prepare_turn_input(self.sid, session, st, text, [])
            if prepared is None:
                raise AssertionError("Hermes refused the @-expansion")
            prompt, run_message, _cols, streamer = prepared
            server._invoke_agent(self.sid, session, st, prompt, run_message, streamer, [], display_kind, None,
                                 text=text)
            result = st.result or {}
            with session["history_lock"]:
                session["history"] = list(result.get("messages") or [])
        finally:
            server._release_turn_scopes(self.sid, session, st)
            if st.scopes.profile is not None:          # as _post_turn_housekeeping does after settlement
                st.scopes.profile.reset()
        self.results.append(result)
        return result

    def close(self) -> None:
        self.server._sessions.pop(self.sid, None)


def recorder(script: list[Any]):
    """Wrap fixture steps so the test also sees which body each step answered."""
    seen: list[dict] = []

    def wrap(step):
        def fn(body):
            seen.append(body)
            return step(body) if callable(step) else step
        return fn
    return [wrap(s) for s in script], seen


def audio_parts(body: dict) -> list[dict]:
    return L.audio_parts(body)


def wav_of(part: dict) -> bytes:
    url = part["audio_url"]
    assert url.startswith("data:audio/wav;base64,"), url[:40]
    return base64.b64decode(url.split(",", 1)[1])


def wav_seconds(data: bytes) -> float:
    with wave.open(io.BytesIO(data)) as w:
        return w.getnframes() / w.getframerate()


def dominant_hz(data: bytes) -> float:
    with wave.open(io.BytesIO(data)) as w:
        ch, rate = w.getnchannels(), w.getframerate()
        pcm = w.readframes(w.getnframes())
    samples = struct.unpack(f"<{len(pcm) // 2}h", pcm)[::ch]
    crossings = sum(1 for a, b in zip(samples, samples[1:]) if (a < 0) != (b < 0))
    return crossings / 2 / (len(samples) / rate)


def notes(body: dict) -> list[str]:
    out = []
    for item in body.get("input") or []:
        content = item.get("content") if isinstance(item, dict) else None
        if isinstance(content, list):
            out += [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "input_text"
                    and str(p.get("text", "")).startswith("[Hermes Senses]")]
    return out


def notice_lines(result: dict) -> list[str]:
    return [ln for ln in (result.get("final_response") or "").splitlines() if ln.startswith("> Hermes Senses")]


def leak_hits(home: Path, blobs: list[bytes], messages: Any = None, skip: tuple[str, ...] = ()) -> list[str]:
    """Paths under the home (state db, sessions, request dumps, plugin state, logs) holding a slice of the media
    that went on the wire, raw or base64. ``skip`` names the user's own source files (attachments)."""
    needles = []
    for blob in blobs:
        if len(blob) > 4096:
            needles.append(blob[2048:2112])
            b64 = base64.b64encode(blob).decode()
            needles.append(b64[4096:4160].encode())
    hits = []
    for path in home.rglob("*"):
        if any(part in skip for part in path.parts):
            continue
        try:
            data = path.read_bytes() if path.is_file() else b""
        except OSError:
            continue
        if any(n in data for n in needles):
            hits.append(str(path.relative_to(home)))
    if messages is not None:
        dumped = json.dumps(messages, default=str)
        if any(n.decode("latin-1") in dumped for n in needles):
            hits.append("<agent.messages>")
    return hits
