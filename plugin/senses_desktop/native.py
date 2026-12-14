"""Native video loop for the Desktop connection, in ORDINARY Hermes iterations (one ``next_call`` each).

Hermes makes ``next_call`` single-use per middleware frame (``hermes_cli/middleware.py``; seam D7), so the model's
``video_read`` calls are never answered inside one model call. Instead (the absorb/materialise protocol of the main
plugin's ``wire/codex_responses.py``, adapted to a per-user-turn scope):

1. The user's watch turn arms a :class:`Turn`: a fresh, unguessable per-turn handle per video (the ``video_id`` the
   model sees), the interval the user asked about, and the conversation/task/turn it belongs to.
2. Every request of THAT turn gets the turn's own user message plus a note and ``input_video_reference`` parts, and
   the client tool ``{"type":"video_read","execution":"client"}``.
3. :func:`absorb`: a completed CLIENT ``video_read_call`` / ``video_metadata_call`` in the response becomes a
   ``function_call`` of the plugin's startup-registered bridge tool, under a freshly minted call id. Hermes shows,
   dispatches and persists it like any tool call.
4. :func:`bridge_tool` (the tool's handler) returns a TEXT receipt holding a per-process proof (HMAC over the
   conversation id and the minted id). Persisted history, hooks and logs only ever see that receipt.
5. :func:`materialise`: on the next request of the same turn every PROVEN pair is swapped back into the native
   call (without its output-item id; ``call_id`` kept) plus a ``video_read_call_output`` with frames and the
   synchronised audio of exactly the requested range, read from the user's file inside the user's interval under
   strict limits. Reads already made in this turn are replayed byte-identically (the request is stateless); nothing
   from a turn is ever replayed into another turn, a retry or a fork (the Turn dies with the turn).

Shapes follow the provider's public video-understanding tool guide; whether the subscription endpoint accepts them is
a live gate (G3/G4), not settled here.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import secrets
import threading
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Optional

from . import media as M
from .wire import WireError, note_part

__all__ = ["BRIDGE_TOOL", "TOOLSET", "Turn", "Source", "REGISTRY", "absorb", "materialise", "bridge_tool",
           "WireError", "Refused"]

BRIDGE_TOOL = "senses_desktop_video_read"
TOOLSET = "senses_desktop"
TOOL_CALL_BRIDGE = "tool_call"                 # Hermes' deferred-tool bridge (Tool Search); keeps the call_id
VIDEO_READ_TOOL = {"type": "video_read", "execution": "client"}
NATIVE_TYPES = {"video_read_call": "read", "video_metadata_call": "meta"}
MINTED_PREFIX = "call_sdv_"
HANDLE_PREFIX = "v_"

MAX_CALLS_PER_TURN = 24
MAX_READS_PER_TURN = 8
MAX_READ_S = M.MAX_READ_S                     # 60 s
MAX_READ_FPS = 4.0
MAX_FRAMES_PER_READ = 32
MAX_FRAMES_PER_TURN = 128
MAX_EDGE = 768
MAX_AUDIO_S_PER_TURN = 240.0
MAX_REQUEST_INLINE = 40 << 20                 # data-URL characters per request; oldest reads are released first
TURN_TTL_S = 1800.0
RELEASED_TEXT = ("This read was released from this request to stay within the size limit. Request the range again "
                 "with video_read if you still need it.")

SCHEMA = {
    "name": BRIDGE_TOOL,
    "description": ("Internal to Hermes Senses: it carries your native video_read calls for a video the user shared "
                    "in the current message. Calling it yourself reads nothing; use the video_read tool instead."),
    "parameters": {"type": "object", "properties": {
        "ref": {"type": "string"}, "video_id": {"type": "string"}, "start_seconds": {"type": "number"},
        "end_seconds": {"type": "number"}, "modalities": {"type": "array", "items": {"type": "string"}},
        "frames": {"type": "object"}}, "additionalProperties": True},
}


class Refused(Exception):
    """This turn may not carry media any more (revoked, paused, changed file, route, policy...)."""


def _fmt_t(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    whole = int(seconds)
    h, rem = divmod(whole, 3600)
    m, s = divmod(rem, 60)
    frac = seconds - whole
    tail = f"{s:02d}" + (f".{int(round(frac * 10)) % 10}" if frac >= 0.05 else "")
    return f"{h}:{m:02d}:{tail}" if h else f"{m}:{tail}"


# --------------------------------------------------------------------------------------------------------------
# state
# --------------------------------------------------------------------------------------------------------------

@dataclass
class Source:
    handle: str
    item_id: str
    label: str
    path: str
    identity: tuple
    lo: float
    hi: float
    duration_s: float
    has_audio: bool
    width: Optional[int] = None
    height: Optional[int] = None


@dataclass
class Read:
    start: float
    end: float
    fps: float
    width: Optional[int]
    height: Optional[int]
    modalities: tuple


@dataclass
class Call:
    minted: str
    kind: str                                  # "read" | "meta"
    native: dict
    handle: str
    request: Optional[Read]
    problem: Optional[str] = None              # unparseable request


@dataclass
class Turn:
    sid: str
    task: str
    turn: str
    fingerprint: str
    sources: list[Source]
    rule_name: str
    hint: str = ""
    extra_parts: list = field(default_factory=list)   # audio parts of the same ask: FIRST request only
    calls: dict = field(default_factory=dict)          # minted -> Call, in absorb order
    outputs: dict = field(default_factory=dict)        # minted -> output (dict with media, or refusal str)
    reads: int = 0
    frames: int = 0
    audio_s: float = 0.0
    log: list = field(default_factory=list)            # (label, text) of first-time reads, for notice/record
    closed: Optional[str] = None
    requests: int = 0
    noticed: bool = False
    at: float = field(default_factory=time.monotonic)

    def source(self, handle: Any) -> Optional[Source]:
        return next((s for s in self.sources if s.handle == handle), None)


class _Registry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._turns: dict[tuple[str, str, str], Turn] = {}
        self._secret = secrets.token_bytes(32)

    def register(self, turn: Turn) -> None:
        with self._lock:
            now = time.monotonic()
            for key in [k for k, t in self._turns.items() if now - t.at > TURN_TTL_S or k[0] == turn.sid]:
                self._turns.pop(key, None)        # one live watch turn per conversation: the newest
            self._turns[(turn.sid, turn.task, turn.turn)] = turn

    def get(self, sid: str, task: str, turn: str) -> Optional[Turn]:
        with self._lock:
            t = self._turns.get((sid, task, turn))
        if t is not None and time.monotonic() - t.at > TURN_TTL_S:
            self.drop(sid, task, turn)
            return None
        return t

    def for_notice(self, sid: str, turn: str) -> Optional[Turn]:
        with self._lock:
            return next((t for k, t in self._turns.items() if k[0] == sid and k[2] == turn), None)

    def find_call(self, sid: str, minted: str) -> tuple[Optional[Turn], Optional[Call]]:
        with self._lock:
            for (s, _task, _turn), t in self._turns.items():
                if s == sid and minted in t.calls:
                    return t, t.calls[minted]
        return None, None

    def drop(self, sid: str, task: str, turn: str) -> Optional[Turn]:
        with self._lock:
            return self._turns.pop((sid, task, turn), None)

    def drop_session(self, sid: str) -> None:
        with self._lock:
            for key in [k for k in self._turns if k[0] == sid]:
                self._turns.pop(key, None)

    def reset(self) -> None:
        with self._lock:
            self._turns.clear()
            self._secret = secrets.token_bytes(32)      # as after a restart: old receipts prove nothing

    def proof(self, sid: str, minted: str) -> str:
        return hmac.new(self._secret, f"{sid}\x00{minted}".encode(), hashlib.sha256).hexdigest()[:32]


REGISTRY = _Registry()


def reset() -> None:
    REGISTRY.reset()


def proof(sid: str, minted: str) -> str:
    return REGISTRY.proof(sid, minted)


def new_handle() -> str:
    return HANDLE_PREFIX + secrets.token_hex(6)


def bridge_available(tools: Any) -> bool:
    """Can Hermes dispatch the bridge in this request? Directly (the tool is in the request's tools) or, with Tool
    Search on, through the deferred ``tool_call`` bridge when Hermes' deferred catalog (in the search tool's
    description) lists it for THIS agent. A bare ``tool_call`` proves nothing (another agent's toolsets). Either
    way the receipt proof, not this check, decides whether media goes out; this only avoids offering a reference
    the model could never read."""
    if not isinstance(tools, list):
        return False
    names = {t.get("name") for t in tools if isinstance(t, dict)}
    if BRIDGE_TOOL in names:
        return True
    if TOOL_CALL_BRIDGE not in names:
        return False
    listing = f"- {BRIDGE_TOOL}:"
    return any(isinstance(t, dict) and isinstance(t.get("description"), str) and listing in t["description"]
               for t in tools if t.get("name") not in (TOOL_CALL_BRIDGE, BRIDGE_TOOL))


# --------------------------------------------------------------------------------------------------------------
# bridge tool (registered at startup; text only)
# --------------------------------------------------------------------------------------------------------------

def bridge_tool(args: Any, session_id: Optional[str] = None, **_: Any) -> str:
    ref = str((args or {}).get("ref") or "") if isinstance(args, dict) else ""
    sid = str(session_id or "")
    turn, call = REGISTRY.find_call(sid, ref) if ref.startswith(MINTED_PREFIX) and sid else (None, None)
    if call is None:
        return json.dumps({"senses_desktop": "not_a_read",
                           "message": "This tool only carries video_read calls internally; calling it directly "
                                      "reads nothing. Use the video_read tool on a video the user shared in the "
                                      "current message."})
    body: dict[str, Any] = {"senses_desktop": "video_read" if call.kind == "read" else "video_metadata",
                            "ref": ref, "video_id": call.handle}
    if call.request is not None:
        body["range"] = [call.request.start, call.request.end]
    body["proof"] = proof(sid, ref)
    body["note"] = ("Frames and audio for this read reach you only as the video_read_call_output in the next "
                    "request of this message. If all you see is this text, nothing from the video was delivered.")
    return json.dumps(body)


# --------------------------------------------------------------------------------------------------------------
# absorb
# --------------------------------------------------------------------------------------------------------------

def _field(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "model_dump") and callable(value.model_dump):
        return native_item_dict(value)
    if isinstance(value, SimpleNamespace):
        return {k: _plain(v) for k, v in vars(value).items()}
    return value


def native_item_dict(item: Any) -> dict[str, Any]:
    """Field-for-field dict of an output item as the wire carried it (the SDK has no video types: an unknown item
    arrives as a generic model with the real fields in ``model_extra``; only fields actually set are kept)."""
    if isinstance(item, dict):
        return {str(k): _plain(v) for k, v in item.items()}
    fields_set = getattr(item, "model_fields_set", None)
    if fields_set is not None:
        out = {k: _plain(getattr(item, k)) for k in fields_set}
        out.update({k: _plain(v) for k, v in (getattr(item, "model_extra", None) or {}).items()})
        return out
    return {k: _plain(v) for k, v in vars(item).items()}


def _num(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _parse_read(native: dict) -> tuple[Optional[Read], Optional[str]]:
    start, end = _num(native.get("start_seconds")), _num(native.get("end_seconds"))
    if start is None or end is None:
        return None, "give start_seconds and end_seconds"
    frames = native.get("frames") if isinstance(native.get("frames"), dict) else {}
    size = frames.get("size") if isinstance(frames.get("size"), dict) else {}
    fps = _num(frames.get("fps"))
    mods = native.get("modalities") if isinstance(native.get("modalities"), list) else ["frames", "audio"]
    modalities = tuple(m for m in ("frames", "audio") if m in mods)
    if not modalities:
        return None, "ask for frames, audio or both"
    width, height = _num(size.get("width")), _num(size.get("height"))
    return Read(start=start, end=end, fps=1.0 if fps is None else fps,
                width=int(width) if width else None, height=int(height) if height else None,
                modalities=modalities), None


def absorb(response: Any, turn: Turn) -> int:
    """Swap completed client native calls for bridge ``function_call`` items. Positions are kept; everything else in
    the response is untouched. Returns how many were absorbed (capped per turn)."""
    output = getattr(response, "output", None)
    if not isinstance(output, list) or not output:
        return 0
    rebuilt, count = [], 0
    for item in output:
        kind = NATIVE_TYPES.get(str(_field(item, "type", "")))
        if kind is None:
            rebuilt.append(item)
            continue
        native = native_item_dict(item)
        if native.get("execution") != "client" or native.get("status", "completed") != "completed" \
                or not isinstance(native.get("call_id"), str) or len(turn.calls) >= MAX_CALLS_PER_TURN:
            rebuilt.append(item)                         # server-side, unfinished or over the cap: not ours
            continue
        minted = MINTED_PREFIX + secrets.token_hex(12)
        request, problem = _parse_read(native) if kind == "read" else (None, None)
        handle = str(native.get("video_id") or "")
        turn.calls[minted] = Call(minted, kind, native, handle, request, problem)
        args = {k: native[k] for k in ("video_id", "start_seconds", "end_seconds", "modalities", "frames")
                if k in native}
        args["ref"] = minted
        rebuilt.append(SimpleNamespace(type="function_call", id=None, call_id=minted, status="completed",
                                       name=BRIDGE_TOOL, arguments=json.dumps(args, ensure_ascii=False)))
        count += 1
    if count:
        try:
            response.output = rebuilt
        except Exception:
            output[:] = rebuilt
    return count


# --------------------------------------------------------------------------------------------------------------
# gate (every request of the turn)
# --------------------------------------------------------------------------------------------------------------

def check_sources(turn: Turn) -> None:
    """Each file still has the identity it had when attached (cheap stat; reads re-check through the open fd)."""
    for src in turn.sources:
        try:
            st = os.stat(src.path, follow_symlinks=False)
        except OSError:
            raise Refused(f"“{src.label}”: {M.CHANGED}")
        if tuple(M.identity(st)) != tuple(src.identity) or not os.path.isfile(src.path) or os.path.islink(src.path):
            raise Refused(f"“{src.label}”: {M.CHANGED}")


# --------------------------------------------------------------------------------------------------------------
# materialise
# --------------------------------------------------------------------------------------------------------------

@dataclass
class Plan:
    items: list
    tools: Optional[list]
    new_reads: list = field(default_factory=list)       # (label, text) first delivered in this request
    inline_bytes: int = 0


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict)
                         and p.get("type") in ("input_text", "text"))
    return ""


def _turn_message_index(items: list, fingerprint: str) -> int:
    """The LAST user message that holds this turn's typed words. Later user-role items would mean the request is
    not this turn's (refuse)."""
    for idx in range(len(items) - 1, -1, -1):
        item = items[idx]
        if not isinstance(item, dict):
            continue
        if item.get("role") == "user" and item.get("type", "message") == "message":
            if fingerprint and fingerprint in _text_of(item.get("content")):
                return idx
            raise WireError("the request's newest user message is not this turn's message")
    raise WireError("this turn's message is not in the request")


def _output_text(output: Any) -> str:
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        return "\n".join(str(p.get("text", "")) for p in output if isinstance(p, dict))
    return json.dumps(output, ensure_ascii=False, default=str)


def _proven(turn: Turn, minted: str, output: Any) -> bool:
    text = _output_text(output)
    try:
        body = json.loads(text)
    except (TypeError, ValueError):
        return False
    return isinstance(body, dict) and body.get("ref") == minted and isinstance(body.get("proof"), str) and \
        hmac.compare_digest(body["proof"], proof(turn.sid, minted))


def replay_item(native: dict) -> dict:
    """A replayed native call keeps every field except the output-item ``id`` (``store=False``: it references
    nothing; the Codex backend answers a replayed id with 400). ``call_id`` pairs it with its output."""
    return {k: v for k, v in native.items() if k != "id"}


def _note(turn: Turn) -> str:
    parts = []
    for src in turn.sources:
        whole = src.lo <= 0.05 and src.hi >= src.duration_s - 0.05
        span = "the whole video" if whole else f"only {_fmt_t(src.lo)} to {_fmt_t(src.hi)}"
        parts.append(f"“{src.label}” as video_id {src.handle} ({_fmt_t(src.duration_s)} long; you may read "
                     f"{span}{'' if src.has_audio else '; it has no sound'})")
    asked = f" The user is asking about {turn.hint}." if turn.hint else ""
    return (f"The user attached {', '.join(parts)} in this conversation and asked you to watch it.{asked} Use the "
            f"video_read tool on that video_id to request frames (choose fps and size) and the synchronised audio "
            f"for any time range you choose, seeking again as needed: at most {MAX_READ_S:g} s, "
            f"{MAX_FRAMES_PER_READ} frames and {MAX_READ_FPS:g} fps per read, {MAX_READS_PER_TURN} reads in this "
            "message. Each read's frames and audio arrive only as its video_read_call_output, in this message only; "
            "nothing else from the file is attached. Answer from what you actually receive.")


def _out_item(call: Call, output: Any) -> dict:
    call_id = call.native["call_id"]
    if call.kind == "meta":
        return {"type": "video_metadata_call_output", "call_id": call_id, "execution": "client", "output": output}
    return {"type": "video_read_call_output", "call_id": call_id, "execution": "client", "status": "completed",
            "output": output}


def _meta(src: Source) -> dict:
    out = {"duration_seconds": round(src.duration_s, 3), "available_seconds": [src.lo, src.hi],
           "width": src.width, "height": src.height, "has_audio": src.has_audio}
    return {k: v for k, v in out.items() if v is not None}


def _read(turn: Turn, call: Call, src: Source) -> tuple[Any, Optional[tuple[str, str]]]:
    """(output, log entry for a first-time read). Output is a dict with media or a refusal string."""
    if call.problem or call.request is None:
        return f"That read could not be understood: {call.problem or 'bad request'}.", None
    req = call.request
    start, end = max(req.start, src.lo), min(req.end, src.hi)
    if end <= start:
        return (f"That range is outside the part the user asked about ({_fmt_t(src.lo)} to {_fmt_t(src.hi)}); "
                "nothing was read."), None
    if end - start > MAX_READ_S + 1e-6:
        return f"Ask for at most {MAX_READ_S:g} s per read.", None
    if not 0 < req.fps <= MAX_READ_FPS:
        return f"Ask for at most {MAX_READ_FPS:g} frames per second.", None
    for edge in (req.width, req.height):
        if edge is not None and not 2 <= edge <= MAX_EDGE:
            return f"Frames can be at most {MAX_EDGE} px on each edge.", None
    want_frames = "frames" in req.modalities
    count = math.ceil((end - start) * req.fps - 1e-9) if want_frames else 0
    if count > MAX_FRAMES_PER_READ:
        return f"Ask for at most {MAX_FRAMES_PER_READ} frames per read (lower fps or a shorter range).", None
    if turn.reads >= MAX_READS_PER_TURN:
        return f"The read limit for this message ({MAX_READS_PER_TURN}) is reached; answer from what you have.", None
    if turn.frames + count > MAX_FRAMES_PER_TURN:
        return f"The frame limit for this message ({MAX_FRAMES_PER_TURN}) is reached.", None
    want_audio = "audio" in req.modalities and src.has_audio
    if want_audio and turn.audio_s + (end - start) > MAX_AUDIO_S_PER_TURN:
        return f"The audio limit for this message ({MAX_AUDIO_S_PER_TURN:g} s) is reached.", None
    mods = tuple(m for m in ("frames", "audio") if (m == "frames" and want_frames) or (m == "audio" and want_audio))
    if not mods:
        return "This video has no sound; ask for frames.", None
    try:
        window = M.read_window(src.path, src.identity, start=start, end=end, fps=req.fps, width=req.width,
                               height=req.height, modalities=mods)
    except M.MediaError as exc:
        if str(exc) == M.CHANGED:
            raise Refused(f"“{src.label}”: {exc}")
        return f"That range could not be read: {exc}.", None
    out: dict[str, Any] = {}
    if window.frames:
        out["frames"] = [{"timestamp_seconds": f.timestamp_s, "image_url":
                          f"data:{f.mime};base64," + base64.b64encode(f.data).decode("ascii")} for f in window.frames]
    if window.audio is not None:
        out["audio"] = {"start_seconds": window.audio.start_s, "audio_url":
                        "data:audio/wav;base64," + base64.b64encode(window.audio.data).decode("ascii")}
    if not out:
        return "No frames or audio exist in that range.", None
    turn.reads += 1
    turn.frames += len(window.frames)
    turn.audio_s += window.audio.duration_s if window.audio is not None else 0.0
    what = f"{len(window.frames)} frames" + (", audio" if window.audio is not None else "")
    if not window.frames:
        what = "audio"
    return out, (src.label, f"{_fmt_t(start)} to {_fmt_t(end)} ({what})")


def _size(output: Any) -> int:
    if not isinstance(output, dict):
        return 0
    return sum(len(f["image_url"]) for f in output.get("frames", [])) + len(output.get("audio", {}).get("audio_url",
                                                                                                         ""))


def materialise(turn: Turn, items: list, tools: Optional[list], *, first: bool = False) -> Plan:
    """The wire input/tools for one request of this turn. Raises WireError if this turn's message is missing and
    Refused if a source changed (caller sends text only)."""
    idx = _turn_message_index(items, turn.fingerprint)
    msg = items[idx]
    content = msg.get("content")
    base = [{"type": "input_text", "text": content}] if isinstance(content, str) else [dict(p) for p in content or []]
    extra = list(turn.extra_parts) if first else []
    parts = extra + [note_part(_note(turn))] + [
        {"type": "input_video_reference", "execution": "client", "video_id": s.handle} for s in turn.sources]
    out_items = list(items)
    out_items[idx] = {**msg, "content": base + parts}

    fc_idx: dict[str, int] = {}
    out_idx: dict[str, int] = {}
    for i, item in enumerate(out_items):
        if not isinstance(item, dict):
            continue
        cid = item.get("call_id")
        if cid in turn.calls and i > idx:
            if item.get("type") == "function_call":
                fc_idx[cid] = i
            elif item.get("type") == "function_call_output":
                out_idx[cid] = i
    plan = Plan(items=out_items, tools=None)
    order: list[str] = []
    for cid in sorted((c for c in fc_idx if c in out_idx), key=fc_idx.get):
        call = turn.calls[cid]
        if not _proven(turn, cid, out_items[out_idx[cid]].get("output")):
            output: Any = ("Not delivered: the Hermes Senses bridge did not confirm this read, so nothing from the "
                           "video was sent for it.")
        elif cid in turn.outputs:
            output = turn.outputs[cid]
        else:
            src = turn.source(call.handle)
            if src is None:
                output = ("That video_id is not a video the user shared in this message; nothing was read. Use the "
                          "video_id from this message's note.")
            elif call.kind == "meta":
                output = _meta(src)
            else:
                output, entry = _read(turn, call, src)
                if entry is not None:
                    plan.new_reads.append(entry)
                    turn.log.append(entry)
            turn.outputs[cid] = output
        out_items[fc_idx[cid]] = replay_item(call.native)
        out_items[out_idx[cid]] = _out_item(call, output)
        if isinstance(output, dict) and call.kind == "read":
            order.append(cid)

    total = sum(_size(turn.outputs[c]) for c in order)
    released = 0
    while total > MAX_REQUEST_INLINE and released < len(order):
        cid = order[released]                                # oldest first; the pair stays intact
        out_items[out_idx[cid]] = _out_item(turn.calls[cid], RELEASED_TEXT)
        total -= _size(turn.outputs[cid])
        released += 1
    plan.inline_bytes = total
    new_tools = list(tools) if isinstance(tools, list) else []
    if not any(isinstance(t, dict) and t.get("type") == "video_read" for t in new_tools):
        new_tools.append(dict(VIDEO_READ_TOOL))
    plan.tools = new_tools
    return plan


def summary(turn: Turn) -> str:
    """What this turn sent, for the visible notice and the record (no media, no paths)."""
    labels = ", ".join(f"“{s.label}”" for s in turn.sources)
    if not turn.log:
        return (f" offered {labels} to the model as a video reference only; it asked for no frames or audio, so "
                "nothing from the file was sent.")
    reads = "; ".join(text for _label, text in turn.log)
    return (f" sent {labels} to the model as native video reads in this message only: {reads}. Earlier reads are "
            "replayed only within this message's own requests; later messages include nothing unless you ask again.")
