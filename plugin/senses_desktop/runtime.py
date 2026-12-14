"""Runtime of the Desktop connection: decide on the user's turn, deliver on that turn's first model request.

Seams (installed Hermes v0.23.3, read-only; pinned by tests/seam/test_desktop_seams.py and the listen seams):

* ``pre_llm_call`` fires once per foreground user turn, never for ``_persist_disabled`` agents (background review,
  ``/btw``, plugin forks). ``user_message`` is the turn's persisted text: on Desktop the ``@``-expanded prompt
  (typed words + Hermes' Attached Context blocks), without Desktop's model-only notes. ``conversation_history[-1]``
  is this turn's staged row; Hermes-synthesized turns (auto-continue, notifications, hidden sends) carry
  ``display_kind`` there. ``platform`` is the session source.
* ``llm_execution`` middleware wraps every main-loop request with the live route and ``(session, task, turn)``.
* ``transform_llm_output`` appends the visible notice; ``transform_api_error_classification`` makes a failed
  media-carrying request final (no retry, no fallback route).

Decisions are made in ``pre_llm_call`` from the CURRENT message only (refs the user typed, natural wording) plus the
conversation's own small record (store.py). Audio (and the adaptive video window) is delivered once, on the armed
turn's FIRST request: the arm is popped there, so tool-loop follow-ups, retries and later turns carry nothing unless
the user asks again. Native video (policy ``native``) instead arms a per-turn ``native.Turn`` that every request of
THAT turn re-gates and materialises, and that dies with the turn (``on_session_end``). The only tool is the static
bridge registered at load (Hermes defers it until restart on a hot enable); no commands or prompt sections, so
enabling the plugin mid-session changes nothing mid-turn.
"""

from __future__ import annotations

import logging
import math
import os
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from . import intent as I
from . import media as M
from . import native as N
from . import refs as R
from . import routes
from . import store as S
from . import wire as W

logger = logging.getLogger("senses_desktop")
PLATFORM = "desktop"
ARM_TTL_S = 900.0
MAX_VIDEO_FRAMES = 32
MAX_VIDEO_FPS = 2.0
MAX_TARGETS = 3
FLAG_ATTR = "_senses_desktop_flag"
EXPERIMENTAL = ("Experimental: the endpoint accepted inline audio in the approved probe (G1); perception is not "
                "proven (G2 failed, 1 of 3).")
EXPERIMENTAL_VIDEO = ("Experimental: the adaptive video window on this route is enabled by the operator's policy "
                      "(frames plus synchronised audio); perception is not proven.")
EXPERIMENTAL_NATIVE = ("Experimental: native video reads on this route are enabled by the operator's policy; "
                       "perception is not proven.")
OTHER_SENSES = ("__senses_listen_middleware__", "__senses_middleware__")


@dataclass
class Target:
    item_id: str
    label: str
    mode: str                                   # "audio" | "video"
    window: Optional[tuple[float, Optional[float]]] = None
    from_end: Optional[float] = None
    video_mode: Optional[str] = None            # "native" | "window": fixed when the user asked (no substitution)


@dataclass
class Plan:
    targets: list[Target] = field(default_factory=list)
    note: str = ""                              # model-facing text (sent with or without media)
    fingerprint: str = ""
    hint: str = ""                              # the user's time words, for the video note
    at: float = field(default_factory=time.monotonic)


_lock = threading.Lock()
_arms: dict[tuple[str, str, str], Plan] = {}
_notices: dict[tuple[str, str], list[str]] = {}
_flags: dict[str, str] = {}


def _home() -> str:
    from hermes_constants import get_hermes_home
    return str(get_hermes_home())


def reset() -> None:
    """Forget process memory (tests; as after a restart). The conversation records on disk stay."""
    with _lock:
        _arms.clear()
        _notices.clear()
        _flags.clear()
    N.reset()


def armed_count() -> int:
    with _lock:
        return len(_arms)


def _notice(sid: str, turn: str, line: str) -> None:
    with _lock:
        while len(_notices) >= 64:
            _notices.pop(next(iter(_notices)))
        _notices.setdefault((sid, turn), []).append("Hermes Senses" + line)


def _fmt_t(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    whole = int(seconds)
    h, rem = divmod(whole, 3600)
    m, s = divmod(rem, 60)
    frac = seconds - whole
    tail = f"{s:02d}" + (f".{int(round(frac * 10)) % 10}" if frac >= 0.05 else "")
    return f"{h}:{m:02d}:{tail}" if h else f"{m}:{tail}"


# --------------------------------------------------------------------------------------------------------------
# turn checks (shared with the listen trial's tested rules)
# --------------------------------------------------------------------------------------------------------------

def _staged_row_problem(user_message: str, history: Any) -> Optional[str]:
    if not isinstance(history, list) or not history or not isinstance(history[-1], dict):
        return "cannot see this turn's own message"
    row = history[-1]
    if row.get("role") != "user":
        return "the newest message is not a user message"
    if row.get("display_kind"):
        return "synthesized turn"
    content = row.get("content")
    if not isinstance(content, str) or user_message.strip()[:200] not in content:
        return "this turn's message is not plain text"
    return None


def _fork_marker() -> Optional[str]:
    try:
        from hermes_cli.plugins import _thread_tool_whitelist           # private seam (pinned, S15)
        if getattr(_thread_tool_whitelist, "allowed", None) is not None:
            return "a background fork is running"
        from agent.plugin_session_fork import current_turn_origin
        if current_turn_origin():
            return "a plugin session fork is running"
        return None
    except Exception:
        return "cannot verify the fork state"


def _relay_block(session_id: str) -> Optional[str]:
    try:
        from agent import relay_runtime
        runtime, session, _parent = relay_runtime.resolve_execution_context(session_id)
        if runtime is not None and session is not None and runtime.managed_execution_enabled():
            return "Relay managed execution is active and would see the media"
        return None
    except Exception:
        return "cannot verify Relay state"


def _chain_block() -> Optional[str]:
    try:
        from hermes_cli.plugins import _delivery_manager
        callbacks = list(_delivery_manager()._middleware.get("llm_execution", []))
        others = [cb for cb in callbacks if any(getattr(cb, a, False) for a in OTHER_SENSES)]
        if others:
            names = sorted({"senses_listen" if getattr(cb, OTHER_SENSES[0], False) else "senses" for cb in others})
            return (f"the older Senses plugin ({', '.join(names)}) is still loaded in this Hermes process, and two "
                    "Senses plugins must never both send; disable and remove it, then quit and reopen Hermes Desktop")
        mine = [i for i, cb in enumerate(callbacks) if getattr(cb, "__senses_desktop_middleware__", False)]
        if not mine:
            return "cannot locate the Senses middleware in the execution chain"
        if mine[-1] != len(callbacks) - 1:
            return "another llm_execution middleware runs after Senses and would see the media"
        return None
    except Exception:
        return "cannot verify the middleware chain"


def _env_block() -> Optional[str]:
    if os.environ.get("OPENAI_LOG", "").strip().lower() in {"debug", "info"}:
        return "OPENAI_LOG debug logging is on and would log the media"
    return None


def _strip_quotes(typed: str) -> str:
    keep, fenced = [], False
    for line in typed.splitlines():
        if line.strip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if fenced or line.lstrip().startswith(">"):
            continue
        keep.append(line)
    return "\n".join(keep)


# --------------------------------------------------------------------------------------------------------------
# choosing the target
# --------------------------------------------------------------------------------------------------------------

def _label_words(label: str) -> set[str]:
    stem = os.path.splitext(label)[0].lower()
    return {w for w in I._WORD.findall(stem.replace("_", " ").replace("-", " ")) if len(w) >= 3}


def _select(pool: list[S.Item], want: I.Intent) -> tuple[list[S.Item], Optional[str]]:
    """(items, None) or ([], why) where why == "ask" means the request is ambiguous."""
    if not pool:
        return [], None
    if want.plural:
        return pool[-MAX_TARGETS:], None
    narrowed = pool
    named = [i for i in narrowed if _label_words(i.label) & set(want.words)]
    if named:
        narrowed = named
    if want.kinds and len(want.kinds) == 1:
        kind = next(iter(want.kinds))
        typed = [i for i in narrowed if i.kind == kind]
        if typed:
            narrowed = typed
    if want.ordinal is not None and len(narrowed) > 1:
        idx = want.ordinal - 1 if want.ordinal > 0 else len(narrowed) + want.ordinal
        if 0 <= idx < len(narrowed):
            return [narrowed[idx]], None
        return [], "ask"
    if len(narrowed) == 1:
        return narrowed, None
    return [], "ask"


def _names(items: list[S.Item]) -> str:
    labels = [f"“{i.label}”" for i in items]
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " or " + labels[-1]


# --------------------------------------------------------------------------------------------------------------
# pre_llm_call: decide
# --------------------------------------------------------------------------------------------------------------

def on_pre_llm_call(session_id: Any = "", task_id: Any = "", turn_id: Any = "", user_message: Any = None,
                    conversation_history: Any = None, platform: Any = "", **_: Any) -> None:
    """Never injects context and never blocks the turn (returns None); only arms this turn or records controls."""
    try:
        _decide(str(session_id or ""), str(task_id or ""), str(turn_id or ""), user_message, conversation_history,
                str(platform or ""))
    except Exception as exc:                          # a bug here must never break the user's turn
        logger.warning("senses_desktop could not evaluate the turn (%s)", type(exc).__name__)
    return None


def _decide(sid: str, task: str, turn: str, user_message: Any, history: Any, platform: str) -> None:
    if platform != PLATFORM or not (sid and task and turn) or not isinstance(user_message, str):
        return
    if _staged_row_problem(user_message, history) or _fork_marker():
        return                                        # synthesized, hidden, replayed or forked: never counts
    home = _home()
    typed = R.typed_portion(user_message)
    want = I.classify(_strip_quotes(typed))
    found = R.explicit_media_refs(user_message, hermes_home=home, workspace=R.session_workspace(task))
    if not found and want.action == "none":
        return                                        # ordinary chat: the plugin is inert
    store = S.Store(home)
    with _lock:
        for key in [k for k, p in _arms.items() if k[0] == sid or time.monotonic() - p.at > ARM_TTL_S]:
            _arms.pop(key, None)
    try:
        conv = store.get(sid)
    except S.StoreError as exc:
        _notice(sid, turn, f": {exc}; nothing was sent. Say “forget it” to clear this conversation's record.")
        if want.action == "forget":
            store.forget(sid)
        return

    if want.action in ("pause", "resume", "stop", "forget"):
        _control(store, sid, turn, conv, want)
        return

    added: list[S.Item] = []
    problems: list[str] = []
    for ref in found:
        if ref.path is None:
            problems.append(f"“{ref.label}”: {ref.problem}")
            continue
        try:
            info, ident = M.inspect(ref.path)
        except M.MediaError as exc:
            problems.append(f"“{ref.label}”: {exc}")
            continue
        added.append(S.Item(id=S.new_item_id(), label=ref.label, kind=info.kind, path=ref.path,
                            identity=list(ident), container=info.container, duration_s=round(info.duration_s, 3),
                            has_audio=info.has_audio, has_video=info.has_video))
    if added:
        def remember(c: S.Conversation) -> None:
            for n, item in enumerate(added):
                added[n] = c.add(item)
            c.event("attached", ", ".join(i.label for i in added))
        conv = store.update(sid, remember)
    problem_text = ("; ".join(problems) + ". ") if problems else ""

    if want.action == "none":
        if added:
            verb = "watch" if any(i.kind == "video" for i in added) else "listen"
            _notice(sid, turn, f": noted {_names(added)} for this conversation; nothing was sent. {problem_text}"
                               f"Ask me to {verb} whenever you like (now or later).")
        elif problems:
            _notice(sid, turn, f": could not use {problem_text}Nothing was sent.")
        return

    fingerprint = typed.strip()[:64]
    if conv is None or not conv.items:
        if problems:
            _notice(sid, turn, f": could not use {problem_text}Nothing was sent.")
            _arm(sid, task, turn, Plan(note="The user asked you to listen to or watch a file, but it could not be "
                                            "used (see the user's notice). Nothing was sent; do not pretend to have "
                                            "perceived it.", fingerprint=fingerprint))
        return                                        # nothing attached in this conversation: inert

    if conv.paused:
        _notice(sid, turn, " is paused in this conversation; nothing was sent. Say “resume” to continue.")
        _arm(sid, task, turn, Plan(note="Senses is paused by the user in this conversation, so no audio or video "
                                        "was sent with this message. Do not pretend to have heard or seen it.",
                                   fingerprint=fingerprint))
        return

    pool = added if added else conv.active()
    chosen, why = _select(pool, want)
    if not chosen:
        if why == "ask":
            _notice(sid, turn, f": which one, {_names(pool)}? Nothing was sent. Say for example “listen to the "
                               "second one” or use its name.")
            _arm(sid, task, turn, Plan(note=f"The user's request matches several attachments ({_names(pool)}). "
                                            "Nothing was sent. Ask the user which one they mean.",
                                       fingerprint=fingerprint))
        elif any(i.state == "stopped" for i in conv.items):
            stopped = [i for i in conv.items if i.state == "stopped"]
            _notice(sid, turn, f": {_names(stopped)} was stopped in this conversation; nothing was sent. Attach "
                               "the file again to use it.")
            _arm(sid, task, turn, Plan(note="The user stopped Senses for that file earlier, so nothing was sent. "
                                            "Do not pretend to have perceived it; they can attach it again.",
                                       fingerprint=fingerprint))
        return

    targets: list[Target] = []
    for item in chosen:
        mode = "video" if (want.action == "watch" and item.kind == "video") else "audio"
        if mode == "audio" and not item.has_audio:
            problems.append(f"“{item.label}” has no sound to listen to")
            continue
        vmode = None
        if mode == "video":
            policy = S.load_policy(home)
            refusal = routes.allowed(routes.RULES[0], policy, "video")
            if refusal:
                problems.append(f"“{item.label}”: {refusal}")
                continue
            vmode = routes.video_mode(policy)
        targets.append(Target(item.id, item.label, mode, want.window, want.window_from_end, vmode))
    if not targets:
        _notice(sid, turn, f": did not send anything: {'; '.join(problems)}; nothing was sent.")
        _arm(sid, task, turn, Plan(note="Nothing was sent with this message (" + "; ".join(problems)[:300]
                                        + "). Do not pretend to have heard or seen it.", fingerprint=fingerprint))
        return
    if problems:
        _notice(sid, turn, f": skipped {'; '.join(problems)}.")
    hint = ""
    if want.window is not None:
        hint = f"from {_fmt_t(want.window[0])}" + (f" to {_fmt_t(want.window[1])}" if want.window[1] else "")
    elif want.window_from_end:
        hint = f"the last {want.window_from_end:g} s"
    _arm(sid, task, turn, Plan(targets=targets[:MAX_TARGETS], fingerprint=fingerprint, hint=hint))


def _arm(sid: str, task: str, turn: str, plan: Plan) -> None:
    with _lock:
        _arms[(sid, task, turn)] = plan


def _control(store: S.Store, sid: str, turn: str, conv: Optional[S.Conversation], want: I.Intent) -> None:
    if conv is None or not conv.items:
        return                                        # "stop"/"pause" in an ordinary chat: not ours
    if want.action == "forget":
        labels = _names(conv.items)
        store.forget(sid)
        _notice(sid, turn, f" forgot {labels} for this conversation: its record is deleted and nothing more will "
                           "be sent. Your files themselves were not touched.")
        return
    if want.action == "pause":
        store.update(sid, lambda c: (setattr(c, "paused", True), c.event("paused")), existing_only=True)
        _notice(sid, turn, " is paused in this conversation: nothing will be sent until you say “resume”.")
    elif want.action == "resume":
        store.update(sid, lambda c: (setattr(c, "paused", False), c.event("resumed")), existing_only=True)
        _notice(sid, turn, " resumed in this conversation. Nothing is sent until you ask me to listen or watch.")
    elif want.action == "stop":
        active = conv.active()
        store.update(sid, lambda c: (c.stop_all(), c.event("stopped")), existing_only=True)
        _notice(sid, turn, f" stopped {_names(active or conv.items)}: nothing more will be sent from "
                           f"{'them' if len(active) > 1 else 'it'}. Attach a file again to use it.")


def on_session_end(session_id: Any = "", task_id: Any = "", turn_id: Any = "", **_: Any) -> None:
    """After every turn: an arm that never reached a request (vetoed turn, early error) is dropped, and so is the
    turn's native video state: nothing of it can reach a later turn, a retry or a fork."""
    sid, task, turn = str(session_id or ""), str(task_id or ""), str(turn_id or "")
    with _lock:
        _arms.pop((sid, task, turn), None)
    vt = N.REGISTRY.drop(sid, task, turn)
    if vt is not None and not getattr(vt, "noticed", False) and vt.requests:
        _notice(sid, turn, N.summary(vt))            # only if transform_llm_output has not shown it yet


def _take_arm(sid: str, task: str, turn: str) -> Optional[Plan]:
    with _lock:
        plan = _arms.pop((sid, task, turn), None)
    if plan is None or time.monotonic() - plan.at > ARM_TTL_S:
        return None
    return plan


# --------------------------------------------------------------------------------------------------------------
# errors: scrub and make final
# --------------------------------------------------------------------------------------------------------------

def scrub_exception(exc: BaseException) -> None:
    """The SDK exception keeps the httpx request whose body holds the media; swap in body-less copies."""
    try:
        import httpx
    except Exception:
        return
    seen: set[int] = set()
    node: Optional[BaseException] = exc
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        for holder in (node, getattr(node, "original", None)):
            request = getattr(holder, "request", None)
            if isinstance(request, httpx.Request):
                blank = httpx.Request(request.method, request.url)
                try:
                    holder.request = blank                     # type: ignore[union-attr]
                except Exception:
                    pass
                response = getattr(holder, "response", None)
                if isinstance(response, httpx.Response):
                    try:
                        response.request = blank
                    except Exception:
                        pass
        original = getattr(node, "original", None)
        node = original if isinstance(original, BaseException) and id(original) not in seen else (
            node.__cause__ or node.__context__)


def _flag(exc: BaseException, message: str) -> None:
    token = secrets.token_hex(12)
    for target in (exc, getattr(exc, "original", None)):
        if isinstance(target, BaseException):
            try:
                setattr(target, FLAG_ATTR, token)
            except Exception:
                pass
    with _lock:
        while len(_flags) >= 16:
            _flags.pop(next(iter(_flags)))
        _flags[token] = message


def classify_hook(error: Any = None, **_: Any) -> Optional[dict[str, Any]]:
    token = getattr(error, FLAG_ATTR, None) if error is not None else None
    with _lock:
        message = _flags.get(token) if isinstance(token, str) else None
    if message is None:
        return None
    return {"reason": "format_error", "retryable": False, "should_fallback": False, "should_compress": False,
            "should_rotate_credential": False, "message": message}


def _status_of(exc: BaseException) -> str:
    original = getattr(exc, "original", None)
    target = original if isinstance(original, BaseException) else exc
    status = getattr(target, "status_code", None)
    return f"HTTP {status}" if isinstance(status, int) else type(target).__name__


# --------------------------------------------------------------------------------------------------------------
# llm_execution: deliver
# --------------------------------------------------------------------------------------------------------------

class _Refused(Exception):
    pass


def _window_for(target: Target, item: S.Item) -> tuple[float, Optional[float]]:
    if target.from_end:
        return max(0.0, item.duration_s - target.from_end), None
    if target.window:
        return target.window
    return 0.0, None


def _send(next_call: Callable[[Any], Any], request: dict, extra: dict, store: S.Store, sid: str, turn: str,
          what: str) -> Any:
    wire_request = dict(request)
    body = dict(request.get("extra_body") or {})
    body.update(extra)
    wire_request["extra_body"] = body
    try:
        return next_call(wire_request)
    except BaseException as exc:
        scrub_exception(exc)
        why = _status_of(exc)
        message = (f"Hermes Senses: the request carrying {what} failed ({why}). Nothing was retried or sent "
                   "elsewhere; ask again to retry.")
        _flag(exc, message)
        _notice(sid, turn, f": the request carrying {what} failed ({why}); nothing was retried or sent elsewhere.")
        try:
            store.update(sid, lambda c: c.event("send_failed", f"{what}: {why}"), existing_only=True)
        except Exception:
            pass
        del exc
        raise
    finally:
        del wire_request, body


def llm_execution(request: Any, next_call: Callable[[Any], Any], session_id: str = "", task_id: str = "",
                  turn_id: str = "", provider: str = "", base_url: str = "", api_mode: str = "", model: str = "",
                  **_: Any) -> Any:
    sid, task, turn = str(session_id or ""), str(task_id or ""), str(turn_id or "")
    plan = _take_arm(sid, task, turn) if (sid and task and turn) else None
    if plan is None:
        vt = N.REGISTRY.get(sid, task, turn) if (sid and task and turn) else None
        if vt is None or not isinstance(request, dict):
            return next_call(request)                 # every other request: untouched
        return _native_step(vt, request, next_call, provider=provider, base_url=base_url, api_mode=api_mode,
                            model=model, first=False)
    if not isinstance(request, dict):
        return next_call(request)
    home = _home()
    store = S.Store(home)
    if not plan.targets:                              # an "ask" or a refusal: text for the model, no media
        try:
            normalized = W.preflight(request, base_url)
            items = W.add_to_turn_message(list(normalized.get("input") or []), [W.note_part(plan.note)],
                                          plan.fingerprint)
        except Exception:
            return next_call(request)
        return _send(next_call, request, {"input": items}, store, sid, turn, "a note")

    try:
        reason = _fork_marker() or _env_block() or _chain_block() or _relay_block(sid)
        rule, route_reason = routes.match(provider, base_url, api_mode, model)
        reason = reason or route_reason
        if reason:
            raise _Refused(reason)
        policy = S.load_policy(home)
        conv = store.get(sid)
        if conv is None:
            raise _Refused("this conversation's Senses record is gone (forgotten)")
        if conv.paused:
            raise _Refused("Senses was paused in this conversation")
        audio_parts: list[dict] = []
        notes: list[str] = []
        sent: list[tuple[str, str]] = []
        video: Optional[tuple[Target, S.Item]] = None
        native_targets: list[tuple[Target, S.Item]] = []
        for target in plan.targets:
            item = conv.get(target.item_id)
            if item is None or item.state != "active":
                raise _Refused(f"“{target.label}” was stopped or forgotten")
            refusal = routes.allowed(rule, policy, target.mode)
            if refusal:
                raise _Refused(refusal)
            if target.mode == "video":
                if routes.video_mode(policy) != target.video_mode:
                    raise _Refused("the video setting on this computer changed since you asked; ask again")
                if target.video_mode == "native":
                    native_targets.append((target, item))
                else:
                    video = (target, item)
                continue
            start, end = _window_for(target, item)
            try:
                clip = M.decode_audio(item.path, item.identity, start=start, end=end)
            except M.MediaError as exc:
                if str(exc) == M.CHANGED:
                    store.update(sid, lambda c, i=item.id: (setattr(c.get(i), "state", "stopped") if c.get(i)
                                                            else None, c.event("identity_lost", item.label)),
                                 existing_only=True)
                raise _Refused(f"“{item.label}”: {exc}")
            span = (f", {_fmt_t(clip.start_s)} to {_fmt_t(clip.start_s + clip.duration_s)}"
                    if clip.start_s > 0 or (end is not None and end < item.duration_s - 0.05) else "")
            notes.append(f"“{item.label}” ({clip.duration_s:.1f} s{span})")
            audio_parts.append(W.audio_part(clip.data))
            sent.append((item.id, f"“{item.label}” (audio, {clip.duration_s:.1f} s{span}, "
                                  f"{len(clip.data) / 1048576:.1f} MiB)"))
            del clip
        normalized = W.preflight(request, base_url)
        parts: list[dict] = []
        if audio_parts:
            parts.append(W.note_part(
                f"The user attached {', '.join(notes)} in this conversation and asked you to listen. The decoded "
                f"audio follows as {'an input_audio part' if len(audio_parts) == 1 else 'input_audio parts, in that order'}"
                ", sent with this message only. Answer from what you hear."))
            parts += audio_parts
        if native_targets:
            if not N.bridge_available(normalized.get("tools")):
                raise _Refused("the Senses video bridge tool is not available in this conversation (Hermes loads it "
                               "at startup: keep the senses_desktop toolset on and restart Hermes Desktop after "
                               "enabling the plugin)")
            vt = N.Turn(sid=sid, task=task, turn=turn, fingerprint=plan.fingerprint, rule_name=rule.name,
                        hint=plan.hint, extra_parts=parts,
                        sources=[_native_source(t, i) for t, i in native_targets])
            audio_sent = sent
            del parts, audio_parts
    except Exception as exc:                          # fail closed: text only, visibly
        why = str(exc) if isinstance(exc, (_Refused, W.WireError, S.StoreError)) else f"internal {type(exc).__name__}"
        if not isinstance(exc, (_Refused, W.WireError, S.StoreError)):
            logger.warning("senses_desktop could not prepare the media (%s); sending text only", type(exc).__name__)
        _notice(sid, turn, f": did not send anything: {why}; nothing was sent.")
        try:
            store.update(sid, lambda c: c.event("refused", why), existing_only=True)
        except Exception:
            pass
        return next_call(request)
    if native_targets:
        N.REGISTRY.register(vt)
        return _native_step(vt, request, next_call, provider=provider, base_url=base_url, api_mode=api_mode,
                            model=model, first=True, audio_sent=audio_sent)
    try:
        if video is not None:
            target, item = video
            vparts, vwhat = _video_parts(target, item, plan.hint, sid, store)
            parts += vparts
            sent.append((item.id, vwhat))
        items = W.add_to_turn_message(list(normalized.get("input") or []), parts, plan.fingerprint)
        del parts, audio_parts
    except Exception as exc:                          # fail closed: text only, visibly
        why = str(exc) if isinstance(exc, (_Refused, W.WireError, S.StoreError)) else f"internal {type(exc).__name__}"
        if not isinstance(exc, (_Refused, W.WireError, S.StoreError)):
            logger.warning("senses_desktop could not prepare the media (%s); sending text only", type(exc).__name__)
        _notice(sid, turn, f": did not send anything: {why}; nothing was sent.")
        try:
            store.update(sid, lambda c: c.event("refused", why), existing_only=True)
        except Exception:
            pass
        return next_call(request)

    host = rule.display()
    what = " and ".join(s for _, s in sent)
    response = _send(next_call, request, {"input": items}, store, sid, turn,
                     "the video frames and audio" if video is not None else "the audio")
    del items
    _record_sent(store, sid, [i for i, _ in sent], what)
    _notice(sid, turn, f" sent {what} once, in this turn's first request to {host}. Nothing is kept in history; "
                       "later messages include it only if you ask again. "
                       f"{EXPERIMENTAL_VIDEO if video is not None else EXPERIMENTAL}")
    return response


def _video_parts(target: Target, item: S.Item, hint: str, sid: str, store: S.Store) -> tuple[list[dict], str]:
    """Adaptive window: the user's time selection (or the opening minute), frames at a rate that keeps at most
    MAX_VIDEO_FRAMES, each preceded by its timestamp, then the synchronised audio of exactly that window."""
    start, end = _window_for(target, item)
    if start >= item.duration_s:
        raise _Refused(f"“{item.label}” is only {_fmt_t(item.duration_s)} long")
    stop = min(item.duration_s, end if end is not None else start + M.MAX_READ_S, start + M.MAX_READ_S)
    length = max(0.1, stop - start)
    fps = max(0.25, min(MAX_VIDEO_FPS, MAX_VIDEO_FRAMES / length))
    try:
        window = M.read_window(item.path, item.identity, start=start, end=stop, fps=fps,
                               modalities=("frames", "audio") if item.has_audio else ("frames",))
    except M.MediaError as exc:
        if str(exc) == M.CHANGED:
            store.update(sid, lambda c, i=item.id: (setattr(c.get(i), "state", "stopped") if c.get(i) else None,
                                                    c.event("identity_lost", item.label)), existing_only=True)
        raise _Refused(f"“{item.label}”: {exc}")
    span = f"{_fmt_t(start)} to {_fmt_t(stop)}"
    more = (f" The whole video is {_fmt_t(item.duration_s)} long; the user can ask about another moment "
            "(for example “what happens at 1:20?”).") if (start > 0 or stop < item.duration_s - 0.05) else ""
    asked = f" The user is asking about {hint}." if hint else ""
    parts = [W.note_part(
        f"The user attached the video “{item.label}” in this conversation and asked you to watch it. Below are "
        f"{len(window.frames)} frames from {span} ({fps:g} per second), each after its timestamp"
        + (", then the audio of exactly that window as an input_audio part (synchronised: audio time 0 is "
           f"{_fmt_t(start)})" if window.audio is not None else "; the video has no sound")
        + f". Sent with this message only.{asked}{more}")]
    for frame in window.frames:
        parts.append({"type": "input_text", "text": f"[{_fmt_t(frame.timestamp_s)}]"})
        parts.append(W.image_part(frame.data, frame.mime))
    if window.audio is not None:
        parts.append(W.audio_part(window.audio.data))
    what = (f"“{item.label}” (adaptive window, video {span}: {len(window.frames)} frames"
            + (" with synchronised audio" if window.audio is not None else ", no sound") + ")")
    return parts, what


def _record_sent(store: S.Store, sid: str, item_ids: list[str], what: str) -> None:
    def apply(c: S.Conversation) -> None:
        for item_id in item_ids:
            item = c.get(item_id)
            if item is not None:
                item.sends += 1
        c.event("sent", what)
    try:
        store.update(sid, apply, existing_only=True)
    except Exception:
        pass


# --------------------------------------------------------------------------------------------------------------
# native video loop: one request of an armed watch turn (ordinary Hermes iteration, ONE next_call)
# --------------------------------------------------------------------------------------------------------------

def _native_source(target: Target, item: S.Item) -> N.Source:
    """The interval the user asked about (or the whole video), fixed for the turn. Reads never leave it."""
    start, end = _window_for(target, item)
    if start >= item.duration_s:
        raise _Refused(f"“{item.label}” is only {_fmt_t(item.duration_s)} long")
    stop = item.duration_s if end is None else min(item.duration_s, end)
    if stop <= start:
        raise _Refused(f"“{item.label}”: that time range is empty")
    try:
        info, _ident = M.inspect(item.path)
        width, height = info.width, info.height
    except M.MediaError:
        width = height = None                         # the reads re-check identity and fail closed themselves
    return N.Source(handle=N.new_handle(), item_id=item.id, label=item.label, path=item.path,
                    identity=tuple(item.identity), lo=round(start, 3), hi=round(stop, 3),
                    duration_s=item.duration_s, has_audio=item.has_audio, width=width, height=height)


def _native_gate(vt: N.Turn, store: S.Store, home: str, provider: str, base_url: str, api_mode: str,
                 model: str) -> None:
    """Every request of the turn re-checks everything; any failure ends media for the rest of the turn."""
    reason = _fork_marker() or _env_block() or _chain_block() or _relay_block(vt.sid)
    rule, route_reason = routes.match(provider, base_url, api_mode, model)
    reason = reason or route_reason
    if not reason and rule is not None and rule.name != vt.rule_name:
        reason = "this conversation's model route changed during the message"
    if reason:
        raise N.Refused(reason)
    if routes.video_mode(S.load_policy(home)) != "native":
        raise N.Refused("the operator switched off native video in the Senses policy")
    conv = store.get(vt.sid)
    if conv is None:
        raise N.Refused("this conversation's Senses record is gone (forgotten)")
    if conv.paused:
        raise N.Refused("Senses was paused in this conversation")
    for src in vt.sources:
        item = conv.get(src.item_id)
        if item is None or item.state != "active" or list(item.identity) != list(src.identity):
            raise N.Refused(f"“{src.label}” was stopped or forgotten")
    N.check_sources(vt)


def _native_step(vt: N.Turn, request: dict, next_call: Callable[[Any], Any], *, provider: str, base_url: str,
                 api_mode: str, model: str, first: bool, audio_sent: Optional[list] = None) -> Any:
    home = _home()
    store = S.Store(home)
    sid, turn = vt.sid, vt.turn
    plan: Optional[N.Plan] = None
    if vt.closed is None:
        try:
            _native_gate(vt, store, home, provider, base_url, api_mode, model)
            normalized = W.preflight(request, base_url)
            plan = N.materialise(vt, list(normalized.get("input") or []), normalized.get("tools"), first=first)
        except Exception as exc:                      # fail closed for the rest of the turn: text only, visibly
            known = isinstance(exc, (N.Refused, W.WireError, S.StoreError))
            why = str(exc) if known else f"internal {type(exc).__name__}"
            if not known:
                logger.warning("senses_desktop could not prepare the video (%s); sending text only",
                               type(exc).__name__)
            vt.closed = why
            sent_before = " after the reads listed below" if vt.log else ""
            _notice(sid, turn, f" stopped showing the video{sent_before}: {why}; nothing more was sent.")
            if M.CHANGED in why:
                ids = [s.item_id for s in vt.sources]
                try:
                    store.update(sid, lambda c: ([setattr(c.get(i), "state", "stopped") for i in ids if c.get(i)],
                                                 c.event("identity_lost", why)), existing_only=True)
                except Exception:
                    pass
            try:
                store.update(sid, lambda c: c.event("refused", why), existing_only=True)
            except Exception:
                pass
            plan = None
    if plan is None:
        response = next_call(request)                 # text only (bridge pairs stay plain receipts)
    else:
        what = "the video reads" if any(isinstance(o, dict) for o in vt.outputs.values()) else "the video reference"
        if first and audio_sent:
            what += " and the audio"
        body: dict[str, Any] = {"input": plan.items, "tools": plan.tools}
        response = _send(next_call, request, body, store, sid, turn, what)
        del body
        vt.requests += 1
        if first and audio_sent:
            _record_sent(store, sid, [i for i, _ in audio_sent], " and ".join(s for _, s in audio_sent))
            _notice(sid, turn, f" sent {' and '.join(s for _, s in audio_sent)} once, in this turn's first request. "
                               f"{EXPERIMENTAL}")
        if plan.new_reads:
            _record_reads(store, sid, vt, plan.new_reads)
        plan = None
    try:
        N.absorb(response, vt)
    except Exception as exc:
        logger.warning("senses_desktop could not absorb native video calls (%s)", type(exc).__name__)
    return response


def _record_reads(store: S.Store, sid: str, vt: N.Turn, entries: list) -> None:
    labels = {label for label, _ in entries}

    def apply(c: S.Conversation) -> None:
        for src in vt.sources:
            item = c.get(src.item_id)
            if item is not None and src.label in labels:
                item.sends += 1
        c.event("watched", "; ".join(f"{label} {text}" for label, text in entries)[:300])
    try:
        store.update(sid, apply, existing_only=True)
    except Exception:
        pass


llm_execution.__senses_desktop_middleware__ = True  # type: ignore[attr-defined]


def on_transform_llm_output(response_text: Any = "", session_id: Any = "", turn_id: Any = "",
                            **_: Any) -> Optional[str]:
    sid, turn = str(session_id or ""), str(turn_id or "")
    vt = N.REGISTRY.for_notice(sid, turn)
    if vt is not None and vt.requests and not vt.noticed and isinstance(response_text, str):
        vt.noticed = True
        _notice(sid, turn, N.summary(vt) + (f" {EXPERIMENTAL_NATIVE}" if vt.log else ""))
    with _lock:
        lines = _notices.pop((sid, turn), None)
    if not lines or not isinstance(response_text, str):
        return None
    return response_text.rstrip() + "\n\n" + "\n".join(f"> {line}" for line in lines)
