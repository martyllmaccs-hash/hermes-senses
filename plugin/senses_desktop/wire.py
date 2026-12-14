"""Wire adapter for Hermes' ``codex_responses`` api_mode (the only adapter today; see routes.py).

Same verified seam as the main plugin and the listen trial (pinned there by S1-S4, L5): the media goes only into
the copy of the request handed to ``next_call``, as ``extra_body["input"]`` built from Hermes' OWN Codex preflight of that request; Hermes preflights the original again inside
``next_call`` and the SDK merges ``extra_body`` last, so the caller's input wins. History, hooks and request dumps
never see it.

Shapes (the provider's public audio and video-understanding guides):
  audio part   {"type":"input_audio","audio_url":"data:audio/wav;base64,..."}
  frame part   {"type":"input_image","image_url":"data:image/jpeg;base64,..."} after an input_text timestamp
Audio parts (and the adaptive window's frames) go into the turn's own user message, once, in the turn's first
request. The native ``video_read`` loop is in native.py: Hermes' middleware contract makes ``next_call``
single-use per frame, so it runs across ordinary Hermes iterations through a startup-registered bridge tool.
"""

from __future__ import annotations

import base64
from typing import Any


class WireError(Exception):
    pass


def preflight(request: dict[str, Any], base_url: str) -> dict[str, Any]:
    """Hermes' own Codex preflight, exactly as ``agent/turn_api_call.py:_perform_api_call`` runs it."""
    from agent.codex_responses_adapter import drops_replay_item_ids
    from agent.transports import get_transport
    return get_transport("codex_responses").preflight_kwargs(
        request, allow_stream=False, drop_replay_item_ids=drops_replay_item_ids(base_url),
        sanitize_harmony_tokens=True)


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict)
                         and p.get("type") in ("input_text", "text"))
    return ""


def add_to_turn_message(items: list[dict[str, Any]], parts: list[dict[str, Any]], fingerprint: str
                        ) -> list[dict[str, Any]]:
    """Copy of ``items`` with ``parts`` appended to this turn's user message, which must be the last input item and
    contain the user's typed words (``fingerprint``)."""
    if not items:
        raise WireError("the request has no input")
    last = items[-1]
    if not isinstance(last, dict) or last.get("role") != "user" or last.get("type", "message") != "message":
        raise WireError("the request does not end with the user's message")
    if fingerprint and fingerprint not in _text_of(last.get("content")):
        raise WireError("the user's message in the request is not this turn's message")
    content = last.get("content")
    base = [{"type": "input_text", "text": content}] if isinstance(content, str) else [dict(p) for p in content]
    return [*items[:-1], {**last, "content": base + parts}]


def note_part(text: str) -> dict[str, Any]:
    return {"type": "input_text", "text": "[Hermes Senses] " + text}


def audio_part(wav: bytes) -> dict[str, Any]:
    return {"type": "input_audio", "audio_url": "data:audio/wav;base64," + base64.b64encode(wav).decode("ascii")}


def image_part(data: bytes, mime: str = "image/jpeg") -> dict[str, Any]:
    return {"type": "input_image", "image_url": f"data:{mime};base64," + base64.b64encode(data).decode("ascii")}
