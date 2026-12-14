"""Where may media go? A provider-independent route table, decided per request from the live route Hermes passes
to ``llm_execution`` middleware (``provider, base_url, api_mode, model``).

Each rule names a wire adapter (how media is placed for that api_mode) and the most a route may ever carry. What a
route actually carries is that ceiling AND the operator policy (``store.load_policy``). Nothing here switches
provider, model, account or billing: a request on any other route simply carries no media, visibly.

Today there is one rule, the ChatGPT-subscription Codex route. Audio there is experimental (G1 accepted inline audio;
G2 perception failed 1/3, so it is never called proven). Video there is technically possible offline but CLOSED by
default; ``docs/DESKTOP.md`` gives the promotion path after the separate live gates G3/G4. A future provider is a new
rule plus, if its api_mode differs, a new adapter in ``wire.py``; the runtime does not change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Rule:
    name: str
    provider: str
    scheme_host: tuple[str, str]
    path: str
    api_mode: str
    model: str
    adapter: str
    audio_ceiling: bool
    video_ceiling: bool

    def display(self) -> str:
        return f"{self.scheme_host[1]}{self.path} model={self.model}"


RULES: tuple[Rule, ...] = (
    Rule(name="chatgpt-subscription-codex", provider="openai-codex", scheme_host=("https", "chatgpt.com"),
         path="/backend-api/codex", api_mode="codex_responses", model="gpt-6.3-astra", adapter="codex_responses",
         audio_ceiling=True, video_ceiling=True),
)


def match(provider: str, base_url: str, api_mode: str, model: str) -> tuple[Optional[Rule], Optional[str]]:
    """(rule, None) for an exact match, else (None, the reason in user words)."""
    parts = urlsplit(str(base_url or ""))
    for rule in RULES:
        if str(provider or "").strip().lower() != rule.provider:
            continue
        if (parts.scheme.lower(), (parts.hostname or "").lower()) != rule.scheme_host or parts.port not in (None, 443) \
                or parts.username or parts.password or parts.query or parts.fragment:
            continue
        if (parts.path or "").rstrip("/").lower() != rule.path or str(api_mode or "") != rule.api_mode:
            continue
        if str(model or "").strip() != rule.model:
            return None, f"this conversation's model is not {rule.model}"
        return rule, None
    return None, ("this conversation's model route is not one Senses sends media to "
                  f"(only {RULES[0].provider} {RULES[0].display()})")


VIDEO_MODES = ("native", "window")


def video_mode(policy: dict) -> Optional[str]:
    """The operator's chosen video mode ("native" | "window") or None (closed). The two are separate opt-ins: a
    request is only ever served in the mode chosen when the user asked, never silently in the other."""
    mode = policy.get("video")
    return mode if mode in VIDEO_MODES else None


def allowed(rule: Rule, policy: dict, mode: str) -> Optional[str]:
    """None when ``mode`` ("audio"/"video") may go on this route now, else why not."""
    if mode == "audio":
        if not rule.audio_ceiling:
            return "this route cannot take audio"
        if policy.get("audio") != "experimental":
            return "audio is switched off in the Senses policy on this computer"
        return None
    if not rule.video_ceiling:
        return "this route cannot take video"
    if video_mode(policy) is None:
        return ("watching video is not enabled on this route (the operator switched it off or has not opened it; "
                "it waits for a separate live check); you can ask me to listen to its soundtrack instead")
    return None
