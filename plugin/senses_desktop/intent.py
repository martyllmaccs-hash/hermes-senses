"""Does this message ask the conversation to listen, watch, revisit, seek, pause, resume, stop or forget?

Deterministic and local (no model call, no second analyst): ordinary wording, no exact phrase, no timestamps
required. Conservative by design: negations ("don't play it"), past tense ("I listened"), talk about the ability
("can you listen to audio in general?") and statements that merely mention a song are NOT requests. The plugin asks
instead of guessing when the target is unclear; this module only reports hints (kind words, ordinals, plural,
name words, a time window) for that choice.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

AUDIO_NOUNS = r"(?:song|songs|track|tracks|recording|recordings|audio|music|tune|melody|beat|vocals|lyrics|mix|demo|" \
              r"take|takes|soundtrack|sound|voice ?memo|podcast|album)"
VIDEO_NOUNS = r"(?:video|videos|clip|clips|movie|film|footage|scene|recording of the screen|screen recording)"
_REF = re.compile(r"(?<![\w/])@[a-zA-Z][\w-]*:(?:`[^`\n]+`|\"[^\"\n]+\"|'[^'\n]+'|\S+)")
_WORD = re.compile(r"[a-z0-9][a-z0-9']+")
_STOP = {"the", "and", "you", "can", "could", "please", "this", "that", "listen", "watch", "play", "again", "hear",
         "with", "from", "for", "one", "what", "about", "think", "tell", "it's", "its", "have", "look", "give",
         "song", "track", "video", "clip", "audio", "recording", "now", "then", "just", "more", "time", "once"}

_NEGATED = re.compile(r"\b(?:don'?t|do not|dont|no need to|never|without|not|can'?t|cannot|won'?t|shouldn'?t)\b"
                      r"[^.?!]{0,24}?\b(?:listen|hear|watch|play|look|replay|view)")
_PAST_OR_ABILITY = re.compile(
    r"\b(?:did|have) you (?:listen|hear|watch|play|look)\b|"
    r"\b(?:can|could|do) you (?:listen|hear|watch|view|play)(?: to)? (?:audio|music|sound|sounds|videos?)"
    r"(?: files?)?(?: in general| at all)?\s*\??\s*$|"
    r"\bin general\b")
_WATCH_OUT = re.compile(r"\bwatch (?:out|it,|yourself|your)\b|\bkeep watch\b")

_FORGET = re.compile(r"\b(?:forget|delete|remove|erase|discard)\b(?:[^.?!]{0,30})\b(?:it|this|that|them|"
                     + AUDIO_NOUNS + "|" + VIDEO_NOUNS + r"|attachments?|files?|everything|all)\b")
_STOP_RE = re.compile(r"^\s*(?:ok(?:ay)?[, ]+|please[, ]+)?stop(?: it| now| please)?\s*[.!]*\s*$|"
                      r"\bstop (?:listening|watching|playing|hearing)\b|\bstop (?:the |this |that )?(?:"
                      + AUDIO_NOUNS + "|" + VIDEO_NOUNS + r")\b")
_PAUSE = re.compile(r"(?<!un)\bpause\b")
_RESUME = re.compile(r"\b(?:resume|unpause)\b|\bcontinue (?:listening|watching|playing)\b|\bstart listening again\b")

_LISTEN_VERB = re.compile(r"\b(?:listen|listening|relisten|re-listen|hear|replay|have a listen|give it a listen|"
                          r"take a listen)\b|\bplay\b(?! (?:with|around|along))|"
                          r"\bhow (?:does|do) (?:it|this|that|they|these|the \w+) sound\b|"
                          r"\bwhat does (?:it|this|that) sound like\b")
_WATCH_VERB = re.compile(r"\b(?:watch|watching|rewatch|re-watch|view|look at|have a look|take a look|"
                         r"what happens|what's happening|what is happening|what's going on|what is going on)\b")
_REVISIT = re.compile(r"\b(?:again|once more|one more time|replay|rewatch|re-watch|relisten|re-listen|go back|"
                      r"rewind|skip to|jump to|from the (?:start|beginning|top))\b")
_CHECK_OUT = re.compile(r"\bcheck (?:it |this |that )?out\b|\breview\b")
_OPINION = re.compile(r"\bwhat do you (?:think|make) (?:of|about)\b")
_QUESTION = re.compile(r"\?|^\s*(?:what|what's|which|who|how|when|where|why|is|are|does|do|can|could)\b")
_AUDIO_N = re.compile(r"\b" + AUDIO_NOUNS + r"\b")
_VIDEO_N = re.compile(r"\b" + VIDEO_NOUNS + r"\b")

_TS = r"(?:\d{1,2}:\d{2}(?::\d{2})?)"
_DUR = r"(?:\d+(?:\.\d+)?\s*(?:s|sec|secs|second|seconds|m|min|mins|minute|minutes)\b)"
_T = rf"(?:{_TS}|{_DUR})"
_RANGE = re.compile(rf"(?:from |between )?({_T})\s*(?:-|–|to|and|until|till)\s*({_T})")
_FIRST = re.compile(rf"\bfirst ({_DUR})")
_LAST = re.compile(rf"\blast ({_DUR})")
_START = re.compile(r"\bfrom the (?:start|beginning|top)\b|\bfrom the very beginning\b")
_SINGLE = re.compile(rf"(?:\bfrom|\bat|\bstart(?:ing)? at|\bstart from|\bgo back to|\bskip to|\bjump to|"
                     rf"\baround|\bafter)\s+({_T})|({_TS})")
_ORDINAL = re.compile(r"\bthe (first|1st|second|2nd|third|3rd|last|latest|newest|most recent)\b(?!\s*\d)")
_ORDINALS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "last": -1, "latest": -1,
             "newest": -1, "most recent": -1}
_PLURAL = re.compile(r"\b(?:both|all of them|all of these|all three|all two|these|each of them|them all)\b")


@dataclass(frozen=True)
class Intent:
    action: str = "none"           # none | listen | watch | pause | resume | stop | forget
    revisit: bool = False
    window: Optional[tuple[float, Optional[float]]] = None
    window_from_end: Optional[float] = None
    kinds: frozenset = field(default_factory=frozenset)
    ordinal: Optional[int] = None
    plural: bool = False
    words: frozenset = field(default_factory=frozenset)


def seconds_of(token: str) -> float:
    token = token.strip()
    if ":" in token:
        parts = [int(p) for p in token.split(":")]
        total = 0
        for p in parts:
            total = total * 60 + p
        return float(total)
    m = re.match(r"(\d+(?:\.\d+)?)\s*([a-z]+)", token)
    if not m:
        return float(token)
    value, unit = float(m.group(1)), m.group(2)
    return value * 60 if unit.startswith("m") else value


def _times(text: str) -> tuple[Optional[tuple[float, Optional[float]]], Optional[float]]:
    if m := _RANGE.search(text):
        a, b = seconds_of(m.group(1)), seconds_of(m.group(2))
        if b > a:
            return (a, b), None
    if m := _FIRST.search(text):
        return (0.0, seconds_of(m.group(1))), None
    if m := _LAST.search(text):
        return None, seconds_of(m.group(1))
    if _START.search(text):
        return (0.0, None), None
    if m := _SINGLE.search(text):
        return (seconds_of(m.group(1) or m.group(2)), None), None
    return None, None


def normalise(text: str) -> str:
    text = _REF.sub(" it ", str(text or ""))
    text = text.replace("’", "'").replace("‘", "'").lower()
    return re.sub(r"[ \t]+", " ", text).strip()


def classify(text: str) -> Intent:
    t = normalise(text)
    if not t:
        return Intent()
    kinds = frozenset(k for k, rx in (("audio", _AUDIO_N), ("video", _VIDEO_N)) if rx.search(t))
    m = _ORDINAL.search(t)
    ordinal = _ORDINALS.get(m.group(1)) if m else None
    plural = bool(_PLURAL.search(t))
    words = frozenset(w.strip("'") for w in _WORD.findall(t) if len(w) >= 3 and w not in _STOP)
    hints = dict(kinds=kinds, ordinal=ordinal, plural=plural, words=words)

    if _FORGET.search(t) and not re.search(r"\bdon'?t forget\b|\bdo not forget\b", t):
        return Intent(action="forget", **hints)
    if _STOP_RE.search(t):
        return Intent(action="stop", **hints)
    if _RESUME.search(t):
        return Intent(action="resume", **hints)
    if _PAUSE.search(t):
        return Intent(action="pause", **hints)
    if _NEGATED.search(t) or _PAST_OR_ABILITY.search(t):
        return Intent(**hints)
    t2 = _WATCH_OUT.sub(" ", t)
    window, from_end = _times(t2)
    revisit = bool(_REVISIT.search(t2)) or window is not None or from_end is not None
    listen, watch = bool(_LISTEN_VERB.search(t2)), bool(_WATCH_VERB.search(t2))
    question = bool(_QUESTION.search(t2))
    action = "none"
    if listen and re.search(r"\bplay\b", t2) and "video" in kinds and not re.search(r"\blisten|\bhear", t2):
        action = "watch"
    elif listen:
        action = "listen"
    elif watch:
        action = "watch"
    elif _OPINION.search(t2) or _CHECK_OUT.search(t2) or (question and kinds and not re.search(
            r"\b(?:called|named|title|titled|by whom|who (?:wrote|made|sang))\b", t2)):
        action = "watch" if kinds == {"video"} else ("listen" if kinds or _OPINION.search(t2) else "none")
        if action == "listen" and _OPINION.search(t2) and not kinds and not re.search(
                r"\bof (?:it|this|that)\s*[?.!]*$|\babout (?:it|this|that)\s*[?.!]*$", t2):
            action = "none"
    elif revisit and (window is not None or from_end is not None or re.search(r"\bgo back|\brewind|\bskip|\bjump", t2)
                      or (len(t2.split()) <= 5 and re.fullmatch(
                          r"\W*(?:(?:ok|okay|yes|now|please|and|so)\W+)*(?:one more time|once more|again|replay it|"
                          r"replay|from the top)(?:\W+(?:please|then|now))*\W*", t2))):
        action = "watch" if window is not None and "audio" not in kinds else "listen"
        if action == "watch" and "audio" in kinds:
            action = "listen"
    if action == "none":
        return Intent(**hints)
    if action == "watch" and kinds == {"audio"}:
        action = "listen"
    return Intent(action=action, revisit=revisit, window=window, window_from_end=from_end, **hints)
