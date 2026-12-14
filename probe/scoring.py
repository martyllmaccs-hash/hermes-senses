"""Blind-probe scoring and decision rule (O4). Pure functions, unit-tested offline.

Outcome per run (one stimulus, one conversation; set in probe/live_probe.py):
  rejected      the endpoint answered a 4xx that NAMES a media field/type of this modality (Senses recorded a
                rejection; size, context and unattributed 4xx answers are inconclusive, see errors.py)
  inconclusive  the wire did not show the required accepted deliveries (audio: accepted audio bytes in the turn;
                video: an accepted read in turn 1 AND a new accepted read on the follow-up turn), 5xx/timeout/
                transport error, request cap reached, refusal by a Senses gate, or a missing answer
  accepted      the required deliveries were accepted; ``correct`` says whether the answer matched

Arm verdict (audio and video are decided independently):
  pass          every run accepted, all 3 seeded runs correct, and BOTH controls incorrect
  rejected      any run rejected                       -> capability recorded as rejected for this route
  inconclusive  any run inconclusive (and none rejected) -> nothing concluded; no capability change
  fail          all accepted but the correctness rule not met -> accepted, not perceived
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

REQUIRED_SEEDS = 3


@dataclass
class RunResult:
    arm: str                       # "audio" | "video"
    kind: str                      # "seed" | "control_none" | "control_wrong"
    seed_label: str
    outcome: str                   # "accepted" | "rejected" | "inconclusive"
    correct: bool = False
    evidence: dict[str, Any] = field(default_factory=dict)


def parse_answer(text: Optional[str]) -> Optional[dict[str, Any]]:
    if not text:
        return None
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _norm(value: Any) -> str:
    return re.sub(r"[\s_\-]+", "", str(value).strip().lower())


def score_audio(answer: Optional[dict[str, Any]], key: dict[str, Any]) -> bool:
    if not answer:
        return False
    try:
        return (int(answer.get("note_count")) == int(key["note_count"])
                and _norm(answer.get("contour")) == _norm(key["contour"])
                and int(answer.get("buzzy_note")) == int(key["buzzy_note"]))
    except (TypeError, ValueError):
        return False


def score_video(answers: list[Optional[dict[str, Any]]], key: dict[str, Any]) -> bool:
    if len(answers) != 2 or not all(answers):
        return False
    first, second = answers
    return (_norm(first.get("color")) == _norm(key["click_color"])
            and _norm(first.get("quadrant")) == _norm(key["click_quadrant"])
            and _norm(second.get("color")) == _norm(key["later_color"])
            and _norm(second.get("quadrant")) == _norm(key["later_quadrant"]))


def decide_arm(runs: list[RunResult]) -> dict[str, Any]:
    if not runs:
        return {"verdict": "inconclusive", "why": "no runs"}
    rejected = [r for r in runs if r.outcome == "rejected"]
    if rejected:
        return {"verdict": "rejected", "why": "endpoint rejected this modality",
                "evidence": [r.evidence for r in rejected]}
    inconclusive = [r for r in runs if r.outcome != "accepted"]
    if inconclusive:
        return {"verdict": "inconclusive", "why": "not every request was delivered and accepted",
                "evidence": [r.evidence for r in inconclusive]}
    seeds = [r for r in runs if r.kind == "seed"]
    controls = {r.kind: r for r in runs if r.kind.startswith("control")}
    if len(seeds) < REQUIRED_SEEDS or set(controls) != {"control_none", "control_wrong"}:
        return {"verdict": "inconclusive", "why": "incomplete run set"}
    if all(r.correct for r in seeds) and not any(r.correct for r in controls.values()):
        return {"verdict": "pass", "why": "3/3 seeds correct, both controls failed"}
    return {"verdict": "fail", "why": "accepted but not perceived (correctness rule not met)",
            "seeds_correct": sum(r.correct for r in seeds),
            "controls_correct": [k for k, r in controls.items() if r.correct]}


GATES = {"audio": ("G1", "G2"), "video": ("G3", "G4")}


def gate_report(arm: str, verdict: dict[str, Any]) -> dict[str, str]:
    accept_gate, perceive_gate = GATES[arm]
    v = verdict["verdict"]
    accepted = {"pass": "pass", "fail": "pass", "rejected": "fail", "inconclusive": "inconclusive"}[v]
    perceived = {"pass": "pass", "fail": "fail", "rejected": "not reached", "inconclusive": "inconclusive"}[v]
    return {accept_gate: accepted, perceive_gate: perceived}


def as_json(runs: list[RunResult]) -> list[dict[str, Any]]:
    return [asdict(r) for r in runs]
