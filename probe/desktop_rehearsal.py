"""Offline rehearsal (FIXTURE) of the EXACT Desktop native video implementation (plugin/senses_desktop, policy native).

This is the rehearsal the video promotion of senses_desktop rests on. ``probe/live_probe.py`` exercises the MAIN
plugin's loop (``plugin/hermes_senses``), a different implementation, and its results must not be used to open
video for senses_desktop.

What runs (all offline, loopback only, blank home under .scratch/tmp; never .scratch/probe, never a real profile):

* the plugin copied into a fresh Hermes home exactly as installed, Hermes' own Desktop entry points (``file.attach``,
  ``_prepare_turn_input``, ``_invoke_agent``) on the real route shape (``openai-codex``,
  ``https://chatgpt.com/backend-api/codex`` rewritten to a loopback fixture server, ``codex_responses``,
  ``gpt-6.3-astra``, platform ``desktop``), Tool Search on (Hermes' default; the bridge is dispatched through
  ``tool_call``) or off (``--tool-search off``: dispatched directly);
* seeded synthetic stimuli (``tests/fixtures/gen_media.make_video_stimulus``: a square that changes colour and
  quadrant every second, one click at a seeded time);
* a scripted fixture model that knows NO answer key. It answers only from bytes on its wire: it asks for the audio,
  finds the click in the delivered WAV, asks for frames around it, decodes the delivered JPEG at the click and
  reads the square's colour and quadrant from the pixels. Turn 2 ("two seconds after the click") is a new user turn
  with a new handle; the model must read again (earlier reads are not replayed into another turn).
* controls: video policy closed (nothing may be delivered; the fixture answers "none"), and a seed whose answer is
  scored against ANOTHER seed's key (must be wrong).

A correct answer here proves the plumbing delivered correct, synchronised frames and audio for model-chosen ranges
through the production code. It never proves perception by any real model (that is the separate live gate G3/G4,
which needs its own approval and a live arm of THIS implementation, not built).

Usage (isolated, as the suite runs it):  timeout 595 bash tests/run.sh probe/desktop_rehearsal.py
Evidence (no media, no paths): .scratch/desktop_rehearsal/<timestamp>/evidence.json
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from probe.scoring import score_video  # noqa: E402

NONE_ANSWER = {"color": "none", "quadrant": "none"}
PROMPT_1 = ("watch {ref} and tell me, when the click sounds, what colour is the square and which quadrant is it in? "
            "Reply with only JSON {{\"color\":..., \"quadrant\":..., \"click_time\":...}}.")
PROMPT_2 = ("same video: exactly two seconds after the click, what colour is the square and which quadrant? Watch it "
            "again and reply with only JSON {\"color\":..., \"quadrant\":...}.")
COLORS = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255), "yellow": (255, 255, 0)}
QUADS = {(0, 0): "top-left", (1, 0): "top-right", (0, 1): "bottom-left", (1, 1): "bottom-right"}
FRAME_W, FRAME_H = 64, 36


# --------------------------------------------------------------------------------------------------------------
# what the fixture model can do with its wire (no key)
# --------------------------------------------------------------------------------------------------------------

def _items(body: dict) -> list[dict]:
    return [i for i in body.get("input") or [] if isinstance(i, dict)]


def _handle(body: dict) -> Optional[str]:
    refs = [p.get("video_id") for it in _items(body) if isinstance(it.get("content"), list) for p in it["content"]
            if isinstance(p, dict) and p.get("type") == "input_video_reference"]
    return str(refs[-1]) if refs else None


def _this_turn(body: dict) -> list[dict]:
    """Items after the last user message (this turn's tool loop)."""
    items = _items(body)
    last = max((i for i, it in enumerate(items) if it.get("role") == "user"), default=-1)
    return items[last + 1:]


def _outputs(body: dict) -> list[tuple[dict, dict]]:
    tail = _this_turn(body)
    calls = {it.get("call_id"): it for it in tail if it.get("type") == "video_read_call"}
    return [(calls[o["call_id"]], o["output"]) for o in tail
            if o.get("type") == "video_read_call_output" and o.get("call_id") in calls
            and isinstance(o.get("output"), dict)]


def _b64(url: str) -> bytes:
    head, _, data = url.partition(",")
    return base64.b64decode(data) if head.endswith(";base64") else b""


def click_time(audio: dict) -> Optional[float]:
    """First loud sample in the delivered WAV, plus the read's start: when the click sounds."""
    with wave.open(io.BytesIO(_b64(audio["audio_url"]))) as w:
        rate, ch = w.getframerate(), w.getnchannels()
        pcm = w.readframes(w.getnframes())
    samples = struct.unpack(f"<{len(pcm) // 2}h", pcm)[::ch]
    for n, s in enumerate(samples):
        if abs(s) > 8000:
            return round(float(audio["start_seconds"]) + n / rate, 2)
    return None


def square(jpeg: bytes) -> dict:
    """Colour and quadrant of the square in a delivered JPEG frame (decoded with ffmpeg, pixels only)."""
    done = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "image2pipe", "-c:v",
                           "mjpeg", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                          input=jpeg, capture_output=True, timeout=30)
    raw = done.stdout
    w, h = FRAME_W, FRAME_H
    if len(raw) != w * h * 3:
        return dict(NONE_ANSWER)
    best = None
    for (qx, qy), quad in QUADS.items():
        x0, y0 = qx * w // 2, qy * h // 2
        acc = [0, 0, 0]
        n = 0
        for y in range(y0 + h // 8, y0 + h // 2 - h // 8):
            for x in range(x0 + w // 8, x0 + w // 2 - w // 8):
                i = (y * w + x) * 3
                for c in range(3):
                    acc[c] += raw[i + c]
                n += 1
        mean = tuple(a / n for a in acc)
        if best is None or sum(mean) > sum(best[1]):
            best = (quad, mean)
    quad, mean = best
    color = min(COLORS, key=lambda k: sum((a - b) ** 2 for a, b in zip(COLORS[k], mean)))
    return {"color": color, "quadrant": quad}


def _frame_at(out: dict, t: float) -> Optional[bytes]:
    frames = [f for f in out.get("frames") or [] if float(f["timestamp_seconds"]) <= t + 1e-6]
    return _b64(frames[-1]["image_url"]) if frames else None


def oracle():
    """The scripted fixture model. Sees only the request body."""
    from tests.fixtures.fake_responses_server import Reply, text_message, video_read_call
    state: dict[str, Any] = {"n": 0}

    def call(handle, start, end, **kw):
        state["n"] += 1
        return Reply([video_read_call(f"call_rh{state['n']}", handle, start, end, item_id=f"vrc_rh{state['n']}",
                                      **kw)])

    def step(body: dict) -> Any:
        handle = _handle(body)
        if handle is None:
            return Reply([text_message(json.dumps(NONE_ANSWER))])
        outs = _outputs(body)
        prior = [it for it in _items(body) if it.get("role") == "assistant"]
        second_turn = any("click_time" in json.dumps(it) for it in prior)
        clicks = [click_time(o["audio"]) for _c, o in outs if "audio" in o]
        clicks = [c for c in clicks if c is not None]
        if second_turn:
            remembered = None
            for it in prior:
                content = it.get("content")
                parts = [{"text": content}] if isinstance(content, str) else content or []
                for part in parts:
                    text = part.get("text", "") if isinstance(part, dict) else ""
                    text = text.split("\n\n> Hermes Senses")[0].strip()      # its own reply, not the notice
                    if "click_time" in text:
                        try:
                            remembered = float(json.loads(text)["click_time"])
                        except (ValueError, KeyError, TypeError):
                            pass
            if remembered is None:
                return Reply([text_message(json.dumps(NONE_ANSWER))])
            target = remembered + 2.0
        else:
            if not clicks:
                return call(handle, 0, 8, fps=1, modalities=("audio",))
            target = clicks[-1]
        for _c, o in outs:
            jpeg = _frame_at(o, target) if "frames" in o else None
            if jpeg is not None and float(o["frames"][0]["timestamp_seconds"]) <= target:
                answer = square(jpeg)
                if not second_turn:
                    answer["click_time"] = target
                return Reply([text_message(json.dumps(answer))])
        start = float(int(target))
        return call(handle, start, start + 1.0, fps=4, width=FRAME_W, height=FRAME_H, modalities=("frames",))
    return step


# --------------------------------------------------------------------------------------------------------------
# runs
# --------------------------------------------------------------------------------------------------------------

def one_run(seed: int, *, policy_video: str, tool_search: str, key_seed: Optional[int] = None) -> dict[str, Any]:
    from tests.e2e_fixture import desktop_common as D
    from tests.e2e_fixture import listen_common as L
    from tests.fixtures.fake_responses_server import FakeResponsesServer
    from tests.fixtures.gen_media import make_video_stimulus
    extra = 'tools:\n  tool_search:\n    enabled: "off"\n' if tool_search == "off" else ""
    home = D.setup_home(f"rehearse-{seed}", policy={"video": policy_video}, extra_config=extra)
    for sub in ("Downloads", "keys"):
        (home / sub).mkdir(mode=0o700, exist_ok=True)
    stim, key = make_video_stimulus(seed, home / "Downloads")
    if key_seed is not None:
        _p, key = make_video_stimulus(key_seed, home / "keys")
    srv = FakeResponsesServer([oracle()] * 12, strict_replay_ids=True).start()
    desk = None
    answers: list[Optional[dict]] = []
    deliveries: list[dict] = []
    try:
        with L.CodexRedirect(srv.base_url) as redirect:
            agent = L.make_agent(toolsets=("todo", "senses_desktop"))
            desk = D.Desk(home, agent)
            ref = desk.attach(stim)
            for prompt in (PROMPT_1.format(ref=ref), PROMPT_2):
                n0 = len(srv.requests)
                result = desk.turn(prompt)
                text = (result.get("final_response") or "").split("\n\n> Hermes Senses")[0].strip()
                try:
                    answers.append(json.loads(text))
                except ValueError:
                    answers.append(None)
                reads = [{"start": c.get("start_seconds"), "end": c.get("end_seconds"),
                          "frames": len(o.get("frames") or []), "audio": "audio" in o}
                         for body in srv.requests[n0:] for c, o in _outputs(body)]
                deliveries.append({"requests": len(srv.requests) - n0, "reads": reads,
                                   "notice": [ln for ln in (result.get("final_response") or "").splitlines()
                                              if ln.startswith("> Hermes Senses")]})
        refused = list(redirect.refused)
    finally:
        srv.stop()
        if desk is not None:
            desk.close()
    media_on_wire = any("data:image/" in json.dumps(b) or "data:audio/" in json.dumps(b) for b in srv.requests)
    return {"seed": seed, "policy_video": policy_video, "tool_search": tool_search, "scored_against": key_seed,
            "answers": answers, "correct": score_video(answers, key), "deliveries": deliveries,
            "media_on_wire": media_on_wire, "strict_rejections": len(srv.strict_rejections),
            "non_loopback_refused": refused}


def rehearse(seeds: list[int], tool_search: str = "on") -> dict[str, Any]:
    runs = [one_run(s, policy_video="native", tool_search=tool_search) for s in seeds]
    control_none = one_run(seeds[0], policy_video="closed", tool_search=tool_search)
    control_wrong = one_run(seeds[0], policy_video="native", tool_search=tool_search,
                            key_seed=next(s for s in range(seeds[0] + 1, seeds[0] + 50)
                                          if _keys_differ(seeds[0], s)))
    ok_runs = all(r["correct"] and r["media_on_wire"] and not r["strict_rejections"] and not r["non_loopback_refused"]
                  and all(d["reads"] for d in r["deliveries"]) for r in runs)
    ok_none = not control_none["media_on_wire"] and not control_none["correct"]
    ok_wrong = not control_wrong["correct"]
    return {"implementation": "plugin/senses_desktop (native video_read loop)", "mode": "FIXTURE rehearsal",
            "verdict": "rehearsal-pass" if ok_runs and ok_none and ok_wrong else "rehearsal-fail",
            "runs": runs, "control_none": control_none, "control_wrong": control_wrong,
            "note": "Plumbing only: a scripted fixture model answered from wire bytes. Not perception. Does not "
                    "open video; the live gate for this implementation is separate and unrun."}


def _keys_differ(a: int, b: int) -> bool:
    import random
    from tests.fixtures import gen_media as G
    # cheap: compare the seeded sequences without encoding (same RNG order as make_video_stimulus)

    def seq(seed: int):
        rng = random.Random(seed)
        names, out = list(G.COLORS), []
        for _ in range(G.SECONDS):
            color, quad = rng.choice(names), rng.choice(G.QUADRANTS)
            while out and color == out[-1][0]:
                color = rng.choice(names)
            while out and quad == out[-1][1]:
                quad = rng.choice(G.QUADRANTS)
            out.append((color, quad))
        k = rng.randint(1, 5)
        return out[k], out[k + 2]
    return seq(a)[0] != seq(b)[0] and seq(a)[1] != seq(b)[1]


def main(argv: Optional[list[str]] = None) -> int:
    from tests import harness
    harness.assert_isolated()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="*", default=[11, 12])
    ap.add_argument("--tool-search", choices=["on", "off"], default="on")
    args = ap.parse_args(argv)
    report = rehearse(list(args.seeds), args.tool_search)
    out = REPO / ".scratch" / "desktop_rehearsal" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    (out / "evidence.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({"verdict": report["verdict"], "evidence": str(out.relative_to(REPO) / "evidence.json"),
                      "runs": [(r["seed"], r["correct"], [len(d["reads"]) for d in r["deliveries"]])
                               for r in report["runs"]],
                      "control_none_media": report["control_none"]["media_on_wire"],
                      "control_wrong_correct": report["control_wrong"]["correct"]}))
    return 0 if report["verdict"] == "rehearsal-pass" else 1


if __name__ == "__main__":
    sys.exit(main())
