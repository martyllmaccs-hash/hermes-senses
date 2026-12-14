"""S4: seeded synthetic stimulus generator (ffmpeg lavfi only). Used by the blind live probe and the production tests.

    make_audio_stimulus(seed, out_dir) -> (path, key)
        5 notes from 4 pitches, one with a buzzy (square-wave) timbre; no speech, no metadata, random file name.
        key = {"note_count": 5, "contour": "UDSU"-style string (U/D/S per step), "buzzy_note": 1-based int}

    make_video_stimulus(seed, out_dir) -> (path, key)
        8 s, 320x180, one square that changes quadrant and colour every second, one click at a seeded time; no text.
        key = {"click_time", "click_color", "click_quadrant", "later_color", "later_quadrant"}  # later = click + 2 s

Content is deterministic for a seed (bit-exact flags, one encoder thread); only the file name is random.
Nothing here is real media and nothing produced from it is evidence of perception.
"""

from __future__ import annotations

import random
import secrets
import subprocess
from pathlib import Path

PITCHES = (262.0, 330.0, 392.0, 523.0)          # C4 E4 G4 C5
COLORS = {"red": "0xff0000", "green": "0x00ff00", "blue": "0x0000ff", "yellow": "0xffff00"}
QUADRANTS = ("top-left", "top-right", "bottom-left", "bottom-right")
W, H, SECONDS = 320, 180, 8
NOTE_S = 0.7
_BASE = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-protocol_whitelist", "file",
         "-threads", "1"]
_EXACT = ["-map_metadata", "-1", "-map_chapters", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact",
          "-flags:v", "+bitexact"]


def _run(args: list[str]) -> None:
    done = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
    if done.returncode != 0:
        raise RuntimeError("ffmpeg could not generate the synthetic stimulus")


def _name(out_dir: Path, ext: str) -> Path:
    return Path(out_dir) / f"{secrets.token_hex(6)}.{ext}"


def make_audio_stimulus(seed: int, out_dir: Path) -> tuple[Path, dict]:
    rng = random.Random(seed)
    notes = list(PITCHES) + [rng.choice(PITCHES)]       # every pitch is used, one repeated
    rng.shuffle(notes)
    buzzy = rng.randint(1, 5)
    contour = "".join("U" if b > a else "D" if b < a else "S" for a, b in zip(notes, notes[1:]))
    fade = 0.03
    chains = []
    for i, freq in enumerate(notes, start=1):
        wave = (f"0.25*(gt(sin(2*PI*{freq:g}*t),0)*2-1)" if i == buzzy else f"0.4*sin(2*PI*{freq:g}*t)")
        chains.append(f"aevalsrc=exprs='{wave}':s=22050:d={NOTE_S},afade=t=in:d={fade},"
                      f"afade=t=out:st={NOTE_S - fade:g}:d={fade}[n{i}]")
    graph = ";".join(chains) + ";" + "".join(f"[n{i}]" for i in range(1, 6)) + "concat=n=5:v=0:a=1[out]"
    path = _name(out_dir, "wav")
    _run(_BASE + ["-filter_complex", graph, "-map", "[out]", "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le"]
         + _EXACT + ["-rf64", "never", "-f", "wav", f"file:{path}"])
    return path, {"note_count": 5, "contour": contour, "buzzy_note": buzzy}


def make_video_stimulus(seed: int, out_dir: Path) -> tuple[Path, dict]:
    rng = random.Random(seed)
    names = list(COLORS)
    seq: list[tuple[str, str]] = []
    for _ in range(SECONDS):
        color, quad = rng.choice(names), rng.choice(QUADRANTS)
        while seq and color == seq[-1][0]:
            color = rng.choice(names)
        while seq and quad == seq[-1][1]:
            quad = rng.choice(QUADRANTS)
        seq.append((color, quad))
    k = rng.randint(1, 5)
    click_time = k + 0.5
    boxes = []
    for sec, (color, quad) in enumerate(seq):
        x = (160 if quad.endswith("right") else 0) + 40
        y = (90 if quad.startswith("bottom") else 0) + 5
        boxes.append(f"drawbox=x={x}:y={y}:w=80:h=80:color={COLORS[color]}:t=fill:"
                     f"enable='between(t,{sec},{sec + 0.99})'")
    vsrc = f"color=c=black:s={W}x{H}:r=10:d={SECONDS}," + ",".join(boxes) + ",format=yuv420p"
    asrc = f"aevalsrc=exprs='0.9*sin(2*PI*2000*t)*between(t,{click_time},{click_time + 0.05})':s=16000:d={SECONDS}"
    path = _name(out_dir, "mp4")
    last: Exception | None = None
    for vcodec in (["-c:v", "libx264", "-preset", "veryfast", "-crf", "30", "-g", "10", "-x264-params", "no-info=1"],
                   ["-c:v", "mpeg4", "-q:v", "6", "-g", "10"]):
        try:
            _run(_BASE + ["-f", "lavfi", "-i", vsrc, "-f", "lavfi", "-i", asrc] + vcodec
                 + ["-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "48k", "-ac", "1", "-shortest"] + _EXACT
                 + ["-movflags", "+faststart", "-f", "mp4", f"file:{path}"])
            last = None
            break
        except RuntimeError as exc:
            last = exc
    if last is not None:
        raise last
    later = seq[k + 2]
    now = seq[k]
    return path, {"click_time": click_time, "click_color": now[0], "click_quadrant": now[1],
                  "later_color": later[0], "later_quadrant": later[1]}
