"""Synthetic test media in every container the Desktop connection supports (ffmpeg lavfi only, no real media).

    make(kind, out_dir, *, seconds=2.0, name=None) -> Path

Every file carries the metadata canary ``TAG_CANARY`` (title tag) where the container allows it, and the audio-only
formats that can hold one carry a cover picture, so tests can assert that tags and covers never reach the wire.
``song_aac`` is the raw ADTS AAC shape with an ID3v2 tag and an APIC cover in front (a common ``song.aac`` download):
its first bytes are ``ID3``, not an ADTS sync word, and an MPEG-audio sniffer misreads it.
Nothing produced here is real media or evidence of perception.
"""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path
from typing import Optional

TAG_CANARY = "SECRET-TITLE-7f3a"
_BASE = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-threads", "1"]
COVER_SPEC = "color=c=red:s=16x16:d=1"

KINDS = ("song_aac", "aac", "mp3", "wav", "flac", "m4a", "ogg", "mp4", "mov", "mkv", "webm", "mkv_two_audio",
         "mp4_silent", "mp4_cover")
EXT = {"song_aac": "aac", "aac": "aac", "mp3": "mp3", "wav": "wav", "flac": "flac", "m4a": "m4a", "ogg": "ogg",
       "mp4": "mp4", "mov": "mov", "mkv": "mkv", "webm": "webm", "mkv_two_audio": "mkv", "mp4_silent": "mp4", "mp4_cover": "mp4"}


def _run(args: list[str]) -> None:
    done = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
    if done.returncode != 0:
        raise RuntimeError("ffmpeg could not generate synthetic media: " + done.stderr.decode()[-300:])


def _tone(seconds: float, freq: float = 440.0, rate: int = 44100) -> list[str]:
    return ["-f", "lavfi", "-i", f"sine=f={freq:g}:d={seconds:g}:sample_rate={rate}"]


def _video(seconds: float) -> list[str]:
    return ["-f", "lavfi", "-i", f"testsrc=s=160x90:r=10:d={seconds:g}"]


def _cover(out_dir: Path) -> Path:
    cover = out_dir / ".cover.jpg"
    if not cover.exists():
        _run(_BASE + ["-f", "lavfi", "-i", COVER_SPEC, "-frames:v", "1", "-c:v", "mjpeg", "-f", "image2", str(cover)])
    return cover


def _id3_with_cover(title: str, jpeg: bytes) -> bytes:
    def syncsafe(n: int) -> bytes:
        return bytes([(n >> 21) & 127, (n >> 14) & 127, (n >> 7) & 127, n & 127])

    def frame(fid: bytes, body: bytes) -> bytes:
        return fid + struct.pack(">I", len(body)) + b"\0\0" + body
    body = (frame(b"TIT2", b"\x03" + title.encode()) + frame(b"APIC", b"\x00image/jpeg\x00\x03\x00" + jpeg)
            + b"\0" * 32)
    return b"ID3\x03\x00\x00" + syncsafe(len(body)) + body


def make(kind: str, out_dir: Path, *, seconds: float = 2.0, name: Optional[str] = None, freq: float = 440.0) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / (name or f"{kind}.{EXT[kind]}")
    meta = ["-metadata", f"title={TAG_CANARY}"]
    cover = _cover(out_dir)
    if kind == "song_aac":
        raw = out_dir / ".raw.adts"
        _run(_BASE + _tone(seconds, freq) + ["-c:a", "aac", "-b:a", "64k", "-f", "adts", str(raw)])
        path.write_bytes(_id3_with_cover(TAG_CANARY, cover.read_bytes()) + raw.read_bytes())
        raw.unlink()
    elif kind == "aac":
        _run(_BASE + _tone(seconds, freq) + ["-c:a", "aac", "-b:a", "64k", "-f", "adts", str(path)])
    elif kind == "mp3":
        _run(_BASE + _tone(seconds, freq) + ["-i", str(cover), "-map", "0:a", "-map", "1:v", "-c:a", "libmp3lame",
                                             "-b:a", "64k", "-c:v", "copy", "-disposition:v", "attached_pic",
                                             "-id3v2_version", "3"] + meta + ["-f", "mp3", str(path)])
    elif kind == "wav":
        _run(_BASE + _tone(seconds, freq, 22050) + ["-c:a", "pcm_s16le"] + meta + ["-f", "wav", str(path)])
    elif kind == "flac":
        _run(_BASE + _tone(seconds, freq) + ["-i", str(cover), "-map", "0:a", "-map", "1:v", "-c:a", "flac",
                                             "-c:v", "copy", "-disposition:v", "attached_pic"] + meta
             + ["-f", "flac", str(path)])
    elif kind == "m4a":
        _run(_BASE + _tone(seconds, freq) + ["-i", str(cover), "-map", "0:a", "-map", "1:v", "-c:a", "aac",
                                             "-b:a", "64k", "-c:v", "copy", "-disposition:v", "attached_pic"] + meta
             + ["-f", "ipod", str(path)])
    elif kind == "ogg":
        _run(_BASE + _tone(seconds, freq) + ["-c:a", "libvorbis"] + meta + ["-f", "ogg", str(path)])
    elif kind in ("mp4", "mov"):
        _run(_BASE + _video(seconds) + _tone(seconds, freq) + ["-c:v", "libx264", "-preset", "veryfast",
                                                                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "64k",
                                                                "-shortest"] + meta
             + ["-f", "mp4" if kind == "mp4" else "mov", str(path)])
    elif kind == "mp4_cover":
        # Music in a plain mp4 (brand isom, not M4A) with cover art: the cover is a video-typed stream marked
        # attached_pic and must never make this a video.
        _run(_BASE + _tone(seconds, freq) + ["-i", str(cover), "-map", "0:a", "-map", "1:v", "-c:a", "aac",
                                             "-b:a", "64k", "-c:v", "copy", "-disposition:v", "attached_pic"] + meta
             + ["-f", "mp4", str(path)])
    elif kind == "mp4_silent":
        _run(_BASE + _video(seconds) + ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p"] + meta
             + ["-f", "mp4", str(path)])
    elif kind == "mkv":
        _run(_BASE + _video(seconds) + _tone(seconds, freq) + ["-c:v", "mpeg4", "-c:a", "libvorbis", "-shortest"]
             + meta + ["-f", "matroska", str(path)])
    elif kind == "webm":
        _run(_BASE + _video(seconds) + _tone(seconds, freq) + ["-c:v", "libvpx", "-b:v", "200k", "-c:a", "libopus",
                                                                "-shortest"] + meta + ["-f", "webm", str(path)])
    elif kind == "mkv_two_audio":
        # Track 0: commentary at 220 Hz (not default); track 1: main at `freq`, marked default.
        _run(_BASE + _video(seconds) + _tone(seconds, 220.0) + _tone(seconds, freq)
             + ["-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:v", "mpeg4", "-c:a", "libvorbis",
                "-disposition:a:0", "0", "-disposition:a:1", "default", "-shortest"] + meta
             + ["-f", "matroska", str(path)])
    else:
        raise ValueError(kind)
    return path
