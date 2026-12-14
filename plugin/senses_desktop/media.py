"""Media layer of the Desktop connection: verify, probe, select tracks, decode a bounded window.

Adapted from the main plugin's tested runner (``plugin/hermes_senses/media/ffrun.py``, ``probe.py``,
``extract.py``) and kept self-contained, because this plugin installs on its own. The rules:

* The input is a descriptor this module opened with ``O_NOFOLLOW`` (a final-component symlink is refused; a FIFO
  cannot hang the open). It must be a regular file whose identity (device, inode, size, mtime) equals the one
  recorded when the user attached it, and ``/proc/self/fd`` must show it at the same path (a parent directory
  swapped for a symlink is caught). The child gets ``file:/proc/self/fd/N``, never a user string.
* The container is sniffed from magic bytes BEFORE any child runs, skipping ID3v2 tags, so raw ADTS AAC behind an
  ID3 tag with a cover (a common ``song.aac``) is AAC, not MP3. Only standalone demuxers from the allow-list are
  ever named with ``-f``: no playlists, concat scripts, URLs or protocol probing (protocol whitelist ``file``).
* Track selection: the default audio stream (else the first); the first real video stream. Cover pictures
  (``attached_pic``) are never video, and audio-only containers never have video.
* Output is canonical: 16-bit PCM WAV rebuilt in Python with only ``fmt `` and ``data`` (no tags, chapters, covers or
  other tracks), and JPEG frames. Everything lives in anonymous memory files (``memfd``): no media touches disk.
* Bounds: 600 s and 36 MiB per audio window, 60 s / 64 frames / 1024 px per video read, 30 s per child, at most
  two children at once, output capped with ``-fs``. Errors are fixed sentences without paths or decoder text.
"""

from __future__ import annotations

import json
import math
import os
import select
import shutil
import signal
import stat
import struct
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional, Sequence


class MediaError(Exception):
    """A refusal or failure, worded for the user. Never contains a path or decoder output."""


TIMEOUT_S = 30.0
PROBE_CAP = 512 * 1024
SNIFF_BYTES = 64
OUT_RATE = 24000
MAX_AUDIO_S = 600.0
MAX_AUDIO_BYTES = 36 << 20
MIN_AUDIO_S = 0.0125
MAX_READ_S = 60.0
MAX_FPS = 10.0
MAX_FRAMES = 64
MAX_EDGE = 1024
DEFAULT_EDGE = 512
MAX_FRAMES_BYTES = 24 << 20
MAX_STREAMS = 32

DEMUXERS = {"wav": "wav", "mp3": "mp3", "aac": "aac", "flac": "flac", "ogg": "ogg", "m4a": "mov", "mp4": "mov",
            "mov": "mov", "mkv": "matroska", "webm": "matroska"}
FORMAT_NAMES = {"wav": "wav", "mp3": "mp3", "aac": "aac", "flac": "flac", "ogg": "ogg", "mov": "mov",
                "matroska": "matroska"}
AUDIO_ONLY = {"wav", "mp3", "aac", "flac", "ogg", "m4a"}
CHANGED = "the file changed or moved after it was attached; attach it again"

_children = threading.BoundedSemaphore(2)


@dataclass(frozen=True)
class Info:
    container: str
    duration_s: float
    has_audio: bool
    has_video: bool
    audio_index: Optional[int]
    video_index: Optional[int]
    channels: int
    sample_rate: int
    width: Optional[int] = None
    height: Optional[int] = None

    @property
    def kind(self) -> str:
        return "video" if self.has_video else "audio"


@dataclass(frozen=True)
class Clip:
    data: bytes
    start_s: float
    duration_s: float
    rate: int
    channels: int
    mime: str = "audio/wav"


@dataclass(frozen=True)
class Frame:
    timestamp_s: float
    data: bytes
    mime: str = "image/jpeg"


@dataclass(frozen=True)
class Window:
    frames: tuple[Frame, ...]
    audio: Optional[Clip]


@dataclass
class _Source:
    fd: int
    size: int
    container: str

    @property
    def demuxer(self) -> str:
        return DEMUXERS[self.container]

    @property
    def arg(self) -> str:
        return f"file:/proc/self/fd/{self.fd}"


# ---------------------------------------------------------------------------------------------------------------
# sniffing
# ---------------------------------------------------------------------------------------------------------------

def _container_from_head(head: bytes) -> Optional[str]:
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if head[:4] == b"fLaC":
        return "flac"
    if head[:4] == b"OggS":
        return "ogg"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "webm" if b"webm" in head[:SNIFF_BYTES] else "mkv"
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in (b"M4A ", b"M4B "):
            return "m4a"
        return "mov" if brand == b"qt  " else "mp4"
    if len(head) >= 4 and head[0] == 0xFF and (head[1] & 0xF0) == 0xF0 and ((head[1] >> 1) & 3) == 0:
        return "aac"                       # ADTS: 12-bit sync, layer bits 00
    if len(head) >= 4 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0 and ((head[1] >> 1) & 3) != 0 \
            and (head[2] >> 4) not in (0, 15):
        return "mp3"                       # MPEG audio frame: layer != 00, valid bitrate index
    return None


def _sniff_fd(fd: int, size: int) -> Optional[str]:
    """Container short name, skipping up to four ID3v2 tags (each ``ID3`` + version + flags + syncsafe size)."""
    offset = 0
    for _ in range(4):
        head = os.pread(fd, SNIFF_BYTES, offset)
        if head[:3] != b"ID3":
            found = _container_from_head(head)
            if offset and found not in ("mp3", "aac", "flac"):
                return None                # only these legitimately follow an ID3 tag
            return found
        if len(head) < 10 or any(b & 0x80 for b in head[6:10]):
            return None
        tag = (head[6] << 21) | (head[7] << 14) | (head[8] << 7) | head[9]
        offset += 10 + tag + (10 if head[5] & 0x10 else 0)
        if offset >= size:
            return None
    return None


def identity(st: os.stat_result) -> tuple[int, int, int, int]:
    """Device, inode, size and mtime (ns): a replacement, an in-place rewrite or a resize all change it."""
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


@contextmanager
def _open(path: str, expect: Optional[Sequence[int]] = None) -> Iterator[_Source]:
    if not isinstance(path, str) or not path.startswith("/") or "\x00" in path:
        raise MediaError("that is not a local media file")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_NOFOLLOW)
    except OSError:
        raise MediaError(CHANGED if expect is not None else "the file could not be opened") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MediaError("only regular media files can be used")
        if expect is not None and identity(st) != tuple(expect):
            raise MediaError(CHANGED)
        try:
            real = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            real = ""
        if real != os.path.normpath(path):
            raise MediaError(CHANGED if expect is not None else "the file is not where it was named")
        container = _sniff_fd(fd, st.st_size) if st.st_size > 0 else None
        if container is None:
            raise MediaError("unsupported media; use aac, mp3, wav, flac, m4a, ogg, mp4, mov, mkv or webm")
        yield _Source(fd=fd, size=st.st_size, container=container)
    finally:
        os.close(fd)


def sniff_path(path: str) -> Optional[str]:
    try:
        with _open(path) as src:
            return src.container
    except MediaError:
        return None


# ---------------------------------------------------------------------------------------------------------------
# child processes
# ---------------------------------------------------------------------------------------------------------------

def _tool(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise MediaError(f"{name} is not available on this computer")
    return found


def _common(tool: str) -> list[str]:
    return [_tool(tool), "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "file",
            "-probesize", "5000000", "-analyzeduration", "5000000"]


def _spawn(argv: list[str], fds: tuple[int, ...], capture: bool) -> subprocess.Popen:
    env = {"PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"), "LANG": "C", "LC_ALL": "C"}
    try:
        return subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE if capture else
                                subprocess.DEVNULL, stderr=subprocess.DEVNULL, shell=False, close_fds=True,
                                pass_fds=fds, env=env, start_new_session=True)
    except OSError:
        raise MediaError("the media tool could not be started") from None


def _kill(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


@contextmanager
def _slot() -> Iterator[None]:
    if not _children.acquire(timeout=TIMEOUT_S):
        raise MediaError("the media tool is busy; try again shortly")
    try:
        yield
    finally:
        _children.release()


def _probe(src: _Source) -> dict:
    argv = _common("ffprobe") + ["-f", src.demuxer, "-show_format", "-show_streams", "-of", "json", "-i", src.arg]
    with _slot():
        proc = _spawn(argv, (src.fd,), capture=True)
        deadline = time.monotonic() + TIMEOUT_S
        buf = bytearray()
        try:
            out = proc.stdout.fileno()
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise MediaError("reading the media took too long")
                ready, _, _ = select.select([out], [], [], left)
                if not ready:
                    continue
                chunk = os.read(out, 65536)
                if not chunk:
                    break
                buf += chunk
                if len(buf) > PROBE_CAP:
                    raise MediaError("the media metadata is too large to read safely")
            rc = proc.wait(timeout=max(0.1, deadline - time.monotonic()))
        except MediaError:
            _kill(proc)
            raise
        except Exception:
            _kill(proc)
            raise MediaError("the media file could not be read") from None
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass
    if rc != 0:
        raise MediaError("the media file could not be read; it may be damaged or unsupported")
    try:
        doc = json.loads(bytes(buf).decode("utf-8", "replace"))
        if not isinstance(doc.get("streams"), list) or not isinstance(doc.get("format"), dict):
            raise ValueError
        return doc
    except Exception:
        raise MediaError("the media file could not be read; it may be damaged or unsupported") from None


def _memfd() -> int:
    try:
        return os.memfd_create("senses-desktop", os.MFD_CLOEXEC)
    except (AttributeError, OSError):
        raise MediaError("this computer cannot create the private output buffer") from None


def _read_memfd(fd: int, cap: int) -> bytes:
    size = os.fstat(fd).st_size
    if size <= 0:
        raise MediaError("the media tool produced no output")
    if size > cap:
        raise MediaError("the requested media is too large; ask for a shorter part")
    chunks, off = [], 0
    while off < size:
        block = os.pread(fd, min(1 << 20, size - off), off)
        if not block:
            break
        chunks.append(block)
        off += len(block)
    return b"".join(chunks)


def _ffmpeg(src: _Source, input_args: list[str], output_args: list[str], out_format: str, cap: int) -> bytes:
    out_fd = _memfd()
    try:
        head = _common("ffmpeg")
        head[1:1] = ["-nostdin"]
        argv = (head + ["-threads", "2", "-f", src.demuxer] + input_args + ["-i", src.arg,
                "-sn", "-dn", "-map_metadata", "-1", "-map_chapters", "-1", "-fflags", "+bitexact",
                "-flags:a", "+bitexact", "-flags:v", "+bitexact", "-fs", str(cap)] + output_args
                + ["-f", out_format, "-y", f"file:/proc/self/fd/{out_fd}"])
        with _slot():
            proc = _spawn(argv, (src.fd, out_fd), capture=False)
            try:
                rc = proc.wait(timeout=TIMEOUT_S)
            except subprocess.TimeoutExpired:
                _kill(proc)
                raise MediaError("decoding took too long; ask for a shorter part") from None
            except Exception:
                _kill(proc)
                raise MediaError("the media could not be decoded") from None
        if rc != 0:
            raise MediaError("the media could not be decoded; it may be damaged or unsupported")
        return _read_memfd(out_fd, cap)
    finally:
        os.close(out_fd)


# ---------------------------------------------------------------------------------------------------------------
# probing and track selection
# ---------------------------------------------------------------------------------------------------------------

def _num(value: object) -> Optional[float]:
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _index(stream: dict) -> Optional[int]:
    idx = stream.get("index")
    return idx if isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < 1024 else None


def _inspect(src: _Source) -> Info:
    doc = _probe(src)
    fmt, streams = doc["format"], [s for s in doc["streams"] if isinstance(s, dict)]
    if not streams or len(streams) > MAX_STREAMS:
        raise MediaError("the media file has no usable tracks")
    if FORMAT_NAMES[src.demuxer] not in str(fmt.get("format_name", "")).split(","):
        raise MediaError("the media file does not match its format")
    audio = [s for s in streams if s.get("codec_type") == "audio" and _index(s) is not None]
    default = [s for s in audio if (s.get("disposition") or {}).get("default") == 1]
    a0 = (default or audio or [None])[0]
    video = [] if src.container in AUDIO_ONLY else [
        s for s in streams if s.get("codec_type") == "video" and _index(s) is not None
        and not (s.get("disposition") or {}).get("attached_pic")]
    v0 = video[0] if video else None
    if a0 is None and v0 is None:
        raise MediaError("the media file has neither an audio nor a video track")
    duration = _num(fmt.get("duration"))
    if duration is None:
        found = [d for d in (_num(s.get("duration")) for s in streams) if d]
        duration = max(found) if found else None
    if duration is None or duration <= 0:
        raise MediaError("the media file has no readable duration")
    return Info(container=src.container, duration_s=duration, has_audio=a0 is not None, has_video=v0 is not None,
                audio_index=_index(a0) if a0 else None, video_index=_index(v0) if v0 else None,
                channels=max(1, min(2, int(_num((a0 or {}).get("channels")) or 1))),
                sample_rate=int(_num((a0 or {}).get("sample_rate")) or 44100),
                width=int(_num((v0 or {}).get("width")) or 0) or None,
                height=int(_num((v0 or {}).get("height")) or 0) or None)


def inspect(path: str) -> tuple[Info, tuple[int, int, int, int]]:
    """Probe the file the user attached; returns its description and the identity later reads must match."""
    with _open(path) as src:
        st = os.fstat(src.fd)
        return _inspect(src), identity(st)


# ---------------------------------------------------------------------------------------------------------------
# decoding
# ---------------------------------------------------------------------------------------------------------------

def output_format(*, seconds: float, source_channels: int) -> tuple[int, int]:
    """(rate, channels) of the WAV for a window: 24 kHz, stereo when the source is and it fits the byte cap."""
    channels = max(1, min(2, int(source_channels)))
    for rate, ch in ((OUT_RATE, channels), (OUT_RATE, 1), (16000, 1)):
        if 44 + seconds * rate * ch * 2 <= MAX_AUDIO_BYTES:
            return rate, ch
    return 16000, 1


def _canonical_wav(data: bytes) -> tuple[bytes, int, int, int]:
    """Rebuild a 16-bit PCM WAV with only ``fmt `` + ``data``; returns (wav, channels, rate, frames)."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise MediaError("the audio could not be decoded")
    pos, fmt, pcm = 12, None, None
    while pos + 8 <= len(data):
        tag, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        if tag == b"fmt " and len(body) >= 16:
            fmt = body[:16]
        elif tag == b"data":
            pcm = body
            break
        pos += 8 + size + (size & 1)
    if fmt is None or pcm is None:
        raise MediaError("the audio could not be decoded")
    audio_format, channels, rate, _brate, _align, bits = struct.unpack("<HHIIHH", fmt)
    if audio_format != 1 or bits != 16 or channels not in (1, 2) or not 8000 <= rate <= 48000:
        raise MediaError("the audio could not be decoded")
    pcm = pcm[:len(pcm) - len(pcm) % (2 * channels)]
    header = (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE" + b"fmt " + struct.pack(
        "<IHHIIHH", 16, 1, channels, rate, rate * channels * 2, channels * 2, 16) + b"data"
        + struct.pack("<I", len(pcm)))
    return header + pcm, channels, rate, len(pcm) // (2 * channels)


def _window(info: Info, start: float, end: Optional[float], cap: float) -> tuple[float, float]:
    if not math.isfinite(start) or start < 0 or (end is not None and not math.isfinite(end)):
        raise MediaError("that time range is not valid")
    if start >= info.duration_s - MIN_AUDIO_S:
        raise MediaError(f"that time is after the end of the recording ({info.duration_s:.0f} s)")
    stop = info.duration_s if end is None else min(end, info.duration_s)
    if stop <= start:
        raise MediaError("that time range is empty")
    return start, min(stop, start + cap)


def _decode(src: _Source, info: Info, start: float, stop: float) -> Clip:
    if not info.has_audio or info.audio_index is None:
        raise MediaError("this media has no audio track")
    rate, ch = output_format(seconds=stop - start, source_channels=info.channels)
    raw = _ffmpeg(src, [], ["-ss", f"{start:.3f}", "-t", f"{stop - start:.3f}", "-map", f"0:{info.audio_index}",
                            "-vn", "-c:a", "pcm_s16le", "-ac", str(ch), "-ar", str(rate), "-rf64", "never"],
                  "wav", MAX_AUDIO_BYTES + 4096)
    wav, ch, rate, frames = _canonical_wav(raw)
    seconds = frames / rate
    if seconds < MIN_AUDIO_S:
        raise MediaError("that part is too short to contain audio")
    if len(wav) > MAX_AUDIO_BYTES:
        raise MediaError("the audio is too large; ask for a shorter part")
    return Clip(data=wav, start_s=round(start, 3), duration_s=seconds, rate=rate, channels=ch)


def decode_audio(path: str, ident: Sequence[int], *, start: float = 0.0, end: Optional[float] = None) -> Clip:
    """Canonical WAV of the selected audio track between ``start`` and ``end`` (clipped to the media, at most
    MAX_AUDIO_S), from exactly the file recorded at attach time."""
    with _open(path, ident) as src:
        info = _inspect(src)
        lo, hi = _window(info, float(start), None if end is None else float(end), MAX_AUDIO_S)
        return _decode(src, info, lo, hi)


def _even(n: float) -> int:
    return max(2, int(round(n / 2.0)) * 2)


def frame_size(info: Info, width: Optional[int], height: Optional[int]) -> tuple[int, int]:
    sw, sh = info.width or 16, info.height or 9
    if width and height:
        w, h = width, height
    elif width:
        w, h = width, width * sh / sw
    elif height:
        w, h = height * sw / sh, height
    else:
        scale = min(1.0, DEFAULT_EDGE / max(sw, sh))
        w, h = sw * scale, sh * scale
    if max(w, h) > MAX_EDGE:
        raise MediaError(f"frames can be at most {MAX_EDGE} px on the long edge")
    return _even(w), _even(h)


def read_window(path: str, ident: Sequence[int], *, start: float, end: float, fps: float = 1.0,
                width: Optional[int] = None, height: Optional[int] = None,
                modalities: Sequence[str] = ("frames", "audio")) -> Window:
    """Frames of the first real video track plus the synchronised audio of exactly the same window."""
    start, end, fps = float(start), float(end), float(fps)
    if not all(math.isfinite(v) for v in (start, end, fps)) or start < 0 or end <= start:
        raise MediaError("ask for a range with 0 <= start < end")
    if end - start > MAX_READ_S:
        raise MediaError(f"ask for at most {MAX_READ_S:g} s per read")
    if not 0 < fps <= MAX_FPS:
        raise MediaError(f"ask for at most {MAX_FPS:g} frames per second")
    mods = set(modalities or ())
    if not mods or not mods <= {"frames", "audio"}:
        raise MediaError("ask for frames, audio or both")
    with _open(path, ident) as src:
        info = _inspect(src)
        lo, hi = _window(info, start, end, MAX_READ_S)
        frames: tuple[Frame, ...] = ()
        if "frames" in mods:
            if info.video_index is None:
                raise MediaError("this media has no video frames")
            count = math.ceil((hi - lo) * fps - 1e-9)
            if count > MAX_FRAMES:
                raise MediaError(f"ask for at most {MAX_FRAMES} frames per read")
            w, h = frame_size(info, width, height)
            blob = _ffmpeg(src, ["-ss", f"{lo:.3f}", "-t", f"{hi - lo:.3f}"],
                           ["-map", f"0:{info.video_index}", "-an", "-vf", f"fps={fps:.6f},scale={w}:{h}",
                            "-frames:v", str(count), "-c:v", "mjpeg", "-q:v", "5", "-pix_fmt", "yuvj420p"],
                           "image2pipe", MAX_FRAMES_BYTES)
            out, pos = [], 0
            while pos < len(blob) and len(out) < count:
                stop = blob.find(b"\xff\xd9\xff\xd8", pos)
                chunk = blob[pos:stop + 2] if stop >= 0 else blob[pos:]
                pos = stop + 2 if stop >= 0 else len(blob)
                if chunk[:3] != b"\xff\xd8\xff" or chunk[-2:] != b"\xff\xd9":
                    raise MediaError("the frames could not be decoded")
                t = round(lo + len(out) / fps, 3)
                if t >= hi - 1e-6:
                    break
                out.append(Frame(timestamp_s=t, data=chunk))
            if not out:
                raise MediaError("no frames exist in that range")
            frames = tuple(out)
        audio = _decode(src, info, lo, hi) if "audio" in mods and info.has_audio else None
        return Window(frames=frames, audio=audio)
