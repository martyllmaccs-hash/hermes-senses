"""Unit tier for the Desktop connection's media layer (plugin/senses_desktop/media.py).

Synthetic media from tests/fixtures/gen_formats.py only. Covers: container sniffing including raw ADTS AAC with an
ID3v2 tag and cover in front (the song.aac case), probing, track selection (covers ignored, default audio track),
canonical WAV decoding with tags/covers dropped, time windows, synchronised video reads, file identity (rewrite,
replacement, symlink), refusal of non-media and playlist-like inputs, and no media written to disk.
"""

from __future__ import annotations

import io
import math
import os
import struct
import sys
import unittest
import wave
from pathlib import Path

from tests import harness
from tests.fixtures import gen_formats as F

harness.fresh_home("desk-media")
sys.path.insert(0, str(harness.REPO / "plugin"))
from senses_desktop import media as M  # noqa: E402

AUDIO_KINDS = ("song_aac", "aac", "mp3", "wav", "flac", "m4a", "ogg", "mp4_cover")
VIDEO_KINDS = ("mp4", "mov", "mkv", "webm", "mkv_two_audio", "mp4_silent")
CANARY = F.TAG_CANARY.encode()


def wav_info(data: bytes) -> tuple[int, int, int, float, bytes]:
    with wave.open(io.BytesIO(data)) as w:
        frames = w.readframes(w.getnframes())
        return w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes() / w.getframerate(), frames


def dominant_hz(pcm: bytes, rate: int, channels: int) -> float:
    samples = struct.unpack(f"<{len(pcm) // 2}h", pcm)[::channels]
    crossings = sum(1 for a, b in zip(samples, samples[1:]) if (a < 0) != (b < 0))
    return crossings / 2 / (len(samples) / rate)


class Formats(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dir = harness.fresh_home("desk-media-fmt") / "media"
        cls.files = {k: F.make(k, cls.dir, seconds=2.0) for k in F.KINDS}

    def test_every_format_probes_with_the_right_tracks(self):
        for kind in AUDIO_KINDS + VIDEO_KINDS:
            with self.subTest(kind=kind):
                info, ident = M.inspect(str(self.files[kind]))
                self.assertAlmostEqual(info.duration_s, 2.0, delta=0.15)
                want_video = kind in VIDEO_KINDS
                self.assertEqual(info.has_video, want_video, "a cover picture is never a video track")
                self.assertEqual(info.has_audio, kind != "mp4_silent")
                self.assertEqual(info.kind, "video" if want_video else "audio")
                self.assertEqual(ident[2], self.files[kind].stat().st_size)

    def test_song_aac_raw_adts_with_id3_and_cover(self):
        path = self.files["song_aac"]
        self.assertEqual(path.read_bytes()[:3], b"ID3", "fixture is the ID3-prefixed ADTS shape")
        self.assertEqual(M.sniff_path(str(path)), "aac", "ADTS behind an ID3 tag is AAC, not MP3")
        self.assertEqual(M.sniff_path(str(self.files["aac"])), "aac")
        self.assertEqual(M.sniff_path(str(self.files["mp3"])), "mp3", "an ID3-prefixed MP3 stays MP3")
        info, ident = M.inspect(str(path))
        clip = M.decode_audio(str(path), ident)
        ch, width, rate, seconds, _pcm = wav_info(clip.data)
        self.assertEqual((width, rate), (2, M.OUT_RATE))
        self.assertIn(ch, (1, 2))
        self.assertAlmostEqual(seconds, info.duration_s, delta=0.1)
        self.assertNotIn(CANARY, clip.data)
        self.assertEqual(clip.data[:4], b"RIFF")
        self.assertEqual(clip.mime, "audio/wav")

    def test_every_audio_track_decodes_to_canonical_wav_without_tags(self):
        for kind in AUDIO_KINDS + ("mp4", "mov", "mkv", "webm"):
            with self.subTest(kind=kind):
                _info, ident = M.inspect(str(self.files[kind]))
                clip = M.decode_audio(str(self.files[kind]), ident)
                ch, width, rate, seconds, pcm = wav_info(clip.data)
                self.assertEqual((width, rate), (2, M.OUT_RATE))
                self.assertAlmostEqual(seconds, 2.0, delta=0.15)
                self.assertNotIn(CANARY, clip.data)
                self.assertNotIn(b"LIST", clip.data[:64])
                self.assertAlmostEqual(dominant_hz(pcm, rate, ch), 440.0, delta=25.0)

    def test_default_audio_track_is_selected(self):
        _info, ident = M.inspect(str(self.files["mkv_two_audio"]))
        clip = M.decode_audio(str(self.files["mkv_two_audio"]), ident)
        ch, _w, rate, _s, pcm = wav_info(clip.data)
        self.assertAlmostEqual(dominant_hz(pcm, rate, ch), 440.0, delta=25.0, msg="default track, not commentary")

    def test_silent_video_has_no_audio_to_decode(self):
        _info, ident = M.inspect(str(self.files["mp4_silent"]))
        with self.assertRaises(M.MediaError):
            M.decode_audio(str(self.files["mp4_silent"]), ident)

    def test_window(self):
        _info, ident = M.inspect(str(self.files["mp3"]))
        clip = M.decode_audio(str(self.files["mp3"]), ident, start=0.5, end=1.5)
        self.assertAlmostEqual(wav_info(clip.data)[3], 1.0, delta=0.08)
        self.assertAlmostEqual(clip.start_s, 0.5)
        clip = M.decode_audio(str(self.files["mp3"]), ident, start=1.0, end=99.0)
        self.assertAlmostEqual(wav_info(clip.data)[3], 1.0, delta=0.1, msg="end clipped to the media")
        with self.assertRaises(M.MediaError):
            M.decode_audio(str(self.files["mp3"]), ident, start=5.0)

    def test_long_audio_is_bounded(self):
        self.assertLessEqual(M.MAX_AUDIO_S, 600)
        self.assertLessEqual(M.MAX_AUDIO_BYTES, 36 << 20)
        rate, ch = M.output_format(seconds=600, source_channels=2)
        self.assertLessEqual(600 * rate * ch * 2 + 44, M.MAX_AUDIO_BYTES)

    def test_video_read_is_synchronised_frames_and_audio(self):
        for kind in ("mp4", "mov", "mkv", "webm"):
            with self.subTest(kind=kind):
                _info, ident = M.inspect(str(self.files[kind]))
                win = M.read_window(str(self.files[kind]), ident, start=0.5, end=1.5, fps=2.0, width=80)
                self.assertEqual([round(f.timestamp_s, 3) for f in win.frames], [0.5, 1.0])
                for frame in win.frames:
                    self.assertEqual(frame.data[:3], b"\xff\xd8\xff")
                    self.assertEqual(frame.mime, "image/jpeg")
                self.assertIsNotNone(win.audio)
                self.assertAlmostEqual(win.audio.start_s, 0.5)
                self.assertAlmostEqual(wav_info(win.audio.data)[3], 1.0, delta=0.1)

    def test_video_read_limits(self):
        _info, ident = M.inspect(str(self.files["mp4"]))
        path = str(self.files["mp4"])
        win = M.read_window(path, ident, start=0.0, end=1.0, fps=2.0, modalities=("frames",))
        self.assertIsNone(win.audio)
        silent_info, silent_ident = M.inspect(str(self.files["mp4_silent"]))
        win = M.read_window(str(self.files["mp4_silent"]), silent_ident, start=0.0, end=1.0, fps=1.0)
        self.assertEqual(len(win.frames), 1)
        self.assertIsNone(win.audio)
        with self.assertRaises(M.MediaError):
            M.read_window(path, ident, start=0.0, end=M.MAX_READ_S + 1, fps=1.0)
        with self.assertRaises(M.MediaError):
            M.read_window(path, ident, start=0.0, end=1.0, fps=1000.0)
        with self.assertRaises(M.MediaError):
            M.read_window(path, ident, start=1.5, end=1.0)
        _ai, aident = M.inspect(str(self.files["wav"]))
        with self.assertRaises(M.MediaError):
            M.read_window(str(self.files["wav"]), aident, start=0.0, end=1.0, modalities=("frames",))


class Identity(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = harness.fresh_home("desk-media-id") / "media"
        self.path = F.make("mp3", self.dir, seconds=1.0)

    def test_rewrite_in_place_is_refused(self):
        _info, ident = M.inspect(str(self.path))
        data = self.path.read_bytes()
        with open(self.path, "r+b") as f:
            f.seek(len(data) - 10)
            f.write(b"\0" * 10)
        os.utime(self.path, ns=(1, 1))
        with self.assertRaises(M.MediaError) as cm:
            M.decode_audio(str(self.path), ident)
        self.assertIn("changed", str(cm.exception))

    def test_replacement_and_symlink_are_refused(self):
        _info, ident = M.inspect(str(self.path))
        other = F.make("mp3", self.dir, seconds=1.0, name="other.mp3", freq=880)
        os.replace(other, self.path)
        with self.assertRaises(M.MediaError):
            M.decode_audio(str(self.path), ident)
        target = F.make("mp3", self.dir, seconds=1.0, name="target.mp3")
        link = self.dir / "link.mp3"
        link.symlink_to(target)
        with self.assertRaises(M.MediaError):
            M.inspect(str(link))
        _info, tident = M.inspect(str(target))
        target.unlink()
        with self.assertRaises(M.MediaError):
            M.decode_audio(str(target), tident)

    def test_non_media_and_playlists_are_refused(self):
        bad = {"notes.mp3": b"hello, this is text\n" * 40,
               "list.aac": b"#EXTM3U\n#EXTINF:10,\nhttp://example.invalid/a.aac\n",
               "concat.mp3": b"ffconcat version 1.0\nfile /etc/passwd\n",
               "empty.wav": b""}
        for name, body in bad.items():
            with self.subTest(name=name):
                p = self.dir / name
                p.write_bytes(body)
                with self.assertRaises(M.MediaError):
                    M.inspect(str(p))
        with self.assertRaises(M.MediaError):
            M.inspect(str(self.dir))
        os.mkfifo(self.dir / "pipe.mp3")
        with self.assertRaises(M.MediaError):
            M.inspect(str(self.dir / "pipe.mp3"))

    def test_errors_never_carry_paths(self):
        try:
            M.inspect(str(self.dir / "missing-SECRETPATH.mp3"))
        except M.MediaError as exc:
            self.assertNotIn("SECRETPATH", str(exc))
        else:
            self.fail("missing file accepted")

    def test_nothing_is_written_to_disk(self):
        tmp = Path(os.environ["TMPDIR"])
        before = {p for p in tmp.rglob("*")}
        _info, ident = M.inspect(str(self.path))
        M.decode_audio(str(self.path), ident)
        after = {p for p in tmp.rglob("*")}
        self.assertEqual(after - before, set())


if __name__ == "__main__":
    unittest.main(verbosity=2)
