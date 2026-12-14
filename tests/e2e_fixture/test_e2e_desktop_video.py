"""Loop E2E (FIXTURE) for the Desktop connection: video, through the actual Desktop entry points.

Real video on the subscription route is CLOSED by default (G3/G4 unrun): asking to watch sends nothing and says
so; asking to listen to a video sends only its soundtrack. When the operator explicitly selects window mode,
a watch turn sends an ADAPTIVE WINDOW in that turn's first request: the user's time selection (or
the opening minute), frames at a rate that keeps at most 32 (each after its timestamp, JPEG ``input_image``), then
the synchronised audio of exactly that window (``input_audio``). A later turn seeks ("what happens at 0:01?") with
a new window. Nothing is replayed on later turns. Window mode does not use the native bridge tool.

Why not the native ``video_read`` loop: Hermes' middleware ``next_call`` is single-use per frame
(``hermes_cli/middleware.py``), pinned in tests/seam/test_desktop_seams.py; see docs/DESKTOP.md.
"""

from __future__ import annotations

import base64
import unittest

from tests.e2e_fixture import desktop_common as D
from tests.e2e_fixture.test_e2e_desktop import Case
from tests.fixtures import gen_formats as F
from tests.fixtures.fake_responses_server import Reply, function_call, text_message


def parts_of(body, ptype):
    out = []
    for item in body.get("input") or []:
        content = item.get("content") if isinstance(item, dict) else None
        if isinstance(content, list):
            out += [p for p in content if isinstance(p, dict) and p.get("type") == ptype]
    return out


def timestamps(body):
    texts = [p.get("text", "") for p in parts_of(body, "input_text")]
    return [t for t in texts if t.startswith("[") and t.endswith("]") and ":" in t and len(t) < 14]


def has_video_tool(body):
    return any(isinstance(t, dict) and t.get("type") == "video_read" for t in body.get("tools") or [])


class Closed(Case):
    def test_watch_is_closed_by_default_and_listen_sends_the_soundtrack(self):
        def body(home, desk, srv):
            ref = desk.attach(self.media("mp4", name="clip.mp4"))
            res, b = self.turn(f"watch this {ref}")
            self.no_audio(b)
            for body_ in b:
                self.assertEqual(parts_of(body_, "input_image"), [])
                self.assertFalse(has_video_tool(body_))
            line = " ".join(D.notice_lines(res))
            self.assertIn(D.NOTHING, line)
            self.assertIn("video", line.lower())
            res, b = self.turn("then listen to the video's sound")
            parts = D.audio_parts(b[0])
            self.assertEqual(len(parts), 1, "the soundtrack, as audio")
            self.assertAlmostEqual(D.wav_seconds(D.wav_of(parts[0])), 2.0, delta=0.15)
            self.assertEqual(parts_of(b[0], "input_image"), [], "no frames while video is closed")
        self.run_case("desk-vclosed", body)


class Promoted(Case):
    POLICY = {"video": "window"}   # the adaptive window: its own opt-in, never a silent stand-in for native

    def test_watch_sends_frames_with_synchronised_audio_then_seeks_later(self):
        state = {}
        script = [Reply([function_call("todo", {"todos": [{"id": "1", "content": "x", "status": "pending"}]},
                                       "call_t1")]),
                  Reply([text_message("fixture: a test pattern")]),
                  Reply([text_message("fixture: at one second")])]

        def body(home, desk, srv):
            ref = desk.attach(self.media("mp4", name="clip.mp4"))
            state["r1"], state["b1"] = self.turn(f"can you watch {ref}?")
            state["r2"], state["b2"] = self.turn("what happens at 0:01?")
            state["r3"], state["b3"] = self.turn("thanks, that's all")
            state["messages"] = getattr(desk.agent, "messages", None)
        home, srv, _ = self.run_case("desk-video", body, script=script, policy=self.POLICY)
        first, follow = state["b1"]
        frames = parts_of(first, "input_image")
        self.assertEqual(len(frames), 4, "2 s at 2 fps")
        self.assertEqual(timestamps(first), ["[0:00]", "[0:00.5]", "[0:01]", "[0:01.5]"])
        self.assertTrue(all(f["image_url"].startswith("data:image/jpeg;base64,") for f in frames))
        audio = D.audio_parts(first)
        self.assertEqual(len(audio), 1, "synchronised audio of the same window")
        self.assertAlmostEqual(D.wav_seconds(D.wav_of(audio[0])), 2.0, delta=0.15)
        content = first["input"][-1]["content"]
        kinds = [p["type"] for p in content]
        self.assertLess(kinds.index("input_image"), kinds.index("input_audio"))
        self.assertTrue(any("0:00 to 0:02" in n for n in D.notes(first)), D.notes(first))
        self.assertFalse(has_video_tool(first), "no tool: single-request delivery")
        self.assertEqual(parts_of(follow, "input_image") + D.audio_parts(follow), [], "tool follow-up: nothing")
        line = " ".join(D.notice_lines(state["r1"]))
        self.assertIn(D.SENT, line)
        self.assertIn("4 frames with synchronised audio", line)
        self.assertIn("adaptive window", line, "the notice names the mode")
        (second,) = state["b2"]
        self.assertEqual(timestamps(second), ["[0:01]", "[0:01.5]"], "a later turn seeks")
        self.assertAlmostEqual(D.wav_seconds(D.wav_of(D.audio_parts(second)[0])), 1.0, delta=0.1)
        self.assertTrue(any("0:01" in n for n in D.notes(second)))
        self.assertEqual(len(parts_of(second, "input_image")), 2, "earlier frames are not replayed")
        (third,) = state["b3"]
        self.assertEqual(parts_of(third, "input_image") + D.audio_parts(third), [])
        frame = base64.b64decode(frames[1]["image_url"].split(",", 1)[1])
        self.assertEqual(D.leak_hits(home, [frame * 3, D.wav_of(audio[0])], state["messages"],
                                     skip=("attachments", "Downloads")), [])

    def test_silent_and_long_videos_are_bounded(self):
        state = {}

        def body(home, desk, srv):
            ref = desk.attach(self.media("mp4_silent", name="silent.mp4"))
            state["silent"] = self.turn(f"watch {ref}")[1]
            long_ref = desk.attach(F.make("mp4", home / "Downloads", seconds=70.0, name="long.mp4"))
            state["long"] = self.turn(f"have a look at this video {long_ref}")[1]
            state["seek"] = self.turn("now watch the long video from 1:05")[1]
            state["mod"] = D.desktop_module()
        self.run_case("desk-vlong", body, policy=self.POLICY)
        (silent,) = state["silent"]
        self.assertEqual(len(parts_of(silent, "input_image")), 4)
        self.assertEqual(D.audio_parts(silent), [], "no sound, no audio part")
        (long_,) = state["long"]
        self.assertLessEqual(len(parts_of(long_, "input_image")), state["mod"].MAX_VIDEO_FRAMES)
        self.assertAlmostEqual(D.wav_seconds(D.wav_of(D.audio_parts(long_)[0])), 60.0, delta=0.2,
                               msg="the opening minute only")
        self.assertTrue(any("1:10" in n for n in D.notes(long_)), "the note says how long the whole video is")
        (seek,) = state["seek"]
        self.assertEqual(timestamps(seek)[0], "[1:05]")
        self.assertAlmostEqual(D.wav_seconds(D.wav_of(D.audio_parts(seek)[0])), 5.0, delta=0.2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
