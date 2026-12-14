"""Unit tier: natural requests to listen/watch, revisit, seek and control (plugin/senses_desktop/intent.py).

No exact phrase and no clock: ordinary wording counts, negations and talk ABOUT listening do not, and anything
unclear is left for the plugin to ask about rather than guessed.
"""

from __future__ import annotations

import sys
import unittest

from tests import harness

harness.fresh_home("desk-intent")
sys.path.insert(0, str(harness.REPO / "plugin"))
from senses_desktop import intent as I  # noqa: E402

LISTEN = [
    "listen to this", "Listen now", "can you listen to the song?", "have a listen", "please listen",
    "hear this out", "what do you think of this track?", "what do you think about the song", "play it",
    "give it a listen and tell me the key", "how does this sound?", "check out this song",
    "what instruments are in the recording?", "what's the tempo of this song",
]
WATCH = ["watch this", "can you watch the video?", "take a look at this clip", "what happens in the video?",
         "look at this video and describe it", "have a look at the clip"]
REVISIT = ["listen again", "play it again", "one more time please", "replay the song", "go back to the chorus",
           "rewatch it", "can you hear it again from the start?", "listen to it once more"]
NONE = [
    "", "thanks!", "what's the capital of France?", "don't listen to it", "do not play this", "no need to watch it",
    "I listened to it yesterday", "I can't hear you", "did you listen?", "can you listen to audio in general?",
    "stop worrying", "the song is called Hey", "watch out for typos in my essay",
]


class Classify(unittest.TestCase):
    def test_listen(self):
        for text in LISTEN:
            with self.subTest(text=text):
                self.assertEqual(I.classify(text).action, "listen", text)

    def test_watch(self):
        for text in WATCH:
            with self.subTest(text=text):
                self.assertEqual(I.classify(text).action, "watch", text)

    def test_revisit(self):
        for text in REVISIT:
            with self.subTest(text=text):
                got = I.classify(text)
                self.assertIn(got.action, ("listen", "watch"), text)
                self.assertTrue(got.revisit, text)

    def test_none(self):
        for text in NONE:
            with self.subTest(text=text):
                self.assertEqual(I.classify(text).action, "none", text)

    def test_controls(self):
        table = {"pause": "pause", "pause listening": "pause", "hold on, pause the song": "pause",
                 "resume": "resume", "continue listening": "resume", "unpause": "resume",
                 "stop": "stop", "stop listening": "stop", "stop watching the video": "stop",
                 "forget it": "forget", "forget the song": "forget", "delete the attachment": "forget",
                 "forget everything you heard": "forget", "remove the video": "forget"}
        for text, want in table.items():
            with self.subTest(text=text):
                self.assertEqual(I.classify(text).action, want, text)

    def test_time_selection(self):
        cases = {
            "listen from 1:20": (80.0, None), "play it from 0:05 to 0:10": (5.0, 10.0),
            "what happens at 1:02:03 in the video?": (3723.0, None), "listen to 30s-45s": (30.0, 45.0),
            "go back to 2 minutes in": (120.0, None), "play the first 30 seconds": (0.0, 30.0),
            "listen to 1:00 - 1:30 again": (60.0, 90.0), "replay from the start": (0.0, None),
            "start at 90 seconds": (90.0, None),
        }
        for text, (start, end) in cases.items():
            with self.subTest(text=text):
                got = I.classify(text)
                self.assertIn(got.action, ("listen", "watch"), text)
                self.assertIsNotNone(got.window, text)
                self.assertAlmostEqual(got.window[0], start)
                self.assertEqual(got.window[1], end)
        last = I.classify("play the last 20 seconds")
        self.assertEqual(last.window_from_end, 20.0)

    def test_timestamp_question_is_revisit(self):
        got = I.classify("what's happening at 0:42?")
        self.assertEqual(got.action, "watch")
        self.assertEqual(got.window, (42.0, None))
        self.assertTrue(got.revisit)

    def test_hints_for_disambiguation(self):
        self.assertEqual(I.classify("listen to the song").kinds, frozenset({"audio"}))
        self.assertEqual(I.classify("watch the video").kinds, frozenset({"video"}))
        self.assertEqual(I.classify("listen to the second one").ordinal, 2)
        self.assertEqual(I.classify("play the last one again").ordinal, -1)
        self.assertEqual(I.classify("play the first one").ordinal, 1)
        self.assertTrue(I.classify("listen to both").plural)
        self.assertTrue(I.classify("listen to all of them").plural)
        self.assertIn("rainbow", I.classify("play the rainbow track").words)

    def test_refs_are_removed_before_classifying(self):
        self.assertEqual(I.classify("@file:listen.mp3").action, "none")
        self.assertEqual(I.classify("@file:`watch me.mp4` thoughts?").action, "none")
        self.assertEqual(I.classify("listen to @file:a.mp3").action, "listen")


if __name__ == "__main__":
    unittest.main(verbosity=2)
