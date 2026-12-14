"""Loop E2E (FIXTURE): the offline rehearsal of the EXACT senses_desktop native video implementation
(probe/desktop_rehearsal.py) passes, with Tool Search on (deferred bridge via tool_call) and off (direct bridge).

The fixture model knows no answer key: it answers only from the frames and audio that reached its wire. Plumbing,
never perception; it opens nothing (video stays closed by default).
"""

from __future__ import annotations

import unittest

from tests import harness

harness.ensure_hermes_importable()

from probe import desktop_rehearsal as R  # noqa: E402


class Rehearsal(unittest.TestCase):
    def check(self, report):
        self.assertEqual(report["verdict"], "rehearsal-pass", {k: v for k, v in report.items() if k != "runs"})
        for run in report["runs"]:
            self.assertTrue(run["correct"], run["answers"])
            self.assertEqual(run["strict_rejections"], 0)
            self.assertEqual(run["non_loopback_refused"], [])
            first, second = run["deliveries"]
            self.assertTrue(any(r["audio"] for r in first["reads"]), "turn 1: the model asked for the audio")
            self.assertTrue(any(r["frames"] for r in first["reads"]), "turn 1: then for frames at the click")
            self.assertTrue(second["reads"], "turn 2: read again (nothing replayed from turn 1)")
            self.assertTrue(all(r["start"] >= 2 for r in second["reads"]), second["reads"])
        self.assertFalse(report["control_none"]["media_on_wire"])
        self.assertFalse(report["control_wrong"]["correct"])

    def test_rehearsal_tool_search_on(self):
        self.check(R.rehearse([11, 23], tool_search="on"))

    def test_rehearsal_tool_search_off(self):
        self.check(R.rehearse([12], tool_search="off"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
