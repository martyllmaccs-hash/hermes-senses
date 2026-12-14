"""Unit tier: the per-conversation grant record (plugin/senses_desktop/store.py).

Only non-media metadata persists (label, kind, local path, file identity, durations, state, short text events),
privately (0700 dir, 0600 files), one file per conversation keyed by a hash of the session id. A record moved to
another conversation, a corrupt record or a symlinked directory fails closed. Forget deletes it.
"""

from __future__ import annotations

import json
import os
import stat
import sys
import threading
import unittest

from tests import harness

harness.fresh_home("desk-store")
sys.path.insert(0, str(harness.REPO / "plugin"))
from senses_desktop import store as S  # noqa: E402


def item(n: int = 0, **kw) -> S.Item:
    base = dict(id=S.new_item_id(), label=f"song{n}.aac", kind="audio", path=f"/x/song{n}.aac",
                identity=[1, 2 + n, 3, 4], container="aac", duration_s=2.0, has_audio=True, has_video=False)
    base.update(kw)
    return S.Item(**base)


class StoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.home = harness.fresh_home("desk-store")
        self.store = S.Store(str(self.home))

    def test_roundtrip_private_and_keyed_by_hash(self):
        conv = self.store.update("sess-A", lambda c: c.add(item(1)))
        self.assertEqual(len(conv.items), 1)
        again = self.store.get("sess-A")
        self.assertEqual(again.items[0].label, "song1.aac")
        self.assertIsNone(self.store.get("sess-B"), "another conversation sees nothing")
        root = self.home / S.DIRNAME
        self.assertEqual(stat.S_IMODE(root.stat().st_mode), 0o700)
        files = list((root / "conversations").iterdir())
        self.assertEqual(len(files), 1)
        self.assertEqual(stat.S_IMODE(files[0].stat().st_mode), 0o600)
        self.assertNotIn("sess-A", files[0].name)
        doc = json.loads(files[0].read_text())
        self.assertEqual(set(doc["items"][0]), set(S.ITEM_FIELDS))

    def test_items_are_bounded_and_events_short(self):
        for n in range(S.MAX_ITEMS + 3):
            self.store.update("s", lambda c, n=n: c.add(item(n)))
        conv = self.store.get("s")
        self.assertEqual(len(conv.items), S.MAX_ITEMS)
        self.assertEqual(conv.items[-1].label, f"song{S.MAX_ITEMS + 2}.aac", "oldest dropped first")
        for n in range(S.MAX_EVENTS + 5):
            self.store.update("s", lambda c, n=n: c.event("sent", "x" * 500))
        conv = self.store.get("s")
        self.assertEqual(len(conv.events), S.MAX_EVENTS)
        self.assertLessEqual(max(len(e["detail"]) for e in conv.events), 200)

    def test_same_file_attached_again_is_one_item(self):
        a = item(1)
        self.store.update("s", lambda c: c.add(a))
        conv = self.store.update("s", lambda c: c.add(item(1, id=S.new_item_id())))
        self.assertEqual(len(conv.items), 1)

    def test_pause_stop_forget(self):
        it = item(1)
        self.store.update("s", lambda c: c.add(it))
        conv = self.store.update("s", lambda c: setattr(c, "paused", True))
        self.assertTrue(self.store.get("s").paused)
        conv = self.store.update("s", lambda c: c.stop_all())
        self.assertEqual({i.state for i in conv.items}, {"stopped"})
        self.assertTrue(self.store.forget("s"))
        self.assertIsNone(self.store.get("s"))
        self.assertFalse(self.store.forget("s"))

    def test_record_moved_to_another_conversation_fails_closed(self):
        self.store.update("sess-A", lambda c: c.add(item(1)))
        root = self.home / S.DIRNAME / "conversations"
        os.replace(root / S.record_name("sess-A"), root / S.record_name("sess-B"))
        with self.assertRaises(S.StoreError):
            self.store.get("sess-B")

    def test_corrupt_record_and_symlinked_dir_fail_closed(self):
        self.store.update("s", lambda c: c.add(item(1)))
        path = self.home / S.DIRNAME / "conversations" / S.record_name("s")
        path.write_text("{not json")
        with self.assertRaises(S.StoreError):
            self.store.get("s")
        home2 = harness.fresh_home("desk-store-link")
        elsewhere = home2 / "elsewhere"
        elsewhere.mkdir(mode=0o700)
        (home2 / S.DIRNAME).symlink_to(elsewhere)
        with self.assertRaises(S.StoreError):
            S.Store(str(home2)).update("s", lambda c: c.add(item(1)))
        self.assertEqual(list(elsewhere.iterdir()), [])

    def test_concurrent_updates_do_not_lose_items(self):
        def worker(n):
            self.store.update("s", lambda c: c.add(item(n)))
        threads = [threading.Thread(target=worker, args=(n,)) for n in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(self.store.get("s").items), 6)

    def test_bookkeeping_never_recreates_a_forgotten_record(self):
        self.store.update("s", lambda c: c.add(item(1)))
        self.assertTrue(self.store.forget("s"))
        self.assertIsNone(self.store.update("s", lambda c: c.event("sent", "x"), existing_only=True))
        self.assertIsNone(self.store.get("s"))
        self.assertIsNotNone(self.store.update("s", lambda c: c.add(item(2))), "attaching still creates a record")

    def test_policy_defaults_and_promotion(self):
        self.assertEqual(S.load_policy(str(self.home)), {"audio": "experimental", "video": "closed"})
        S.save_policy(str(self.home), video="native")
        self.assertEqual(S.load_policy(str(self.home))["video"], "native")
        S.save_policy(str(self.home), audio="closed")
        self.assertEqual(S.load_policy(str(self.home)), {"audio": "closed", "video": "native"})
        S.save_policy(str(self.home), video="window")
        self.assertEqual(S.load_policy(str(self.home))["video"], "window")
        with self.assertRaises(ValueError):
            S.save_policy(str(self.home), video="always")
        path = self.home / S.DIRNAME / S.POLICY
        path.write_text("garbage")
        self.assertEqual(S.load_policy(str(self.home)), {"audio": "closed", "video": "closed"},
                         "an unreadable policy closes everything")


class HelperCli(unittest.TestCase):
    """ops/senses_desktop.py, run exactly as documented: python3 -I -B ops/senses_desktop.py ..."""

    def run_cli(self, *args: str) -> str:
        import subprocess
        done = subprocess.run([sys.executable, "-I", "-B", str(harness.REPO / "ops" / "senses_desktop.py"), *args],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout

    def test_status_policy_forget_cleanup(self):
        home = harness.fresh_home("desk-cli")
        store = S.Store(str(home))
        store.update("sess-1", lambda c: (c.add(item(1)), c.event("sent", "song1.aac")))
        store.update("sess-2", lambda c: c.add(item(2)))
        (home / "plugins" / "senses_listen").mkdir(parents=True)
        out = self.run_cli("status", "--home", str(home))
        self.assertIn("load marker: none", out)
        self.assertIn("Policy: audio experimental, video closed", out)
        self.assertIn("listen trial is still INSTALLED", out)
        self.assertIn("Conversations with a record: 2", out)
        self.assertIn("song1.aac: audio, 2.0 s, active, sent 0x", out)
        out = self.run_cli("policy", "--home", str(home), "--video", "native")
        self.assertIn("video native", out)
        self.assertEqual(S.load_policy(str(home))["video"], "native")
        self.assertIn("Forgot it.", self.run_cli("forget", "--home", str(home), "--session", "sess-1"))
        self.assertIsNone(store.get("sess-1"))
        self.assertIn("Forgot 1", self.run_cli("forget", "--home", str(home), "--all"))
        self.assertIn("Deleted", self.run_cli("cleanup", "--home", str(home)))
        self.assertFalse((home / S.DIRNAME).exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
