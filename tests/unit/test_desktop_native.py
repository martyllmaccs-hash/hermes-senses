"""Unit tier: the Desktop native video loop (plugin/senses_desktop/native.py).

The loop runs in ORDINARY Hermes iterations, one ``next_call`` each (never several inside one middleware frame):

* absorb(): a completed CLIENT ``video_read_call`` / ``video_metadata_call`` in a model response becomes a
  ``function_call`` of the startup-registered bridge tool, under a freshly minted call id. Nothing else changes.
* Hermes dispatches that call; the bridge handler returns a TEXT receipt carrying a per-process proof (HMAC of the
  conversation and the minted id). Persisted history, hooks and logs only ever see that receipt.
* materialise(): on the next request of the SAME user turn, every proven pair is swapped back into the native call
  (without its output-item id) plus a ``video_read_call_output`` whose frames and synchronised audio come from the
  user's file, inside the interval the user asked about, under strict per-read and per-turn limits.

Synthetic media only (tests/fixtures/gen_formats.py). FIXTURE: plumbing, never perception.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import unittest
from types import SimpleNamespace

from tests import harness
from tests.fixtures import gen_formats as F

harness.fresh_home("desk-native")
harness.ensure_hermes_importable()
sys.path.insert(0, str(harness.REPO / "plugin"))
from senses_desktop import media as M  # noqa: E402
from senses_desktop import native as N  # noqa: E402
from senses_desktop import store as S  # noqa: E402

SID, TASK, TURN = "sess-1", "task-1", "turn-1"
FP = "watch this clip"


def vrc(call_id, video_id, start, end, *, fps=2, width=64, height=36, modalities=("frames", "audio"),
        execution="client", status="completed", item_id="vrc_1"):
    return {"type": "video_read_call", "id": item_id, "call_id": call_id, "execution": execution, "status": status,
            "video_id": video_id, "start_seconds": start, "end_seconds": end, "modalities": list(modalities),
            "frames": {"fps": fps, "size": {"width": width, "height": height}}}


def user(text):
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


def fc_items(response):
    return [it for it in response.output if getattr(it, "type", None) == "function_call"]


class Base(unittest.TestCase):
    def setUp(self):
        N.reset()
        self.home = harness.fresh_home("desk-native")
        self.clip = F.make("mp4", self.home / "attachments", seconds=4.0, name="clip.mp4")
        info, ident = M.inspect(str(self.clip))
        self.info, self.ident = info, ident

    def turn(self, lo=0.0, hi=None, *, sid=SID, task=TASK, turn=TURN, has_audio=True):
        src = N.Source(handle=N.new_handle(), item_id="m_0000000001", label="clip.mp4", path=str(self.clip),
                       identity=tuple(self.ident), lo=lo, hi=self.info.duration_s if hi is None else hi,
                       duration_s=self.info.duration_s, has_audio=has_audio and self.info.has_audio,
                       width=self.info.width, height=self.info.height)
        t = N.Turn(sid=sid, task=task, turn=turn, fingerprint=FP, sources=[src], rule_name="rule")
        N.REGISTRY.register(t)
        return t, src

    def absorb_one(self, t, item):
        response = SimpleNamespace(output=[{"type": "reasoning", "id": "rs_1"}, item])
        n = N.absorb(response, t)
        self.assertEqual(n, 1)
        self.assertEqual(response.output[0], {"type": "reasoning", "id": "rs_1"}, "other items untouched")
        call = response.output[1]
        return call

    def run_tool(self, call, sid=SID):
        """What Hermes does with the absorbed call: dispatch the registered bridge tool, persist its text result."""
        args = json.loads(call.arguments)
        out = N.bridge_tool(args, session_id=sid, task_id=TASK)
        return ([{"type": "function_call", "call_id": call.call_id, "name": call.name, "arguments": call.arguments},
                 {"type": "function_call_output", "call_id": call.call_id, "output": out}], out)


class Absorb(Base):
    def test_client_read_becomes_bridge_call_and_server_side_is_untouched(self):
        t, src = self.turn()
        call = self.absorb_one(t, vrc("call_v1", src.handle, 0, 2))
        self.assertEqual(call.type, "function_call")
        self.assertEqual(call.name, N.BRIDGE_TOOL)
        self.assertNotEqual(call.call_id, "call_v1")
        self.assertTrue(call.call_id.startswith(N.MINTED_PREFIX))
        args = json.loads(call.arguments)
        self.assertEqual(args["ref"], call.call_id)
        self.assertEqual((args["start_seconds"], args["end_seconds"]), (0, 2))
        server = SimpleNamespace(output=[vrc("call_s", src.handle, 0, 1, execution="server"),
                                         vrc("call_p", src.handle, 0, 1, status="in_progress")])
        self.assertEqual(N.absorb(server, t), 0)
        self.assertEqual(server.output[0]["type"], "video_read_call")

    def test_calls_per_turn_are_capped(self):
        t, src = self.turn()
        out = [vrc(f"call_{i}", src.handle, 0, 1, item_id=f"vrc_{i}") for i in range(N.MAX_CALLS_PER_TURN + 3)]
        response = SimpleNamespace(output=out)
        self.assertEqual(N.absorb(response, t), N.MAX_CALLS_PER_TURN)
        self.assertEqual(len(t.calls), N.MAX_CALLS_PER_TURN)


class Bridge(Base):
    def test_receipt_is_text_with_proof_only_for_a_pending_read(self):
        t, src = self.turn()
        call = self.absorb_one(t, vrc("call_v1", src.handle, 0, 2))
        _pair, out = self.run_tool(call)
        body = json.loads(out)
        self.assertEqual(body["proof"], N.proof(SID, call.call_id))
        self.assertNotIn("base64", out)
        direct = json.loads(N.bridge_tool({"video_id": src.handle, "start_seconds": 0, "end_seconds": 2},
                                          session_id=SID))
        self.assertNotIn("proof", direct, "a direct call by the model reads nothing")
        forged = json.loads(N.bridge_tool({"ref": N.MINTED_PREFIX + "0" * 24}, session_id=SID))
        self.assertNotIn("proof", forged)
        other = json.loads(N.bridge_tool({"ref": call.call_id}, session_id="another-session"))
        self.assertNotIn("proof", other, "another conversation cannot redeem this read")


class Materialise(Base):
    def first(self, t):
        items = [user("earlier turn"), {"type": "message", "role": "assistant", "content": "ok"}, user(FP)]
        return N.materialise(t, items, [{"type": "function", "name": N.BRIDGE_TOOL}])

    def test_first_request_offers_the_reference_and_the_client_tool(self):
        t, src = self.turn()
        plan = self.first(t)
        last = plan.items[-1]["content"]
        self.assertEqual([p["type"] for p in last][-2:], ["input_text", "input_video_reference"])
        self.assertEqual(last[-1], {"type": "input_video_reference", "execution": "client", "video_id": src.handle})
        self.assertIn(N.VIDEO_READ_TOOL, plan.tools)
        self.assertEqual(plan.items[0], user("earlier turn"), "earlier messages untouched")
        self.assertEqual(plan.new_reads, [])

    def test_proven_pair_is_swapped_for_native_call_and_output_with_media(self):
        t, src = self.turn()
        call = self.absorb_one(t, vrc("call_v1", src.handle, 1, 3, fps=2))
        pair, _ = self.run_tool(call)
        plan = N.materialise(t, [user(FP), *pair], [{"type": "function", "name": N.BRIDGE_TOOL}])
        native, out = plan.items[1], plan.items[2]
        self.assertEqual(native["type"], "video_read_call")
        self.assertEqual(native["call_id"], "call_v1", "call_id pairing kept")
        self.assertNotIn("id", native, "replayed output-item ids never go out (store=False)")
        self.assertEqual(out["type"], "video_read_call_output")
        self.assertEqual(out["call_id"], "call_v1")
        frames = out["output"]["frames"]
        self.assertEqual([f["timestamp_seconds"] for f in frames], [1, 1.5, 2, 2.5])
        self.assertTrue(all(f["image_url"].startswith("data:image/jpeg;base64,") for f in frames))
        self.assertEqual(out["output"]["audio"]["start_seconds"], 1)
        wav = base64.b64decode(out["output"]["audio"]["audio_url"].split(",", 1)[1])
        self.assertEqual(wav[:4], b"RIFF")
        self.assertEqual(len(plan.new_reads), 1)
        again = N.materialise(t, [user(FP), *pair], [{"type": "function", "name": N.BRIDGE_TOOL}])
        self.assertEqual(json.dumps(again.items[2]), json.dumps(out), "replayed byte-identically within the turn")
        self.assertEqual(again.new_reads, [], "a replay is not a new read")
        self.assertEqual(t.reads, 1)

    def test_missing_or_forged_proof_delivers_nothing(self):
        t, src = self.turn()
        call = self.absorb_one(t, vrc("call_v1", src.handle, 0, 2))
        args = call.arguments
        for output in ("Error: unknown tool senses_desktop_video_read",
                       json.dumps({"ref": call.call_id, "proof": "0" * 32})):
            items = [user(FP), {"type": "function_call", "call_id": call.call_id, "name": N.BRIDGE_TOOL,
                                "arguments": args},
                     {"type": "function_call_output", "call_id": call.call_id, "output": output}]
            plan = N.materialise(t, items, [])
            out = plan.items[2]
            self.assertEqual(out["type"], "video_read_call_output")
            self.assertIsInstance(out["output"], str)
            self.assertNotIn("base64", json.dumps(plan.items))
        unknown = [user(FP), {"type": "function_call", "call_id": "call_sdv_feedface", "name": N.BRIDGE_TOOL,
                              "arguments": "{}"},
                   {"type": "function_call_output", "call_id": "call_sdv_feedface",
                    "output": json.dumps({"proof": N.proof(SID, "call_sdv_feedface")})}]
        plan = N.materialise(t, unknown, [])
        self.assertEqual(plan.items[1:], unknown[1:], "a pair this turn never minted stays plain text")

    def test_reads_stay_inside_the_requested_interval(self):
        t, src = self.turn(lo=1.0, hi=2.0)
        c1 = self.absorb_one(t, vrc("call_a", src.handle, 0, 3, fps=2))
        p1, _ = self.run_tool(c1)
        c2 = self.absorb_one(t, vrc("call_b", src.handle, 2.5, 3.5, fps=2, item_id="vrc_2"))
        p2, _ = self.run_tool(c2)
        plan = N.materialise(t, [user(FP), *p1, *p2], [])
        frames = plan.items[2]["output"]["frames"]
        self.assertEqual([f["timestamp_seconds"] for f in frames], [1, 1.5], "clamped to the user's interval")
        self.assertEqual(plan.items[2]["output"]["audio"]["start_seconds"], 1)
        self.assertIsInstance(plan.items[4]["output"], str)
        self.assertIn("outside", plan.items[4]["output"])

    def test_strict_limits_per_read_and_per_turn(self):
        t, src = self.turn()
        bad = [vrc("c_fps", src.handle, 0, 1, fps=N.MAX_READ_FPS + 1, item_id="a"),
               vrc("c_big", src.handle, 0, 1, width=4000, height=2000, item_id="b"),
               vrc("c_bad", src.handle, 2, 1, item_id="c"),
               vrc("c_other", "v_000000000000", 0, 1, item_id="d")]
        pairs = []
        for item in bad:
            pairs += self.run_tool(self.absorb_one(t, item))[0]
        plan = N.materialise(t, [user(FP), *pairs], [])
        outs = [it for it in plan.items if it.get("type") == "video_read_call_output"]
        self.assertEqual(len(outs), 4)
        self.assertTrue(all(isinstance(o["output"], str) for o in outs), [o["output"] for o in outs])
        self.assertIn("not a video the user shared in this message", outs[3]["output"])
        self.assertEqual(t.reads, 0)
        t2, src2 = self.turn(turn="turn-2")
        pairs = []
        for i in range(N.MAX_READS_PER_TURN + 1):
            pairs += self.run_tool(self.absorb_one(t2, vrc(f"c{i}", src2.handle, 0, 0.5, fps=2,
                                                           modalities=("frames",), item_id=f"i{i}")))[0]
        plan = N.materialise(t2, [user(FP), *pairs], [])
        outs = [it for it in plan.items if it.get("type") == "video_read_call_output"]
        self.assertEqual(sum(isinstance(o["output"], dict) for o in outs), N.MAX_READS_PER_TURN)
        self.assertIn("limit", outs[-1]["output"])

    def test_identity_change_stops_everything(self):
        t, src = self.turn()
        pair, _ = self.run_tool(self.absorb_one(t, vrc("call_v1", src.handle, 0, 1)))
        F.make("mp4", self.home / "tmp", seconds=4.0, name="clip.mp4")
        os.replace(self.home / "tmp" / "clip.mp4", self.clip)
        with self.assertRaises(N.Refused) as cm:
            N.check_sources(t)
        self.assertIn("changed", str(cm.exception))

    def test_metadata_reports_only_the_shared_interval(self):
        t, src = self.turn(lo=1.0, hi=2.0)
        meta = {"type": "video_metadata_call", "id": "vmc_1", "call_id": "call_m", "execution": "client",
                "status": "completed", "video_id": src.handle}
        pair, _ = self.run_tool(self.absorb_one(t, meta))
        plan = N.materialise(t, [user(FP), *pair], [])
        out = plan.items[2]
        self.assertEqual(out["type"], "video_metadata_call_output")
        self.assertEqual(out["output"]["available_seconds"], [1.0, 2.0])

    def test_turn_message_must_be_found(self):
        t, _ = self.turn()
        with self.assertRaises(N.WireError):
            N.materialise(t, [user("something else entirely")], [])

    def test_over_budget_releases_oldest_reads(self):
        t, src = self.turn()
        pairs = []
        for i, (a, b) in enumerate(((0, 1), (1, 2), (2, 3))):
            pairs += self.run_tool(self.absorb_one(t, vrc(f"c{i}", src.handle, a, b, item_id=f"i{i}")))[0]
        full = N.materialise(t, [user(FP), *pairs], [])
        size = full.inline_bytes
        old = N.MAX_REQUEST_INLINE
        try:
            N.MAX_REQUEST_INLINE = int(size * 0.8)
            plan = N.materialise(t, [user(FP), *pairs], [])
        finally:
            N.MAX_REQUEST_INLINE = old
        outs = [it for it in plan.items if it.get("type") == "video_read_call_output"]
        self.assertEqual(outs[0]["output"], N.RELEASED_TEXT)
        self.assertIsInstance(outs[2]["output"], dict)
        self.assertLessEqual(plan.inline_bytes, int(size * 0.8))

    def test_bridge_availability_check(self):
        self.assertTrue(N.bridge_available([{"type": "function", "name": N.BRIDGE_TOOL}]))
        self.assertFalse(N.bridge_available([{"type": "function", "name": "tool_call"}]),
                         "a bare deferred bridge proves nothing about this agent's scope")
        catalog = {"type": "function", "name": "hermes_tool_search",
                   "description": f"Deferred tool catalog: | - {N.BRIDGE_TOOL}: Internal… | - todo_list: x"}
        self.assertTrue(N.bridge_available([catalog, {"type": "function", "name": "tool_call"}]))
        self.assertFalse(N.bridge_available([catalog]), "listed but no tool_call to invoke it")
        self.assertFalse(N.bridge_available([{"type": "function", "name": "todo"}]))
        self.assertFalse(N.bridge_available(None))


class Registry(Base):
    def test_turns_are_isolated_and_dropped(self):
        t1, s1 = self.turn()
        other, _ = self.turn(sid="sess-2")
        self.assertIs(N.REGISTRY.get(SID, TASK, TURN), t1)
        self.assertIsNone(N.REGISTRY.get(SID, TASK, "turn-2"))
        t2, s2 = self.turn(turn="turn-2")
        self.assertNotEqual(s1.handle, s2.handle)
        self.assertIsNone(N.REGISTRY.get(SID, TASK, TURN), "a newer watch turn retires the older one")
        self.assertIs(N.REGISTRY.get(SID, TASK, "turn-2"), t2)
        self.assertIs(N.REGISTRY.get("sess-2", TASK, TURN), other, "other conversations are unaffected")
        N.REGISTRY.drop(SID, TASK, "turn-2")
        self.assertIsNone(N.REGISTRY.get(SID, TASK, "turn-2"))
        N.REGISTRY.drop_session("sess-2")
        self.assertIsNone(N.REGISTRY.get("sess-2", TASK, TURN))


class Policy(unittest.TestCase):
    def test_video_modes_are_separate_opt_ins(self):
        home = str(harness.fresh_home("desk-native-policy"))
        self.assertEqual(S.load_policy(home)["video"], "closed")
        for mode in ("native", "window", "closed"):
            self.assertEqual(S.save_policy(home, video=mode)["video"], mode)
        with self.assertRaises(ValueError):
            S.save_policy(home, video="experimental")
        root = os.path.join(home, S.DIRNAME, S.POLICY)
        with open(root, "w") as fh:
            json.dump({"audio": "experimental", "video": "experimental"}, fh)
        pol = S.load_policy(home)
        self.assertEqual(pol["video"], "closed", "the 0.2.0 value selects no mode (no silent substitution)")
        self.assertEqual(pol["audio"], "experimental", "audio keeps working")


if __name__ == "__main__":
    unittest.main(verbosity=2)
