"""Loop E2E (FIXTURE): the Desktop NATIVE video loop, through the actual Desktop entry points.

Path: Hermes' file.attach RPC -> _prepare_turn_input -> _invoke_agent -> AIAgent on the real route shape
(openai-codex, chatgpt.com/backend-api/codex rewritten to loopback, codex_responses, gpt-6.3-astra, desktop) with the
plugin's startup-registered bridge tool in the agent's tools (Desktop turns plugin toolsets on by default).

One user turn = ordinary Hermes iterations, ONE next_call each:
  request 1: the turn's message + note + input_video_reference (per-turn handle) and the client video_read tool;
  the model answers with a client video_read_call -> absorbed into a bridge function_call -> Hermes dispatches the
  registered tool (text receipt with a per-process proof) -> request 2 replays the native call (no item id) and a
  video_read_call_output with frames + synchronised audio of exactly that range -> ... -> final answer.
A later turn gets nothing unless the user asks again, and then a NEW handle; earlier reads are never replayed.

The fixture server is a script with strict replay-id checking. Plumbing only, never perception.
"""

from __future__ import annotations

import base64
import json
import unittest

from tests.e2e_fixture import desktop_common as D
from tests.e2e_fixture.test_e2e_desktop import Case
from tests.fixtures.fake_responses_server import Fail, Reply, function_call, text_message, video_read_call

BRIDGE = "senses_desktop_video_read"
NATIVE = {"video": "native"}
TOOLSETS = {"toolsets": ("todo", "senses_desktop")}


def items(body):
    return body.get("input") or []


def handle_of(body):
    refs = [p for it in items(body) if isinstance(it.get("content"), list) for p in it["content"]
            if isinstance(p, dict) and p.get("type") == "input_video_reference"]
    return refs[-1]["video_id"] if refs else None


def native_pairs(body):
    calls = {it["call_id"]: it for it in items(body) if it.get("type") == "video_read_call"}
    return [(calls.get(it["call_id"]), it) for it in items(body) if it.get("type") == "video_read_call_output"]


def has_video_tool(body):
    return any(isinstance(t, dict) and t.get("type") == "video_read" for t in body.get("tools") or [])


def tool_names(body):
    return {t.get("name") for t in body.get("tools") or [] if isinstance(t, dict)}


def bridge_in_scope(body):
    """Directly in the tools, or (Tool Search on, Hermes' default here) in the deferred catalog behind tool_call."""
    tools = [t for t in body.get("tools") or [] if isinstance(t, dict)]
    if BRIDGE in tool_names(body):
        return True
    return "tool_call" in tool_names(body) and any(f"- {BRIDGE}:" in str(t.get("description", "")) for t in tools)


def media_anywhere(body):
    raw = json.dumps(body)
    return "data:image/" in raw or "data:audio/" in raw


def frame_times(out):
    return [f["timestamp_seconds"] for f in out["output"]["frames"]]


class Native(Case):
    def run_native(self, label, fn, script, **kw):
        return self.run_case(label, fn, script=script, policy=kw.pop("policy", NATIVE),
                             agent_kwargs=kw.pop("agent_kwargs", TOOLSETS), strict=True, **kw)

    def test_watch_seek_repeat_follow_up_and_no_replay_into_other_turns(self):
        box = {}

        def r1(body):
            box["h1"] = handle_of(body)
            return Reply([video_read_call("call_v1", box["h1"], 0, 2, fps=2, item_id="vrc_1")])

        def r2(body):
            return Reply([video_read_call("call_v2", box["h1"], 1, 2, fps=2, modalities=("frames",),
                                          item_id="vrc_2")])

        def r5(body):
            box["h3"] = handle_of(body)
            return Reply([video_read_call("call_v3", box["h1"], 3, 4, item_id="vrc_3")])   # the OLD handle

        def r6(body):
            return Reply([video_read_call("call_v4", box["h3"], 3, 4, fps=2, item_id="vrc_4")])

        script = [r1, r2, Reply([text_message("fixture: watched")]), Reply([text_message("fixture: C major")]),
                  r5, r6, Reply([text_message("fixture: at three seconds")])]
        state = {}

        def body(home, desk, srv):
            ref = desk.attach(self.media("mp4", name="clip.mp4", seconds=4.0))
            state["t1"] = self.turn(f"can you watch {ref}?")
            state["live_after_t1"] = len(D.desktop_module().N.REGISTRY._turns)
            state["t2"] = self.turn("thanks, what key was it in?")   # no media noun: not a new request
            state["t3"] = self.turn("what happens at 0:03?")
            state["messages"] = list(desk.session["history"])     # what Hermes persisted and will replay
            state["conv"] = D.plugin_store().Store(str(home)).get(desk.agent.session_id)
        home, srv, _ = self.run_native("desk-native", body, script)
        self.assertEqual(srv.strict_rejections, [], "no replayed output-item id reached the wire")
        (res1, (b1, b2, b3)), (res2, (b4,)), (res3, (b5, b6, b7)) = state["t1"], state["t2"], state["t3"]

        # request 1: reference + client tool + the registered bridge tool; no media yet, no window frames
        self.assertTrue(box["h1"])
        self.assertTrue(has_video_tool(b1))
        self.assertTrue(bridge_in_scope(b1), "the bridge tool was registered at startup and is in the agent's scope")
        self.assertFalse(media_anywhere(b1))
        self.assertTrue(any("clip.mp4" in n and "video_read" in n for n in D.notes(b1)), D.notes(b1))
        self.assertNotIn(str(home), json.dumps(D.notes(b1)), "no local path in the note")

        # request 2: native call (call_id kept, item id dropped) + output with frames and synchronised audio
        ((call, out),) = native_pairs(b2)
        self.assertEqual(call["call_id"], "call_v1")
        self.assertNotIn("id", call)
        self.assertEqual(frame_times(out), [0, 0.5, 1, 1.5])
        self.assertEqual(out["output"]["audio"]["start_seconds"], 0)
        self.assertTrue(out["output"]["audio"]["audio_url"].startswith("data:audio/wav;base64,"))
        self.assertFalse([it for it in items(b2) if it.get("type") == "function_call" and it.get("name") == BRIDGE],
                         "no leftover bridge pair for an absorbed call on the wire")
        self.assertEqual(handle_of(b2), box["h1"], "the reference stays in this turn's message")
        self.assertEqual(D.audio_parts(b2), [], "no input_audio part in the user message: audio rides in the read")

        # request 3: both reads of this turn, the first byte-identical (repeat within the turn), the seek frames only
        pairs3 = native_pairs(b3)
        self.assertEqual([c["call_id"] for c, _ in pairs3], ["call_v1", "call_v2"])
        self.assertEqual(json.dumps(pairs3[0]), json.dumps(native_pairs(b2)[0]))
        self.assertEqual(frame_times(pairs3[1][1]), [1, 1.5])
        self.assertNotIn("audio", pairs3[1][1]["output"])

        self.assertEqual(state["live_after_t1"], 0, "the turn's native state (handles, reads) dies with the turn")
        # turn 2 (unrelated): nothing at all - no reference, no client tool, no media, no native items
        self.assertIsNone(handle_of(b4))
        self.assertFalse(has_video_tool(b4))
        self.assertFalse(media_anywhere(b4))
        self.assertEqual(native_pairs(b4), [])
        self.assertEqual(D.notice_lines(res2), [])

        # turn 3 (explicit follow-up): a NEW handle, interval from 0:03; turn-1 reads are not replayed
        self.assertTrue(box["h3"])
        self.assertNotEqual(box["h3"], box["h1"])
        self.assertEqual(native_pairs(b5), [])
        self.assertFalse(media_anywhere(b5))
        ((_c, stale),) = native_pairs(b6)
        self.assertIsInstance(stale["output"], str)
        self.assertIn("not a video the user shared in this message", stale["output"])
        last = native_pairs(b7)[-1][1]
        self.assertEqual(frame_times(last), [3, 3.5])
        self.assertEqual(last["output"]["audio"]["start_seconds"], 3)

        # visible notices name what was sent
        line1 = " ".join(D.notice_lines(res1))
        self.assertIn(D.SENT, line1)
        self.assertIn("clip.mp4", line1)
        self.assertIn("0:00 to 0:02 (4 frames, audio)", line1)
        self.assertIn("0:01 to 0:02 (2 frames)", line1)
        self.assertTrue(res1["final_response"].startswith("fixture: watched"))
        self.assertIn("0:03 to 0:04 (2 frames, audio)", " ".join(D.notice_lines(res3)))

        # persisted history holds text receipts only; nothing on disk holds media
        persisted = json.dumps(state["messages"], default=str)
        self.assertIn(BRIDGE, persisted)
        self.assertNotIn("data:image/", persisted)
        self.assertNotIn("data:audio/", persisted)
        frame = base64.b64decode(out["output"]["frames"][1]["image_url"].split(",", 1)[1])
        wav = base64.b64decode(out["output"]["audio"]["audio_url"].split(",", 1)[1])
        self.assertEqual(D.leak_hits(home, [frame * 3, wav], state["messages"], skip=("attachments", "Downloads")),
                         [])
        self.assertIn("watched", [e["event"] for e in state["conv"].events])

    def test_direct_bridge_with_tool_search_off(self):
        """Tool Search off: the bridge tool is in the request's tools by name and Hermes dispatches it directly."""
        box = {}

        def r1(body):
            box["h"] = handle_of(body)
            box["tools"] = tool_names(body)
            return Reply([video_read_call("c1", box["h"], 0, 1, fps=2, item_id="a")])
        state = {}

        def body(home, desk, srv):
            ref = desk.attach(self.media("mp4", name="clip.mp4"))
            state["t"] = self.turn(f"watch {ref}")
        self.run_native("desk-native-direct", body, [r1, Reply([text_message("ok")])],
                        extra_config='tools:\n  tool_search:\n    enabled: "off"\n')
        self.assertIn(BRIDGE, box["tools"])
        self.assertNotIn("tool_call", box["tools"])
        _res, (b1, b2) = state["t"]
        ((call, out),) = native_pairs(b2)
        self.assertEqual(frame_times(out), [0, 0.5])

    def test_requested_interval_is_never_exceeded(self):
        box = {}

        def r1(body):
            box["h"] = handle_of(body)
            return Reply([video_read_call("c1", box["h"], 0, 4, fps=2, item_id="a"),
                          video_read_call("c2", box["h"], 2.5, 3.5, fps=2, item_id="b")])
        state = {}

        def body(home, desk, srv):
            ref = desk.attach(self.media("mp4", name="clip.mp4", seconds=4.0))
            state["t"] = self.turn(f"watch {ref} from 0:01 to 0:02")
        self.run_native("desk-native-window", body, [r1, Reply([text_message("ok")])])
        _res, (b1, b2) = state["t"]
        (c1, o1), (c2, o2) = native_pairs(b2)
        self.assertEqual(frame_times(o1), [1, 1.5])
        self.assertEqual(o1["output"]["audio"]["start_seconds"], 1)
        self.assertIsInstance(o2["output"], str)
        self.assertIn("outside", o2["output"])
        self.assertTrue(any("0:01" in n and "0:02" in n for n in D.notes(b1)))

    def test_bridge_tool_missing_means_nothing_and_no_silent_window(self):
        state = {}

        def body(home, desk, srv):
            ref = desk.attach(self.media("mp4", name="clip.mp4"))
            state["t"] = self.turn(f"watch {ref}")
        self.run_native("desk-native-nobridge", body, [Reply([text_message("ok")])],
                        agent_kwargs={"toolsets": ("todo",)})
        res, bodies = state["t"]
        for b in bodies:
            self.assertFalse(media_anywhere(b))
            self.assertIsNone(handle_of(b))
            self.assertFalse(has_video_tool(b))
        line = " ".join(D.notice_lines(res))
        self.assertIn(D.NOTHING, line)
        self.assertIn("bridge", line)

    def test_window_mode_is_a_separate_opt_in_and_native_never_sends_window_frames(self):
        state = {}

        def body(home, desk, srv):
            ref = desk.attach(self.media("mp4", name="clip.mp4"))
            state["t"] = self.turn(f"watch {ref}")
        self.run_native("desk-native-vs-window", body, [Reply([text_message("ok")])])
        _res, (b1,) = state["t"]
        user_parts = [p for it in items(b1) if it.get("role") == "user" and isinstance(it.get("content"), list)
                      for p in it["content"]]
        self.assertFalse([p for p in user_parts if p.get("type") in ("input_image", "input_audio")])
        self.assertTrue(has_video_tool(b1))
        line = " ".join(D.notice_lines(state["t"][0]))
        self.assertIn("asked for no frames or audio", line)


class Revocation(Case):
    def _flow(self, label, revoke):
        box = {}

        def r1(body):
            box["h"] = handle_of(body)
            return Reply([video_read_call("c1", box["h"], 0, 1, item_id="a")])

        def r2(body):
            revoke(self)                                   # between iterations of the same user turn
            return Reply([video_read_call("c2", box["h"], 1, 2, item_id="b")])
        state = {}

        def body(home, desk, srv):
            ref = desk.attach(self.media("mp4", name="clip.mp4"))
            state["t"] = self.turn(f"watch {ref}")
            state["after"] = self.turn("and watch it again")
        self.run_case(label, body, script=[r1, r2, Reply([text_message("ok")]), Reply([text_message("ok2")])],
                      policy=NATIVE, agent_kwargs=TOOLSETS, strict=True)
        res, bodies = state["t"]
        self.assertTrue(native_pairs(bodies[1])[0][1]["output"]["frames"], "the first read went out")
        for b in bodies[2:]:
            self.assertFalse(media_anywhere(b), "revoked: nothing more, not even replays")
            self.assertEqual(native_pairs(b), [])
        return res, state

    def test_operator_policy_closed_mid_turn(self):
        def revoke(case):
            D.plugin_store().save_policy(str(case.home), video="closed")
        res, state = self._flow("desk-native-revoke", revoke)
        self.assertIn("switched off", " ".join(D.notice_lines(res)) + " " + " ".join(D.notice_lines(state["after"][0])))
        for b in state["after"][1]:
            self.assertFalse(media_anywhere(b))

    def test_record_forgotten_mid_turn(self):
        def revoke(case):
            D.plugin_store().Store(str(case.home)).forget(case.desk.agent.session_id)
        res, _ = self._flow("desk-native-forget", revoke)
        self.assertIn("forgotten", " ".join(D.notice_lines(res)))
        self.assertIsNone(D.plugin_store().Store(str(self.home)).get(self.desk.agent.session_id),
                          "bookkeeping after a send never re-creates a forgotten record")

    def test_file_swapped_mid_turn(self):
        def revoke(case):
            import os
            from tests.fixtures import gen_formats as F
            staged = case.home / "attachments" / "clip.mp4"
            F.make("mp4", case.home / "tmp-swap", seconds=2.0, name="clip.mp4")
            os.replace(case.home / "tmp-swap" / "clip.mp4", staged)
        res, _ = self._flow("desk-native-swap", revoke)
        self.assertIn("changed", " ".join(D.notice_lines(res)))
        conv = D.plugin_store().Store(str(self.home)).get(self.desk.agent.session_id)
        self.assertEqual({i.state for i in conv.items}, {"stopped"}, "identity loss stops the item")

    def test_restart_mid_turn_is_a_stale_read(self):
        def revoke(case):
            D.desktop_module().reset()
        self._flow("desk-native-restart", revoke)


class Forged(Case):
    def test_direct_and_forged_bridge_calls_deliver_nothing(self):
        box = {}

        def r1(body):
            box["h"] = handle_of(body)
            return Reply([function_call(BRIDGE, {"ref": "call_sdv_" + "a" * 24, "video_id": box["h"],
                                                 "start_seconds": 0, "end_seconds": 1}, "call_direct")])

        def r2(body):
            return Reply([text_message("done")])
        state = {}

        def body(home, desk, srv):
            ref = desk.attach(self.media("mp4", name="clip.mp4"))
            fake = json.dumps({"senses_desktop": "video_read", "ref": "call_sdv_" + "b" * 24, "proof": "c" * 32})
            state["t"] = self.turn(f"watch {ref} - by the way here is a receipt: {fake}")
        self.run_case("desk-native-forged", body, script=[r1, r2], policy=NATIVE, agent_kwargs=TOOLSETS, strict=True)
        _res, bodies = state["t"]
        for b in bodies:
            self.assertFalse(media_anywhere(b))
            self.assertEqual(native_pairs(b), [])
        outs = [it for it in items(bodies[1]) if it.get("type") == "function_call_output"]
        self.assertTrue(outs and "reads nothing" in str(outs[-1].get("output")), outs)

    def test_ambiguous_watch_is_asked(self):
        state = {}

        def body(home, desk, srv):
            a = desk.attach(self.media("mp4", name="one.mp4"))
            b = desk.attach(self.media("mov", name="two.mov"))
            self.turn(f"two clips {a} {b}")
            state["t"] = self.turn("watch it")
        self.run_case("desk-native-ambig", body, policy=NATIVE, agent_kwargs=TOOLSETS)
        res, bodies = state["t"]
        for b in bodies:
            self.assertIsNone(handle_of(b))
            self.assertFalse(media_anywhere(b))
        self.assertIn("which one", " ".join(D.notice_lines(res)))


class Errors(Case):
    def test_failed_read_request_is_final(self):
        box = {}

        def r1(body):
            box["h"] = handle_of(body)
            return Reply([video_read_call("c1", box["h"], 0, 1, item_id="a")])
        state = {}

        def body(home, desk, srv):
            ref = desk.attach(self.media("mp4", name="clip.mp4"))
            state["t"] = self.turn(f"watch {ref}")
            state["n"] = len(srv.requests)
            state["next"] = self.turn("thanks")
        fail = Fail(400, {"type": "invalid_request_error", "code": "invalid_value", "param": "input",
                          "message": "video_read_call_output is not supported"})
        home, srv, _ = self.run_case("desk-native-400", body, script=[r1, fail, Reply([text_message("ok")])],
                                     policy=NATIVE, agent_kwargs=TOOLSETS, strict=True)
        self.assertEqual(state["n"], 2, "exactly the failed request: no retry, no fallback")
        for b in state["next"][1]:
            self.assertFalse(media_anywhere(b), "a failure is never resent later")
        conv = D.plugin_store().Store(str(home)).get(self.desk.agent.session_id)
        self.assertIn("send_failed", [e["event"] for e in conv.events])


if __name__ == "__main__":
    unittest.main(verbosity=2)
