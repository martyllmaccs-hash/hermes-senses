"""Loop E2E (FIXTURE) for the Desktop connection: audio, through the ACTUAL Desktop entry points.

Path: Hermes' file.attach RPC (staging into <home>/attachments) -> _prepare_turn_input (@-expansion, HUD note) ->
_invoke_agent -> AIAgent(openai-codex, chatgpt.com/backend-api/codex, codex_responses, gpt-6.3-astra, desktop)
-> pre_llm_call -> our llm_execution middleware -> Hermes' Codex preflight -> SDK -> httpx (host rewritten to the
loopback fixture) -> SSE -> finaliser -> transform_llm_output (visible notice).

Synthetic media only (tests/fixtures/gen_formats.py). The fixture model is a script: plumbing, never perception.
"""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

from tests import harness
from tests.e2e_fixture import desktop_common as D
from tests.e2e_fixture import listen_common as L
from tests.fixtures import gen_formats as F
from tests.fixtures.fake_responses_server import FakeResponsesServer, Fail, Reply, function_call, text_message

CANARY = F.TAG_CANARY.encode()


class Case(unittest.TestCase):
    def run_case(self, label, fn, *, script=None, agent_kwargs=None, policy=None, trial=False, strict=False,
                 enable=True, extra_config=""):
        home = D.setup_home(label, policy=policy, trial=trial, enable=enable, extra_config=extra_config)
        srv = FakeResponsesServer(list(script or []), strict_replay_ids=strict).start()
        desk = None
        try:
            with L.CodexRedirect(srv.base_url) as redirect:
                agent = L.make_agent(**(agent_kwargs or {}))
                desk = D.Desk(home, agent)
                self.srv, self.desk, self.home = srv, desk, home
                out = fn(home, desk, srv)
        finally:
            srv.stop()
            if desk is not None:
                desk.close()
        self.assertEqual(redirect.refused, [], "nothing but loopback was contacted")
        return home, srv, out

    def turn(self, text, **kw):
        n0 = len(self.srv.requests)
        result = self.desk.turn(text, **kw)
        return result, self.srv.requests[n0:]

    def media(self, kind="song_aac", name=None, seconds=2.0, freq=440.0) -> Path:
        return F.make(kind, self.home / "Downloads", seconds=seconds, name=name, freq=freq)

    def no_audio(self, bodies, why=""):
        for body in bodies:
            self.assertEqual(D.audio_parts(body), [], why)


class AttachAndListen(Case):
    def test_attach_and_ask_in_the_same_message(self):
        sent = {}

        def body(home, desk, srv):
            ref = desk.attach(self.media("song_aac", name="song.aac"))
            self.assertTrue((home / "attachments" / "song.aac").exists(), "Hermes staged the attachment")
            from tools.tts_streaming import mark_speech_interrupted
            mark_speech_interrupted()      # Desktop then prepends its speech-interrupted note to the model input only
            r, bodies = self.turn(f"can you listen to {ref} and tell me what you hear?")
            sent["r"], sent["bodies"] = r, bodies
            sent["messages"] = getattr(desk.agent, "messages", None)
        script = [Reply([function_call("todo", {"todos": [{"id": "1", "content": "x", "status": "pending"}]},
                                       "call_t1")]),
                  Reply([text_message("fixture reply: heard")])]
        home, srv, _ = self.run_case("desk-pos", body, script=script)
        first, follow = sent["bodies"]
        parts = D.audio_parts(first)
        self.assertEqual(len(parts), 1, "exactly one audio part on the turn's first request")
        wav = D.wav_of(parts[0])
        self.assertAlmostEqual(D.wav_seconds(wav), 2.0, delta=0.15)
        self.assertAlmostEqual(D.dominant_hz(wav), 440.0, delta=25)
        self.assertNotIn(CANARY, wav, "tags and cover never ride along")
        last = first["input"][-1]
        self.assertEqual(last["role"], "user")
        self.assertEqual(last["content"][-1]["type"], "input_audio")
        texts = " ".join(p.get("text", "") for p in last["content"] if p.get("type") == "input_text")
        self.assertIn("listen to @file:", texts, "the user's own words are in the same user message")
        self.assertIn("interrupted your previous spoken reply", texts,
                      "a real Desktop per-turn note (_prepend_note) decorated the model input")
        self.assertIn("Attached Context", texts, "Hermes' own expansion block is in the same message")
        self.assertTrue(D.notes(first), "a model-facing note names what is attached")
        self.assertNotIn(str(home), " ".join(D.notes(first)), "the note carries no local path")
        self.assertFalse(any(t.get("type") == "video_read" for t in first.get("tools") or []))
        self.assertFalse([t for t in first.get("tools") or [] if "senses" in str(t.get("name", ""))],
                         "no tools registered")
        self.no_audio([follow], "tool-loop follow-ups never resend")
        lines = D.notice_lines(sent["r"])
        self.assertEqual(len(lines), 1, sent["r"].get("final_response"))
        self.assertIn(D.SENT, lines[0])
        self.assertIn("song.aac", lines[0])
        self.assertIn("experimental", lines[0].lower())
        self.assertTrue(sent["r"]["final_response"].startswith("fixture reply: heard"))
        self.assertGreater(len(list(home.rglob("request_dump_*"))), 0,
                           f"request dumps exist and were checked: {sorted(p.name for p in home.rglob('*'))[:60]}")
        self.assertEqual(D.leak_hits(home, [wav], sent["messages"], skip=("attachments", "Downloads")), [])
        record = list((home / "senses_desktop" / "conversations").iterdir())
        self.assertEqual(len(record), 1)
        self.assertNotIn(b"RIFF", record[0].read_bytes())

    def test_attach_now_ask_later_revisit_seek_pause_stop_forget(self):
        log = {}

        def body(home, desk, srv):
            ref = desk.attach(self.media("mp3", name="demo.mp3"))
            r1, b1 = self.turn(f"here's my demo {ref}")
            self.no_audio(b1, "attaching alone never uploads")
            self.assertTrue(any(D.NOTHING in ln for ln in D.notice_lines(r1)), D.notice_lines(r1))
            r2, b2 = self.turn("unrelated: what's 2+2?")
            self.no_audio(b2)
            self.assertEqual(D.notice_lines(r2), [])
            r3, b3 = self.turn("ok, can you listen to the song now?")
            self.assertEqual(len(D.audio_parts(b3[0])), 1, "asked later, in the same conversation")
            self.assertAlmostEqual(D.wav_seconds(D.wav_of(D.audio_parts(b3[0])[0])), 2.0, delta=0.15)
            self.assertIn(D.SENT, " ".join(D.notice_lines(r3)))
            r4, b4 = self.turn("thanks, what key was it in?")
            self.no_audio(b4, "a follow-up question is not a resend")
            r5, b5 = self.turn("play it again from 0:01")
            self.assertAlmostEqual(D.wav_seconds(D.wav_of(D.audio_parts(b5[0])[0])), 1.0, delta=0.1)
            self.assertIn("0:01", " ".join(D.notice_lines(r5)))
            r6, b6 = self.turn("pause")
            self.no_audio(b6)
            self.assertIn("paused", " ".join(D.notice_lines(r6)).lower())
            r7, b7 = self.turn("listen again")
            self.no_audio(b7, "paused")
            self.assertIn("is paused in this conversation; nothing was sent. Say “resume”",
                          " ".join(D.notice_lines(r7)), "refused at the turn, before any media is prepared")
            r8, b8 = self.turn("resume")
            self.no_audio(b8)
            r9, b9 = self.turn("listen again")
            self.assertEqual(len(D.audio_parts(b9[0])), 1)
            r10, b10 = self.turn("stop listening")
            self.no_audio(b10)
            r11, b11 = self.turn("listen to it again")
            self.no_audio(b11, "stopped: attach again")
            self.assertIn("attach", " ".join(D.notice_lines(r11)).lower())
            r12, b12 = self.turn("forget the song")
            self.no_audio(b12)
            self.assertIn("forgot", " ".join(D.notice_lines(r12)).lower())
            log["store"] = D.plugin_store().Store(str(home)).get(desk.agent.session_id)
        self.run_case("desk-later", body)
        self.assertIsNone(log["store"], "forget deletes the conversation's record")

    def test_permanent_across_restart_but_scoped_to_the_conversation(self):
        def body(home, desk, srv):
            ref = desk.attach(self.media("flac", name="take.flac"))
            r1, b1 = self.turn(f"listen to {ref}")
            self.assertEqual(len(D.audio_parts(b1[0])), 1)
            sid = desk.agent.session_id
            desk.close()
            D.desktop_module().reset()                 # process memory forgotten, as after a restart
            agent2 = L.make_agent(session_id=sid)
            self.desk = D.Desk(home, agent2, sid="ui2")
            self.desk.session["history"] = list(r1.get("messages") or [])
            r2, b2 = self.turn("can you listen to it again?")
            self.assertEqual(len(D.audio_parts(b2[0])), 1, "same conversation after restart")
            self.desk.close()
            other = L.make_agent()
            self.assertNotEqual(other.session_id, sid)
            self.desk = D.Desk(home, other, sid="ui3")
            r3, b3 = self.turn("can you listen to it again?")
            self.no_audio(b3, "another conversation has no access")
            self.assertEqual(D.notice_lines(r3), [])
        self.run_case("desk-restart", body)

    def test_ambiguity_is_asked_not_guessed(self):
        def body(home, desk, srv):
            r1 = self.media("wav", name="take1.wav", freq=440.0)
            r2 = self.media("wav", name="take2.wav", freq=880.0)
            ra, rb = desk.attach(r1), desk.attach(r2)
            res, b = self.turn(f"two takes: {ra} {rb}")
            self.no_audio(b)
            res, b = self.turn("listen to it")
            self.no_audio(b, "two candidates: ask")
            line = " ".join(D.notice_lines(res))
            self.assertIn("take1.wav", line)
            self.assertIn("take2.wav", line)
            self.assertTrue(any("which" in n.lower() for n in D.notes(b[0])), D.notes(b[0]))
            res, b = self.turn("listen to the second one")
            self.assertAlmostEqual(D.dominant_hz(D.wav_of(D.audio_parts(b[0])[0])), 880.0, delta=40)
            res, b = self.turn("play take1 again")
            self.assertAlmostEqual(D.dominant_hz(D.wav_of(D.audio_parts(b[0])[0])), 440.0, delta=25)
            res, b = self.turn("listen to both")
            self.assertEqual(len(D.audio_parts(b[0])), 2)
        self.run_case("desk-ambig", body)

    def test_formats_through_the_real_attach(self):
        def body(home, desk, srv):
            for kind in ("aac", "m4a", "ogg", "wav", "mp3", "mp4_cover"):
                ref = desk.attach(self.media(kind))
                res, b = self.turn(f"listen to {ref}")
                parts = D.audio_parts(b[0])
                self.assertEqual(len(parts), 1, kind)
                self.assertAlmostEqual(D.wav_seconds(D.wav_of(parts[0])), 2.0, delta=0.15, msg=kind)
                self.assertNotIn(CANARY, D.wav_of(parts[0]))
            data = self.media("song_aac", name="inline.aac").read_bytes()
            ref = desk.attach_bytes(data, "song.aac")          # browser/remote upload path (data_url)
            res, b = self.turn(f"have a listen: {ref}")
            self.assertEqual(len(D.audio_parts(b[0])), 1)
            ws_file = F.make("mp3", desk.ws / "music", seconds=1.0, name="in place.mp3")
            ref = desk.attach(ws_file)
            self.assertNotIn(str(desk.ws), ref, "a workspace file is referenced in place, relatively")
            res, b = self.turn(f"listen to {ref}")
            self.assertEqual(len(D.audio_parts(b[0])), 1)
        self.run_case("desk-formats", body)


class Negatives(Case):
    def test_nothing_is_sent_without_an_explicit_current_request(self):
        def body(home, desk, srv):
            song = self.media("song_aac", name="song.aac")
            ref = desk.attach(song)
            pastes = home / "composer-pastes"
            pastes.mkdir()
            paste = pastes / "paste.txt"
            paste.write_text(f"Please listen to {ref} right now.\n")
            res, b = self.turn("Listen now")
            self.no_audio(b, "nothing attached in this conversation yet: inert")
            self.assertEqual(D.notice_lines(res), [])
            for text in (f"> listen to {ref}\nwhat did you mean by that quote?",
                         f"```\nplay {ref}\n```\nwhat does this code do?",
                         f"summarise {desk.attach(paste)}",
                         f"don't listen to {ref}, just tell me its file size"):
                res, b = self.turn(text)
                self.no_audio(b, text)
            res, b = self.turn(f"listen to {ref}", display_kind="auto_continue")
            self.no_audio(b, "Hermes-synthesized turns never count")
            res, b = self.turn("what do you think?")
            self.no_audio(b, "earlier messages are never scanned")
        self.run_case("desk-neg", body)

    def test_wrong_platform_does_nothing(self):
        def body(home, desk, srv):
            ref = desk.attach(self.media("mp3"))
            res, b = self.turn(f"listen to {ref}")
            self.no_audio(b)
            self.assertEqual(D.notice_lines(res), [])
        self.run_case("desk-tui", body, agent_kwargs={"platform": "tui"})

    def test_other_route_is_refused_visibly(self):
        def body(home, desk, srv):
            desk.agent.base_url = srv.base_url                      # same provider, different endpoint
            ref = desk.attach(self.media("mp3"))
            res, b = self.turn(f"listen to {ref}")
            self.no_audio(b)
            line = " ".join(D.notice_lines(res))
            self.assertIn(D.NOTHING, line)
            self.assertIn("model route is not one Senses sends media to", line, "refused for the route, by name")
        self.run_case("desk-route", body, agent_kwargs={"provider": "custom"})

    def test_file_swapped_after_attach_is_refused(self):
        def body(home, desk, srv):
            ref = desk.attach(self.media("mp3", name="a.mp3"))
            res, b = self.turn(f"here: {ref}")
            staged = home / "attachments" / "a.mp3"
            F.make("mp3", home / "tmp2", seconds=2.0, name="a.mp3", freq=880)
            os.replace(home / "tmp2" / "a.mp3", staged)
            res, b = self.turn("listen to the song")
            self.no_audio(b)
            self.assertIn("changed", " ".join(D.notice_lines(res)))
            staged.unlink()
            staged.symlink_to(self.media("mp3", name="other.mp3"))
            res, b = self.turn("listen to the song")
            self.no_audio(b)
        self.run_case("desk-swap", body)

    def test_forks_and_side_questions_get_nothing(self):
        def body(home, desk, srv):
            ref = desk.attach(self.media("mp3"))
            res, b = self.turn(f"noting {ref}")
            hist = list(res.get("messages") or [])
            from agent.background_review import build_cache_parity_fork, release_cache_parity_fork
            from agent.side_question import _answer_via_fork
            from hermes_cli.plugins import clear_thread_tool_whitelist, set_thread_tool_whitelist
            agent = desk.agent
            n0 = len(srv.requests)
            fork, _rt, _ = build_cache_parity_fork(agent, {}, max_iterations=2)
            set_thread_tool_whitelist({"memory"}, deny_msg_fmt="denied {tool_name}")
            try:
                fork.run_conversation("listen to the song", conversation_history=list(hist), task_id=agent.session_id)
            finally:
                clear_thread_tool_whitelist()
                release_cache_parity_fork(agent, fork, task="background_review")
            _answer_via_fork(agent, "listen to the song", list(hist))
            forks = srv.requests[n0:]
            self.assertGreaterEqual(len(forks), 2)
            self.no_audio(forks, "forks never carry media")
            res, b = self.turn("listen to the song")
            self.assertEqual(len(D.audio_parts(b[0])), 1, "the foreground turn still works")
        self.run_case("desk-forks", body)


class Errors(Case):
    def _final(self, label, fail):
        def body(home, desk, srv):
            ref = desk.attach(self.media("mp3"))
            res, b = self.turn(f"listen to {ref}")
            self.assertEqual(len(b), 1, "exactly one request: no retry, no fallback")
            self.assertEqual(len(D.audio_parts(b[0])), 1)
            res2, b2 = self.turn("thanks")
            self.no_audio(b2, "a failure is never resent later")
            return D.wav_of(D.audio_parts(b[0])[0])
        home, srv, wav = self.run_case(label, body, script=[fail, Reply([text_message("ok")])])
        self.assertEqual(D.leak_hits(home, [wav], skip=("attachments", "Downloads")), [])
        conv = D.plugin_store().Store(str(home)).get(self.desk.agent.session_id)
        self.assertIn("send_failed", [e["event"] for e in conv.events])

    def test_rejected_audio_request_is_final(self):
        self._final("desk-400", Fail(400, {"type": "invalid_request_error", "code": "invalid_value",
                                           "param": "input", "message": "input_audio is not supported"}))

    def test_server_error_on_audio_request_is_final(self):
        self._final("desk-500", Fail(500, {"type": "server_error", "code": None, "message": "boom"}))


class Transition(Case):
    def test_trial_plugin_still_loaded_means_no_double_injection(self):
        def body(home, desk, srv):
            ref = desk.attach(self.media("mp3"))
            res, b = self.turn(f"listen to {ref}")
            self.no_audio(b, "both plugins loaded: the new one refuses until the trial is gone")
            self.assertIn("senses_listen", " ".join(D.notice_lines(res)))
        self.run_case("desk-trial", body, trial=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
