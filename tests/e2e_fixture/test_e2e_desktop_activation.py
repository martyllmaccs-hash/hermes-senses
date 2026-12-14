"""Loop E2E (FIXTURE): enabling Senses for Desktop in an ALREADY-RUNNING process, and revoking it.

Hermes' own handler, unmodified: ``hermes_cli.plugins_cmd.dashboard_set_agent_plugin_enabled`` (what Desktop →
Plugins → enable calls) writes config.yaml and runs ``load_and_go_live`` in this process. The Desktop session below
exists BEFORE activation. The plugin has no commands or prompt sections; its one static tool (the native-video
receipt bridge) is DEFERRED by Hermes until a restart, so the model-facing tool list of the open chat does not change
and audio works at once (native video needs the restart; it refuses visibly until then). Hermes' disable is config-only (hooks stay wired until a
restart), so the operator's immediate revocation is the policy (``audio closed``) or forgetting records.
"""

from __future__ import annotations

import contextlib
import io
import unittest

from tests.e2e_fixture import desktop_common as D
from tests.e2e_fixture.test_e2e_desktop import Case


def desktop_loaded() -> bool:
    from hermes_cli.plugins import _delivery_manager
    return any(getattr(cb, "__senses_desktop_middleware__", False)
               for cb in _delivery_manager()._middleware.get("llm_execution", []))


class HotActivation(Case):
    def test_enable_in_running_process_then_revoke_by_policy(self):
        state = {}

        def body(home, desk, srv):
            self.assertFalse(desktop_loaded(), "installed but not enabled: not loaded")
            ref = desk.attach(self.media("mp3", name="a.mp3"))
            r0, b0 = self.turn(f"listen to {ref}")
            from hermes_cli.plugins_cmd import dashboard_set_agent_plugin_enabled
            with contextlib.redirect_stdout(io.StringIO()):
                result = dashboard_set_agent_plugin_enabled(D.DESKTOP_KEY, enabled=True)
            self.assertTrue(result.get("ok"), result)
            self.assertTrue(desktop_loaded(), "loaded into the running process without a restart")
            act = result.get("activation") or {}
            now, deferred = act.get("activated_now") or {}, act.get("deferred") or {}
            hooks = set(now.get("hooks") or ()) | set(now.get("gateway_transforms") or ())
            self.assertTrue({"pre_llm_call", "on_session_end", "transform_llm_output",
                             "transform_api_error_classification"} <= hooks, act)
            self.assertNotIn("gateway_commands", now, "no slash commands")
            self.assertNotIn("tools", now, "the bridge tool never goes live mid-session")
            self.assertEqual(list(deferred.get("tools") or []), ["senses_desktop_video_read"],
                             "the native-video bridge tool waits for a restart (startup only)")
            self.assertNotIn("prompt", deferred, "no system prompt section")
            self.assertTrue((home / "senses_desktop" / "loaded.json").exists(), "health marker written")
            r1, b1 = self.turn(f"listen to {ref} now")
            with contextlib.redirect_stdout(io.StringIO()):
                off = dashboard_set_agent_plugin_enabled(D.DESKTOP_KEY, enabled=False)
            self.assertTrue(off.get("restart_required"), off)
            self.assertTrue(desktop_loaded(), "Hermes disable is config-only: still wired until restart")
            D.plugin_store().save_policy(str(home), audio="closed")
            r2, b2 = self.turn("listen again")
            D.plugin_store().save_policy(str(home), video="native")
            vref = desk.attach(self.media("mp4", name="v.mp4"))
            rv, bv = self.turn(f"watch {vref}")
            state.update(b0=b0, b1=b1, b2=b2, r0=r0, r1=r1, r2=r2, rv=rv, bv=bv)
        self.run_case("desk-hot", body, enable=False)
        self.assertEqual([D.audio_parts(b) for b in state["b0"]], [[]] * len(state["b0"]))
        self.assertEqual(D.notice_lines(state["r0"]), [])
        tools0 = sorted(t.get("name", t.get("type", "")) for t in state["b0"][0].get("tools") or [])
        tools1 = sorted(t.get("name", t.get("type", "")) for t in state["b1"][0].get("tools") or [])
        self.assertEqual(tools0, tools1, "the open chat's tool list did not change")
        self.assertEqual(len(D.audio_parts(state["b1"][0])), 1, "works in the same chat after activation")
        self.assertEqual(D.audio_parts(state["b2"][0]), [], "policy closed: revoked at once")
        for b in state["bv"]:
            self.assertNotIn("input_video_reference", str(b), "native video waits for the restart")
            self.assertNotIn("data:image/", str(b))
        self.assertIn("bridge", " ".join(D.notice_lines(state["rv"])))
        self.assertIn("switched off", " ".join(D.notice_lines(state["r2"])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
