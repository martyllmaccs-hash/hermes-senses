"""Seam canaries for the Desktop connection (installed Hermes v0.23.3, read-only).

Each test pins one behaviour of the installed source that plugin/senses_desktop relies on. If Hermes changes it,
the canary fails before the plugin silently misbehaves. Behaviour is exercised end to end in
tests/e2e_fixture/test_e2e_desktop*.py; these are the cheap early warnings.
"""

from __future__ import annotations

import inspect
import sys
import unittest

from tests import harness

harness.fresh_home("desk-seams")
harness.ensure_hermes_importable()


class Seams(unittest.TestCase):
    def test_D1_desktop_attach_stages_and_returns_a_file_ref(self):
        from tui_gateway import methods_prompt, prompt_attachments
        src = inspect.getsource(methods_prompt)
        self.assertIn('@method("file.attach")', src)
        self.assertIn('"ref_text": f"@file:{_format_ref_value(ref_path)}"', src)
        stage = inspect.getsource(prompt_attachments._stage_session_file_attachment)
        self.assertIn('_session_home_dir(session, "attachments")', stage)
        self.assertIn("_referenced_in_place", stage, "workspace files are referenced in place")

    def test_D2_expansion_format(self):
        from agent import context_references as cr
        src = inspect.getsource(cr.preprocess_context_references_async)
        self.assertIn('final = f"{final}\\n\\n--- Context Warnings ---\\n"', src)
        self.assertIn('final = f"{final}\\n\\n--- Attached Context ---\\n\\n" + "\\n\\n".join(blocks)', src)
        self.assertIn("result.message = final.strip()", src)
        self.assertIn("The `@file:`/`@folder:` tokens stay where the user typed them", src)
        block = inspect.getsource(cr._on_disk_reference_block)
        self.assertIn('f"📎 {ref.raw} ({descriptor}, {size}) — {reason} "', block)
        self.assertIn('f"It is available on disk at `{_agent_visible_path(path)}`. {guidance}"', block)
        self.assertTrue(callable(cr.parse_context_references))
        self.assertIn("plugins", inspect.signature(cr.parse_context_references).parameters)

    def test_D3_desktop_turn_expands_then_persists_the_expanded_prompt(self):
        from tui_gateway import prompt_turn
        prep = inspect.getsource(prompt_turn._prepare_turn_input)
        self.assertIn("preprocess_context_references(\n            prompt, cwd=cwd, allowed_root=cwd", prep)
        self.assertIn("_prepend_note(run_message, _hud_surface_note(session))", prep)
        inv = inspect.getsource(prompt_turn._invoke_agent)
        self.assertIn('_build_persist_user_message(prompt, images, run_message) if images else prompt)', inv)
        self.assertIn('run_kwargs["task_id"] = session["session_key"]', inv)
        self.assertIn('run_kwargs["persist_user_display_kind"] = display_kind', inv)

    def test_D4_pre_llm_call_gets_the_persisted_message_and_platform(self):
        from agent import turn_context
        src = inspect.getsource(turn_context._collect_pre_llm_call_context)
        self.assertIn('if getattr(agent, "_persist_disabled", False):\n        return ""', src)
        self.assertIn("user_message=original_user_message", src)
        self.assertIn('platform=getattr(agent, "platform", None) or ""', src)
        whole = inspect.getsource(turn_context)
        self.assertIn("original_user_message = persist_user_message if persist_user_message is not None "
                      "else user_message", whole)

    def test_D5_credential_deny_list_is_callable(self):
        from agent.file_safety import get_read_block_error
        self.assertTrue(callable(get_read_block_error))

    def test_D7_next_call_is_single_use(self):
        """Why the Desktop plugin delivers video as one adaptive window instead of a native video_read loop inside
        the middleware: a second next_call raises. If Hermes ever allows it, the native loop becomes possible."""
        from hermes_cli import middleware
        src = inspect.getsource(middleware._run_execution_chain)
        self.assertIn("downstream execution is single-use", src)
        self.assertIn("if next_called:\n                raise RuntimeError(", src)

    def test_D8_profile_scope_binds_hermes_home_per_turn(self):
        """The plugin resolves its records under get_hermes_home() inside the turn: the session's profile home."""
        from tui_gateway import prompt_turn
        prep = inspect.getsource(prompt_turn._prepare_turn_input)
        self.assertIn('scopes.profile = _profile_runtime_scope_tokens(session.get("profile_home"))', prep)

    def test_D9_plugin_tool_registration_and_handler_kwargs(self):
        """The native loop's receipt bridge is an ordinary plugin tool registered at startup; Hermes passes
        ``session_id`` to handlers that declare it (signature-inspected)."""
        from hermes_cli import plugins_context
        sig = inspect.signature(plugins_context.PluginContext.register_tool)
        for name in ("name", "toolset", "schema", "handler", "description", "emoji", "override"):
            self.assertIn(name, sig.parameters)
        from tools import registry
        src = inspect.getsource(registry)
        self.assertIn("signature-inspected", src)
        from hermes_cli import tools_config
        self.assertIn("Plugin toolsets: on by default", inspect.getsource(tools_config._enabled_plugin_toolsets))

    def test_D10_deferred_tool_calls_keep_their_call_id(self):
        """Tool Search may defer plugin tools: Hermes rewrites the call's name/arguments into ``tool_call`` but keeps
        the call object (and so its call_id), which is what the bridge's pairing relies on."""
        from agent import turn_tool_validation as tv
        src = inspect.getsource(tv._route_deferred_call)
        self.assertIn("tc.function.name = TOOL_CALL_NAME", src)
        self.assertNotIn("tc.id =", src)
        self.assertNotIn("call_id =", src)

    def test_D11_session_workspace_is_registered_per_task(self):
        """refs.session_workspace(): Desktop registers THIS session's workspace for the turn's task key before the
        agent runs (``_register_session_cwd``), readable with ``tools.terminal_tool.resolve_task_overrides``."""
        from tui_gateway import prompt_turn, session_workdir
        self.assertIn("_register_session_cwd(session)", inspect.getsource(prompt_turn._prepare_turn_input))
        reg = inspect.getsource(session_workdir._register_session_cwd)
        self.assertIn('overrides = {"cwd": cwd, "cwd_source": cwd_source}', reg)
        self.assertIn('register_task_env_overrides(session["session_key"], overrides)', reg)
        src = inspect.getsource(session_workdir._terminal_task_cwd_with_source)
        self.assertIn('return str(session["cwd"]), "session"', src)
        from tools.terminal_tool import resolve_task_overrides
        self.assertTrue(callable(resolve_task_overrides))

    def test_D6_middleware_call_site_and_streaming_return(self):
        from agent import turn_api_call
        src = inspect.getsource(turn_api_call.perform_api_call)
        self.assertIn("run_llm_execution_middleware(\n            api_kwargs, _perform_api_call", src)
        self.assertIn("preflight_kwargs(", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
