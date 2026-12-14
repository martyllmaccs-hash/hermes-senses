"""Hermes Senses for Desktop (experimental): the open Hermes Desktop conversation can listen to (and, once
promoted, watch) a recording the user attached, when the user asks, in that message or later.

Registers one static tool, ``senses_desktop_video_read`` (toolset ``senses_desktop``): the internal receipt bridge of
the native video loop, registered at load and never changed during a turn; calling it directly reads nothing. No slash
commands, no system-prompt section. Registers one ``llm_execution`` middleware and the hooks ``pre_llm_call``,
``on_session_end``, ``transform_llm_output`` and ``transform_api_error_classification``. Inert in ordinary chat.
See docs/DESKTOP.md.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from . import native, runtime, store

__all__ = ["register"]
VERSION = "0.3.0"


def _mark_loaded() -> None:
    """Write ``<home>/senses_desktop/loaded.json`` (pid, time, version) so the operator helper can verify which
    process loaded the plugin. Never raises; sends nothing."""
    try:
        from pathlib import Path

        from hermes_constants import get_hermes_home
        root = Path(get_hermes_home()) / store.DIRNAME
        store._private_dir(root, True)
        store.write_private(root / store.LOADED, json.dumps(
            {"pid": os.getpid(), "at": round(time.time(), 3), "version": VERSION}).encode("ascii"))
    except Exception:
        pass


def register(ctx: Any) -> None:
    # The native video loop's receipt bridge: a static tool registered once at load (never added or removed during
    # a turn). Its handler returns text receipts only; see native.py.
    ctx.register_tool(native.BRIDGE_TOOL, native.TOOLSET, native.SCHEMA, native.bridge_tool,
                      description=native.SCHEMA["description"], emoji="🎞")
    ctx.register_middleware("llm_execution", runtime.llm_execution)
    ctx.register_hook("pre_llm_call", runtime.on_pre_llm_call)
    ctx.register_hook("on_session_end", runtime.on_session_end)
    ctx.register_hook("transform_llm_output", runtime.on_transform_llm_output)
    ctx.register_hook("transform_api_error_classification", runtime.classify_hook)
    _mark_loaded()
