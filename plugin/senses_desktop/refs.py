"""Which media files did the user explicitly reference in THIS Desktop message?

What the plugin receives (installed Hermes, pinned by tests/seam/test_desktop_seams.py):

* Desktop's attach (``file.attach``) stages a file from outside the workspace into ``<profile home>/attachments/``
  (a workspace file is referenced in place) and the composer inserts ``@file:<path>``, quoted with backticks or
  quotes when the path has spaces or brackets.
* ``_prepare_turn_input`` expands refs with ``preprocess_context_references(prompt, cwd=cwd, allowed_root=cwd)``.
  The tokens stay where the user typed them; Hermes appends ``\\n\\n--- Context Warnings ---\\n`` (refused refs) and
  ``\\n\\n--- Attached Context ---\\n\\n`` with one block per accepted ref. For a binary file the block is one line:
  ``📎 <raw ref> (<mime>, <size>) — binary file, … It is available on disk at `<resolved path>`. …``. The block
  exists only if Hermes' own guards passed (workspace root or a Hermes-staged dir, credential deny-list).
* ``pre_llm_call`` receives that expanded text as ``user_message``.

Rules here (fail closed):

* Only the TYPED portion counts: the text before the first Hermes separator. A separator typed by the user only
  shrinks what counts. Refs on quoted lines (``>``) or inside code fences do not count; text the user pasted as a
  composer paste is expanded inside the Attached Context block, so refs in it never count.
* A typed ref needs Hermes' block for exactly that raw ref (else Hermes refused it: no path). The block's resolved
  path must agree with what was typed: equal to the typed absolute path, or ending with the typed relative path
  (no ``..``). So a forged block cannot redirect a ref elsewhere.
* The path must be absolute, already resolved, a regular non-symlink file, not on Hermes' credential deny-list, and
  inside a PROPER ROOT, checked independently of any block text: Desktop's own staging ``<home>/attachments/`` or
  THIS session's workspace (the ``cwd`` Desktop registered for the turn's task key with ``cwd_source == "session"``,
  read with ``tools.terminal_tool.resolve_task_overrides``). Never caches, state, other plugins' files, the rest of
  the home, or anything else on disk. This matters because block text is not proof: a forged ``📎 … available on
  disk at`` line, typed or pasted inline after a fake separator or carried inside an attached text file, would
  otherwise supply a path for a typed absolute ref that Hermes itself refused (build8 fix, unit-tested).
* Only media file names are considered (by extension); other refs are ignored entirely.
"""

from __future__ import annotations

import os
import re
import stat
from dataclasses import dataclass
from typing import Optional

SEPARATORS = ("\n\n--- Context Warnings ---\n", "\n\n--- Attached Context ---\n\n")
MEDIA_EXTENSIONS = {".aac", ".adts", ".mp3", ".wav", ".wave", ".flac", ".m4a", ".m4b", ".ogg", ".oga", ".opus",
                    ".mp4", ".m4v", ".mov", ".mkv", ".webm"}
_BLOCK_RE = re.compile(r"^📎 (?P<raw>.+?) \((?P<desc>[^()\n]*)\) — .*? It is available on disk at `(?P<path>[^`\n]+)`\.",
                       re.MULTILINE)
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
# Top-level entries of the Hermes home that hold Hermes' own payloads or state (its staged caches from other
# platforms, clipboard images, pastes, browser uploads, sessions, logs, plugins, other profiles, this plugin's
# records). ``attachments/`` (Desktop's own staging of the user's pick) is NOT here. A workspace that lives inside
# the Hermes home (e.g. a Docker install with projects under it) stays usable.
HERMES_INTERNAL = {"cache", "images", "image_cache", "audio_cache", "video_cache", "document_cache",
                   "browser_screenshots", "web_cache", "delegation_cache", "composer-pastes", "uploads", "sessions",
                   "logs", "plugins", "profiles", "skills", "memories", "senses", "senses_desktop", "senses_listen",
                   "checkpoints", "state.db", "auth.json", "config.yaml", ".env"}


@dataclass(frozen=True)
class Ref:
    raw: str
    target: str
    label: str
    path: Optional[str]
    problem: Optional[str]


def typed_portion(message: str) -> str:
    cut = len(message)
    for sep in SEPARATORS:
        idx = message.find(sep)
        if 0 <= idx < cut:
            cut = idx
    return message[:cut]


def _excluded_spans(typed: str) -> list[tuple[int, int]]:
    """Character spans of quoted lines and fenced code in the typed text."""
    spans, pos, fenced, fence_start = [], 0, False, 0
    for line in typed.splitlines(keepends=True):
        end = pos + len(line)
        if _FENCE_RE.match(line):
            if fenced:
                spans.append((fence_start, end))
            else:
                fence_start = pos
            fenced = not fenced
        elif not fenced and line.lstrip().startswith(">"):
            spans.append((pos, end))
        pos = end
    if fenced:
        spans.append((fence_start, len(typed)))
    return spans


def _parse(typed: str):
    from agent.context_references import parse_context_references   # installed, pinned (D2)
    return parse_context_references(typed, plugins=False)


CONFLICT = "\x00conflict"


def _blocks(appended: str) -> dict[str, str]:
    """raw ref -> resolved path from Hermes' block for it. If several blocks for one raw ref disagree (a forged line
    inside pasted text), the ref gets ``CONFLICT`` and no path."""
    found: dict[str, set[str]] = {}
    head = appended.find(SEPARATORS[1])
    if head < 0:
        return {}
    for match in _BLOCK_RE.finditer(appended, head):
        found.setdefault(match.group("raw"), set()).add(match.group("path"))
    return {raw: (next(iter(paths)) if len(paths) == 1 else CONFLICT) for raw, paths in found.items()}


def _deny(path: str) -> Optional[str]:
    try:
        from agent.file_safety import get_read_block_error
        return "it is a protected file" if get_read_block_error(path) is not None else None
    except Exception:
        return "it could not be checked against Hermes' protected-file list"


STAGING = "attachments"


def session_workspace(task_id: str) -> Optional[str]:
    """THIS Desktop session's workspace (resolved), or None when it has none (Desktop's "No workspace" falls back to
    the launch directory, ``cwd_source == "process"``, which is not a workspace the user picked)."""
    if not task_id:
        return None
    try:
        from tools.terminal_tool import resolve_task_overrides      # installed, non-public; pinned by seam D11
        overrides = resolve_task_overrides(task_id) or {}
    except Exception:
        return None
    cwd = overrides.get("cwd")
    if overrides.get("cwd_source") != "session" or not isinstance(cwd, str) or not cwd.strip() or "\0" in cwd:
        return None
    real = os.path.realpath(os.path.expanduser(cwd))
    return real if os.path.isdir(real) and real != "/" else None


def _inside(path: str, root: str) -> bool:
    return path.startswith(root.rstrip(os.sep) + os.sep)


def _outside_roots(path: str, hermes_home: str, workspace: Optional[str]) -> bool:
    roots = [os.path.join(os.path.realpath(hermes_home), STAGING)]
    if workspace:
        roots.append(os.path.realpath(workspace))
    return not any(_inside(path, root) for root in roots)


def _check_path(target: str, path: str, hermes_home: str, workspace: Optional[str] = None) -> Optional[str]:
    if not path.startswith("/") or os.path.realpath(path) != path:
        return "Hermes did not resolve it to a plain local file"
    typed = os.path.expanduser(target)
    if os.path.isabs(typed):
        if os.path.realpath(typed) != path:
            return "the attached path does not match what was typed"
    else:
        rel = os.path.normpath(typed)
        if rel.startswith("..") or "/../" in f"/{rel}/" or not path.endswith("/" + rel):
            return "the attached path does not match what was typed"
    home = os.path.realpath(hermes_home)
    if path == home or path.startswith(home + os.sep):
        first = os.path.relpath(path, home).split(os.sep)[0]
        if first in HERMES_INTERNAL or first.startswith("."):
            return "it is one of Hermes' own internal files"
    if _outside_roots(path, hermes_home, workspace):
        return ("it is outside this conversation's workspace and Desktop's attachments folder; attach it with 📎 "
                "instead")
    try:
        st = os.lstat(path)
    except OSError:
        return "the file is gone"
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return "it is not a regular file"
    return _deny(path)


def explicit_media_refs(message: str, *, hermes_home: str, workspace: Optional[str] = None) -> list[Ref]:
    """Media refs the user typed in this message, in order, each with a verified path or the reason it has none.
    ``workspace``: this session's workspace (``session_workspace``); without it only staged attachments count."""
    if not isinstance(message, str) or "@" not in message:
        return []
    typed = typed_portion(message)
    appended = message[len(typed):]
    excluded = _excluded_spans(typed)
    try:
        parsed = _parse(typed)
    except Exception:
        return []
    blocks = _blocks(appended)
    out: list[Ref] = []
    seen: set[str] = set()
    for ref in parsed:
        if ref.kind != "file" or any(a <= ref.start < b for a, b in excluded):
            continue
        target = str(ref.target or "")
        label = os.path.basename(target.rstrip("/")) or target
        if os.path.splitext(label)[1].lower() not in MEDIA_EXTENSIONS or ref.raw in seen:
            continue
        seen.add(ref.raw)
        path = blocks.get(ref.raw)
        if path is None:
            out.append(Ref(ref.raw, target, label, None, "Hermes did not attach it (see its context warnings)"))
            continue
        if path == CONFLICT:
            out.append(Ref(ref.raw, target, label, None, "the message holds conflicting attachment blocks for it"))
            continue
        problem = _check_path(target, path, hermes_home, workspace)
        out.append(Ref(ref.raw, target, label, None if problem else path, problem))
    return out
