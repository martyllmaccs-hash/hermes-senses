"""Per-conversation grant record and the operator policy (``<home>/senses_desktop/``, 0700; files 0600).

What persists, and why: so that a user can attach a file in one message and ask about it later, or revisit it
after the app restarts, the conversation keeps a small record of what the user explicitly attached in it. Only
non-media metadata: label (file name), kind, the local path Hermes staged or the user referenced, the file identity
(device, inode, size, mtime), container, duration, track flags, state (active/stopped), pause flag, send count and
up to 20 short text events. No media bytes, no copies, no history, no model text.

One file per conversation, named by a hash of the session id; the session id is also stored inside and must match,
so a record copied or renamed to another conversation is refused. A corrupt record, a symlinked or foreign-owned
directory, or anything unexpected raises ``StoreError`` (callers fail closed). Writes are atomic (temp + rename)
under a process lock and an ``flock``, so concurrent turns never lose items.

The policy (``policy.json``) is the operator's switch: audio on the exact subscription route defaults to
``experimental`` (installing and enabling the plugin is that authorization); video defaults to ``closed`` until the
separate live gates G3/G4 pass for the mode being opened (``native`` or ``window``, two separate opt-ins). An
unreadable policy closes everything.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import secrets
import stat
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

DIRNAME = "senses_desktop"
CONVERSATIONS = "conversations"
POLICY = "policy.json"
LOADED = "loaded.json"
LOCK = ".lock"
MAX_ITEMS = 8
MAX_EVENTS = 20
MAX_RECORD_BYTES = 256 * 1024
ITEM_FIELDS = ("id", "label", "kind", "path", "identity", "container", "duration_s", "has_audio", "has_video",
               "state", "added_at", "sends")
# Video has two SEPARATE opt-in modes, never substituted for each other: "native" (the model's own video_read loop,
# per-turn handle, model-chosen ranges) and "window" (one adaptive frames+audio window in the turn's message).
# The 0.2.0 value "experimental" selected the window; it now selects nothing (reads as closed, audio unaffected).
POLICY_VALUES = {"audio": ("experimental", "closed"), "video": ("native", "window", "closed")}
LEGACY_VIDEO = "experimental"
DEFAULT_POLICY = {"audio": "experimental", "video": "closed"}
CLOSED_POLICY = {"audio": "closed", "video": "closed"}


class StoreError(Exception):
    pass


def new_item_id() -> str:
    return "m_" + secrets.token_hex(5)


@dataclass
class Item:
    id: str
    label: str
    kind: str                      # "audio" | "video"
    path: str
    identity: list
    container: str
    duration_s: float
    has_audio: bool
    has_video: bool
    state: str = "active"          # "active" | "stopped"
    added_at: float = 0.0
    sends: int = 0


@dataclass
class Conversation:
    session_id: str
    paused: bool = False
    items: list[Item] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)

    def add(self, item: Item) -> Item:
        """Remember an explicitly attached file; the same file (path + identity) attached again is one item,
        reactivated and moved to the end. Oldest items drop first."""
        for old in list(self.items):
            if old.path == item.path and list(old.identity) == list(item.identity):
                self.items.remove(old)
                old.state, old.label = "active", item.label
                item = old
                break
        if not item.added_at:
            item.added_at = round(time.time(), 3)
        self.items.append(item)
        del self.items[:-MAX_ITEMS]
        return item

    def event(self, kind: str, detail: str = "") -> None:
        self.events.append({"at": round(time.time(), 3), "event": str(kind)[:40], "detail": str(detail)[:200]})
        del self.events[:-MAX_EVENTS]

    def stop_all(self) -> None:
        for item in self.items:
            item.state = "stopped"

    def get(self, item_id: str) -> Optional[Item]:
        return next((i for i in self.items if i.id == item_id), None)

    def active(self) -> list[Item]:
        return [i for i in self.items if i.state == "active"]


def record_name(session_id: str) -> str:
    return hashlib.sha256(("senses-desktop:" + session_id).encode("utf-8")).hexdigest()[:40] + ".json"


def _private_dir(path: Path, create: bool) -> bool:
    """True when ``path`` is a real 0700 directory owned by us (created if asked). Raises on anything else."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        if not create:
            return False
        try:
            os.mkdir(path, 0o700)
        except FileExistsError:
            pass
        st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise StoreError("the Senses state directory is not a private directory")
    if stat.S_IMODE(st.st_mode) != 0o700:
        os.chmod(path, 0o700)
    return True


def _read(path: Path) -> Optional[bytes]:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except FileNotFoundError:
        return None
    except OSError:
        raise StoreError("the Senses record could not be read") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_RECORD_BYTES:
            raise StoreError("the Senses record is not a regular small file")
        return os.read(fd, MAX_RECORD_BYTES + 1)
    finally:
        os.close(fd)


def write_private(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


class Store:
    def __init__(self, home: str) -> None:
        self.root = Path(home) / DIRNAME
        self.dir = self.root / CONVERSATIONS

    def _ensure(self, create: bool) -> bool:
        return _private_dir(self.root, create) and _private_dir(self.dir, create)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with _locks_guard:
            lock = _locks.setdefault(str(self.root), threading.Lock())
        with lock:
            self._ensure(True)
            fd = os.open(self.root / LOCK, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            finally:
                os.close(fd)

    def get(self, session_id: str) -> Optional[Conversation]:
        if not session_id or not self._ensure(False):
            return None
        raw = _read(self.dir / record_name(session_id))
        if raw is None:
            return None
        try:
            doc = json.loads(raw)
            if doc.get("v") != 1 or doc.get("session_id") != session_id:
                raise StoreError("the Senses record belongs to another conversation")
            items = [Item(**{k: it[k] for k in ITEM_FIELDS}) for it in doc.get("items") or []]
            events = [e for e in doc.get("events") or [] if isinstance(e, dict)][-MAX_EVENTS:]
            return Conversation(session_id=session_id, paused=bool(doc.get("paused")), items=items[-MAX_ITEMS:],
                                events=events)
        except StoreError:
            raise
        except Exception:
            raise StoreError("the Senses record is damaged") from None

    def update(self, session_id: str, fn: Callable[[Conversation], Any], *,
               existing_only: bool = False) -> Optional[Conversation]:
        """Apply ``fn`` under the lock and write. ``existing_only``: bookkeeping (events, send counts, stop marks)
        must never re-create a record the user or operator forgot meanwhile; then nothing is written (None)."""
        if not session_id:
            raise StoreError("this turn has no conversation id")
        with self._locked():
            conv = self.get(session_id)
            if conv is None:
                if existing_only:
                    return None
                conv = Conversation(session_id=session_id)
            fn(conv)
            doc = {"v": 1, "session_id": session_id, "paused": conv.paused,
                   "items": [asdict(i) for i in conv.items], "events": conv.events}
            write_private(self.dir / record_name(session_id), json.dumps(doc, ensure_ascii=False).encode("utf-8"))
            return conv

    def forget(self, session_id: str) -> bool:
        with self._locked():
            try:
                os.unlink(self.dir / record_name(session_id))
                return True
            except FileNotFoundError:
                return False

    def all_records(self) -> list[Conversation]:
        if not self._ensure(False):
            return []
        out = []
        for path in sorted(self.dir.glob("*.json")):
            try:
                doc = json.loads(_read(path) or b"{}")
                sid = doc.get("session_id")
                if isinstance(sid, str) and path.name == record_name(sid):
                    conv = self.get(sid)
                    if conv is not None:
                        out.append(conv)
            except Exception:
                continue
        return out


def load_policy(home: str) -> dict[str, str]:
    root = Path(home) / DIRNAME
    try:
        if not _private_dir(root, False):
            return dict(DEFAULT_POLICY)
        raw = _read(root / POLICY)
        if raw is None:
            return dict(DEFAULT_POLICY)
        doc = json.loads(raw)
        out = dict(DEFAULT_POLICY)
        for key, allowed in POLICY_VALUES.items():
            if key in doc:
                if key == "video" and doc[key] == LEGACY_VIDEO:
                    out[key] = "closed"
                    continue
                if doc[key] not in allowed:
                    return dict(CLOSED_POLICY)
                out[key] = doc[key]
        return out
    except Exception:
        return dict(CLOSED_POLICY)


def save_policy(home: str, *, audio: Optional[str] = None, video: Optional[str] = None) -> dict[str, str]:
    for key, value in (("audio", audio), ("video", video)):
        if value is not None and value not in POLICY_VALUES[key]:
            raise ValueError(f"{key} must be one of {', '.join(POLICY_VALUES[key])}")
    root = Path(home) / DIRNAME
    _private_dir(root, True)
    current = load_policy(home)
    if audio is not None:
        current["audio"] = audio
    if video is not None:
        current["video"] = video
    write_private(root / POLICY, json.dumps(current).encode("ascii"))
    return current
