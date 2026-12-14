#!/usr/bin/env python3
"""Operator helper for Hermes Senses for Desktop (docs/DESKTOP.md). Optional: normal use needs no helper.

    python3 -I -B ops/senses_desktop.py status  --home <hermes home>
    python3 -I -B ops/senses_desktop.py forget  --home <hermes home> (--session <session id> | --all)
    python3 -I -B ops/senses_desktop.py policy  --home <hermes home> [--audio experimental|closed]
                                                                     [--video native|window|closed]
    python3 -I -B ops/senses_desktop.py cleanup --home <hermes home>

``status`` is the health check: which process last loaded the plugin (and whether it still runs), the policy,
whether the old listen trial is still installed/enabled/staged (it must be gone: two Senses plugins never both
send), and each conversation's record (labels, kinds, states, send counts, recent events; text only).
``forget`` deletes conversation records (the user's files are untouched). ``policy`` is the operator switch
(audio defaults to experimental on the exact subscription route; video stays closed until one mode is promoted:
``native`` = the model's own video_read loop, ``window`` = one adaptive frames+audio window; separate opt-ins).
``cleanup`` deletes ``<home>/senses_desktop/`` entirely.

This script makes no network calls, starts no processes and touches nothing outside ``<home>/senses_desktop/``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))
from senses_desktop import store as S  # noqa: E402


def _when(ts: float) -> str:
    return _dt.datetime.fromtimestamp(ts).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def _home(arg: str) -> Path:
    home = Path(os.path.expanduser(arg)).resolve()
    if not home.is_dir():
        raise SystemExit(f"no such Hermes home: {home}")
    return home


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def _trial_state(home: Path) -> list[str]:
    notes = []
    if (home / "plugins" / "senses_listen").exists():
        notes.append("the listen trial is still INSTALLED (<home>/plugins/senses_listen)")
    try:
        text = (home / "config.yaml").read_text(encoding="utf-8")
        if "senses_listen" in text:
            notes.append("config.yaml still mentions senses_listen (check plugins.enabled)")
    except OSError:
        pass
    if (home / "senses_listen" / "grant.json").exists():
        notes.append("a listen-trial grant is still STAGED (revoke it with ops/listen_grant.py revoke)")
    return notes


def cmd_status(args: argparse.Namespace) -> int:
    home = _home(args.home)
    root = home / S.DIRNAME
    print(f"Hermes home: {home}")
    loaded = root / S.LOADED
    if loaded.exists():
        try:
            doc = json.loads(loaded.read_text())
            state = "still running" if _alive(int(doc["pid"])) else "NOT running any more"
            print(f"Plugin last loaded by pid {doc['pid']} at {_when(doc['at'])}, version {doc.get('version')} "
                  f"({state})")
        except Exception:
            print("Plugin load marker is unreadable")
    else:
        print("Plugin load marker: none (the running Hermes has not loaded senses_desktop)")
    print("Policy: " + ", ".join(f"{k} {v}" for k, v in S.load_policy(str(home)).items()))
    trial = _trial_state(home)
    print("Listen trial: " + ("; ".join(trial) + ". Senses for Desktop refuses to send while the trial is "
                              "loaded in the same process." if trial else "not present"))
    try:
        records = S.Store(str(home)).all_records()
    except S.StoreError as exc:
        print(f"Records: unreadable ({exc})")
        return 1
    print(f"Conversations with a record: {len(records)}")
    for conv in records:
        print(f"- session {conv.session_id}{' (PAUSED)' if conv.paused else ''}")
        for item in conv.items:
            print(f"    {item.label}: {item.kind}, {item.duration_s:.1f} s, {item.state}, sent {item.sends}x")
        for event in conv.events[-5:]:
            print(f"    {_when(event['at'])} {event['event']} {event.get('detail', '')}".rstrip())
    return 0


def cmd_forget(args: argparse.Namespace) -> int:
    home = _home(args.home)
    store = S.Store(str(home))
    if args.all:
        n = 0
        for conv in store.all_records():
            n += int(store.forget(conv.session_id))
        print(f"Forgot {n} conversation record(s). Files were not touched.")
        return 0
    print("Forgot it." if store.forget(args.session) else "No record for that session.")
    return 0


def cmd_policy(args: argparse.Namespace) -> int:
    home = _home(args.home)
    if args.audio is None and args.video is None:
        print("Policy: " + ", ".join(f"{k} {v}" for k, v in S.load_policy(str(home)).items()))
        return 0
    try:
        policy = S.save_policy(str(home), audio=args.audio, video=args.video)
    except ValueError as exc:
        raise SystemExit(str(exc))
    print("Policy now: " + ", ".join(f"{k} {v}" for k, v in policy.items()) + " (applies to the next request)")
    return 0


def cmd_cleanup(args: argparse.Namespace) -> int:
    home = _home(args.home)
    root = home / S.DIRNAME
    if root.is_symlink():
        raise SystemExit("refusing: the Senses directory is a symlink")
    if root.exists():
        shutil.rmtree(root)
        print(f"Deleted {root}")
    else:
        print("Nothing to clean up.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="senses_desktop.py", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("status", "forget", "policy", "cleanup"):
        p = sub.add_parser(name)
        p.add_argument("--home", required=True)
        if name == "forget":
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument("--session")
            group.add_argument("--all", action="store_true")
        if name == "policy":
            p.add_argument("--audio", choices=S.POLICY_VALUES["audio"])
            p.add_argument("--video", choices=S.POLICY_VALUES["video"])
    args = parser.parse_args(argv)
    return {"status": cmd_status, "forget": cmd_forget, "policy": cmd_policy, "cleanup": cmd_cleanup}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
