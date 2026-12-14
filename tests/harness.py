"""Isolation harness shared by every test tier.

Each test process must be launched by ``tests/run.sh`` (clean ``env -i``, blank HOME/HERMES_HOME, TMPDIR under
the repo's ``.scratch``, bytecode disabled). Inside the process this module:

* makes a fresh, empty Hermes home under ``$TMPDIR`` per call to :func:`fresh_home`;
* blackholes non-loopback HTTP(S) through a dead local proxy so nothing can reach a vendor;
* copies the project plugin into the home's ``plugins/`` and enables it in that home's ``config.yaml``.

Nothing here touches ``/opt/hermes`` (imported read-only) or any real profile.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PLUGIN_SRC = REPO / "plugin" / "hermes_senses"
PLUGIN_KEY = "senses"
HERMES_ROOT = Path(os.environ.get("HERMES_SRC", "/opt/hermes"))


def assert_isolated() -> None:
    tmp = Path(os.environ.get("TMPDIR", "/nonexistent")).resolve()
    scratch = (REPO / ".scratch").resolve()
    if scratch not in tmp.parents and tmp != scratch:
        raise SystemExit(f"refusing to run: TMPDIR must be under {scratch} (launch via tests/run.sh)")
    for var in ("HOME", "HERMES_HOME"):
        value = Path(os.environ.get(var, "/")).resolve()
        if scratch not in value.parents and value != scratch:
            raise SystemExit(f"refusing to run: {var} must be under {scratch}")
    if not sys.flags.dont_write_bytecode:
        raise SystemExit("refusing to run: bytecode writing must be disabled")


def block_egress() -> None:
    os.environ["HTTP_PROXY"] = os.environ["HTTPS_PROXY"] = "http://127.0.0.1:9"
    os.environ["http_proxy"] = os.environ["https_proxy"] = "http://127.0.0.1:9"
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
    os.environ.pop("OPENAI_API_KEY", None)
    os.environ.pop("OPENAI_LOG", None)


def fresh_home(label: str) -> Path:
    assert_isolated()
    home = Path(tempfile.mkdtemp(prefix=f"{label}-", dir=os.environ["TMPDIR"]))
    os.chmod(home, 0o700)
    os.environ["HERMES_HOME"] = str(home)
    os.environ["HOME"] = str(home)
    block_egress()
    return home


def install_plugin(home: Path, *, extra_config: str = "") -> Path:
    dest = home / "plugins" / PLUGIN_KEY
    shutil.copytree(PLUGIN_SRC, dest, ignore=shutil.ignore_patterns("__pycache__"))
    (home / "config.yaml").write_text(f"plugins:\n  enabled:\n    - {PLUGIN_KEY}\n{extra_config}")
    return dest


def import_plugin_package():
    """Import the project plugin source directly (unit tiers) as package ``hermes_senses``."""
    src = str(PLUGIN_SRC.parent)
    if src not in sys.path:
        sys.path.insert(0, src)
    import hermes_senses  # noqa: F401
    return sys.modules["hermes_senses"]


def ensure_hermes_importable() -> None:
    if str(HERMES_ROOT) not in sys.path:
        sys.path.append(str(HERMES_ROOT))


def tree_contains(root: Path, needle: bytes) -> list[str]:
    """Paths under ``root`` whose bytes contain ``needle`` (leak canary)."""
    hits = []
    for path in root.rglob("*"):
        try:
            if path.is_file() and needle in path.read_bytes():
                hits.append(str(path))
        except OSError:
            continue
    return hits
