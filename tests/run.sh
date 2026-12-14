#!/bin/bash
# Run test modules in a clean, isolated environment. Usage: tests/run.sh [module.py ...]
# Default: every tests/{unit,seam,e2e_fixture}/test_*.py, each in its own process.
set -u
cd "$(dirname "$0")/.." || exit 2
repo=$(pwd)
hermes=${HERMES_SRC:-/opt/hermes}
umask 077
mkdir -p .scratch/tmp || exit 2
# Parallel verifiers must not see each other's inputs in the disk-write test.
run=$(mktemp -d "$repo/.scratch/tmp/suite.XXXXXXXX") || exit 2
mkdir "$run/home" "$run/hermes" "$run/tmp" || exit 2
if [ "$#" -eq 0 ]; then
  set -- tests/unit/test_*.py tests/seam/test_*.py tests/e2e_fixture/test_*.py
fi
rc=0
for mod in "$@"; do
  [ -f "$mod" ] || { printf 'Missing test module: %s\n' "$mod" >&2; exit 2; }
  echo "== $mod"
  timeout 280 env -i \
    HERMES_SRC="$hermes" PATH="$hermes/.venv/bin:/usr/local/bin:/usr/bin:/bin" \
    HOME="$run/home" HERMES_HOME="$run/hermes" TMPDIR="$run/tmp" \
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$repo:$hermes" LANG=C.UTF-8 \
    python3 -B "$mod" || rc=1
done
exit "$rc"
