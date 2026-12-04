#!/usr/bin/env bash
set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

make_command="${MAKE:-make}"
if ! command -v "$make_command" >/dev/null 2>&1; then
    if command -v mingw32-make >/dev/null 2>&1; then
        make_command="mingw32-make"
    else
        echo "GNU Make is required (make or mingw32-make)." >&2
        exit 1
    fi
fi

python - <<'PY'
from pathlib import Path
import re
import subprocess

required = (
    "AGENTS.md",
    "README.md",
    "SUBMISSION.md",
    "Dockerfile",
    "Makefile",
    "requirements.txt",
    "pyproject.toml",
    "src/models.py",
    "src/policy/policy_v1.yaml",
    "tests",
    "docs/INVARIANTS.md",
    "docs/DEFENSE.md",
    "docs/PERF.md",
    "docs/ai_audit_notes.md",
)
missing = [path for path in required if not Path(path).exists()]
if missing:
    raise SystemExit(f"Missing required paths: {', '.join(missing)}")

requirements = Path("requirements.txt").read_text(encoding="utf-8").splitlines()
pin_pattern = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*==[A-Za-z0-9_.+-]+$")
unpinned = [
    f"{number}: {line}"
    for number, line in enumerate(requirements, start=1)
    if line.strip() and not line.lstrip().startswith("#") and not pin_pattern.fullmatch(line.strip())
]
if unpinned:
    raise SystemExit("Unpinned requirements:\n" + "\n".join(unpinned))

dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
if not re.search(r"^FROM\s+\S+@sha256:[0-9a-f]{64}\s*$", dockerfile, re.MULTILINE):
    raise SystemExit("Dockerfile base image must be pinned by a SHA-256 digest")

word_count = len(Path("SUBMISSION.md").read_text(encoding="utf-8").split())
if word_count > 800:
    raise SystemExit(f"SUBMISSION.md has {word_count} words; maximum is 800")

status = subprocess.check_output(
    ["git", "status", "--porcelain", "--untracked-files=normal"], text=True
)
if status.strip():
    raise SystemExit("Git worktree is not clean:\n" + status)

print(f"Static preflight checks passed; submission word count: {word_count}")
PY

"$make_command" lint
"$make_command" test

VG_MAKE_COMMAND="$make_command" python - <<'PY'
import os
import subprocess
import time

started = time.monotonic()
subprocess.run([os.environ["VG_MAKE_COMMAND"], "run"], check=True)
elapsed = time.monotonic() - started
print(f"make run elapsed: {elapsed:.2f} seconds")
if elapsed >= 180:
    raise SystemExit("make run exceeded the 180-second limit")
PY

git rev-parse HEAD
