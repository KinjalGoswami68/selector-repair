r"""Unattended: extra SWDE train rows, then verifier, export and pytest (owner, 9 Dec 2026).

    Start or resume (PowerShell, from the project folder):
    Start-Process -FilePath .venv\Scripts\python.exe -ArgumentList scripts\run_more.py -WindowStyle Hidden

Steps (each logged to data/rows/more_build.log; final state in data/rows/more_build_status.json):
  1. scripts/build_more_swde.py --total 360   (skipped if swde_more_v1.jsonl + its report already exist)
  2. scripts/verify_rows.py data/rows/swde_more_v1.jsonl
  3. scripts/export_train.py                  (only if step 1 produced the file)
  4. pytest
Steps 2-4 run even if an earlier one reports problems (their exit codes are recorded). A lock file stops a
second copy from running at the same time.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from drift.console import utf8_stdout  # noqa: E402

PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
ROWS = ROOT / "data" / "rows"
LOG = ROWS / "more_build.log"
STATUS = ROWS / "more_build_status.json"
LOCK = ROWS / "more_build.lock"
TOTAL = 360


def say(msg: str) -> None:
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")


def step(name: str, args: list[str]) -> int:
    say(f"--- {name}: {' '.join(args)}")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    with LOG.open("a", encoding="utf-8") as f:
        code = subprocess.run([PY, *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    say(f"--- {name}: exit {code}")
    return code


def main() -> int:
    utf8_stdout()
    if LOCK.exists():
        pid = LOCK.read_text().strip()
        say(f"lock file present (pid {pid}); another copy may be running. Delete {LOCK.name} if not.")
        return 1
    LOCK.write_text(str(os.getpid()))
    status = {"started": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "steps": {}}
    try:
        built = ROWS / "swde_more_v1.jsonl"
        if built.exists() and (ROWS / "swde_more_v1_report.json").exists():
            say("build output exists; skipping step 1")
            status["steps"]["build"] = "skipped (exists)"
        else:
            status["steps"]["build"] = step("build", ["scripts/build_more_swde.py", "--total", str(TOTAL)])
        status["steps"]["verify"] = step("verify", ["scripts/verify_rows.py", str(built)]) if built.exists() else "no file"
        status["steps"]["export"] = step("export", ["scripts/export_train.py"]) if built.exists() else "not run"
        status["steps"]["pytest"] = step("pytest", ["-m", "pytest", "-q"])
    finally:
        status["finished"] = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
        STATUS.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        say(f"done: {status['steps']}")
        LOCK.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
