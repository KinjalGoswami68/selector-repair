r"""Watcher for Wayback collection run 2: waits until the collector process has exited (finished, crashed or
killed), then labels everything in the cache WITHOUT network, writes the report, the review and the M5
tables, and runs pytest. Everything is appended to data/rows/wayback_run2.log.

    .venv\Scripts\python scripts\watch_wayback.py --pid <collector pid>
Started by scripts/run_m5.py; safe to start by hand too (with --pid 0 it labels at once).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from drift.console import utf8_stdout  # noqa: E402

PY = sys.executable
LOG = ROOT / "data" / "rows" / "wayback_run2.log"
PLAN = ROOT / "data" / "rows" / "wayback_run2_plan.json"
RUN2_ARGS = ["--plan", str(PLAN), "--sample", "spread", "--cap-per-field", "12"]


def say(msg: str) -> None:
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")


def alive(pid: int) -> bool:
    if pid <= 0:
        return False
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def run(args: list[str]) -> int:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    say("$ " + " ".join(Path(a).name if a.endswith(".py") else a for a in args))
    with LOG.open("a", encoding="utf-8") as f:
        code = subprocess.run([PY, *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    say(f"exit {code}")
    return code


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    args = ap.parse_args()
    say(f"watcher started; waiting for collector pid {args.pid}")
    while alive(args.pid):
        time.sleep(60)
    say("collector has exited; labelling from the cache (no network)")
    run(["scripts/collect_wayback.py", *RUN2_ARGS, "--offline", "--name", "wayback_run2"])
    run(["scripts/review_rows.py", "--real", "data/rows/wayback_run2.jsonl", "--n-real", "12",
         "--out", "data/rows/review_run2.md"])
    run(["scripts/m5_tables.py"])
    run(["-m", "pytest", "-q"])
    say("watcher done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
