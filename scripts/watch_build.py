r"""Wait for a background build to finish, then run the post-build checks, logging everything.

    .venv\Scripts\python scripts\watch_build.py --name swde_v1 --build-log <path of the build's log>

Done = data/rows/<name>_report.json exists (build_rows.py writes it last). Then: verify_rows.py and
pytest. Output goes to data/rows/full_build.log. Gives up after --hours, or if the build log shows a
Python traceback.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from drift.console import utf8_stdout  # noqa: E402


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="swde_v1")
    ap.add_argument("--build-log", required=True)
    ap.add_argument("--hours", type=float, default=14)
    args = ap.parse_args()
    out = ROOT / "data" / "rows" / "full_build.log"
    report = ROOT / "data" / "rows" / f"{args.name}_report.json"
    py = sys.executable

    def log(msg: str) -> None:
        with out.open("a", encoding="utf-8") as f:
            f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")

    log(f"watching for {report.name}; build log {args.build_log}")
    deadline = time.time() + args.hours * 3600
    while not report.exists():
        bl = Path(args.build_log)
        if bl.exists() and "Traceback (most recent call last)" in bl.read_text(encoding="utf-8", errors="replace"):
            log("BUILD FAILED, traceback in the build log:\n" + bl.read_text(encoding="utf-8", errors="replace")[-3000:])
            return 1
        if time.time() > deadline:
            log("gave up waiting")
            return 1
        time.sleep(60)
    time.sleep(5)
    log("build finished; build log tail:\n" + Path(args.build_log).read_text(encoding="utf-8", errors="replace")[-6000:])
    for cmd in ([py, str(ROOT / "scripts" / "verify_rows.py"), str(ROOT / "data" / "rows" / f"{args.name}.jsonl")],
                [py, "-m", "pytest", "-q"]):
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        log(f"$ {' '.join(cmd[1:])}  (exit {r.returncode})\n{r.stdout}{r.stderr}")
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
