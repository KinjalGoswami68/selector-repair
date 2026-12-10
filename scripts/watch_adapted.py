r"""Watch the full Adaptive Data run; when it finishes, download, gate twice and write the report. Unattended.

    Start / restart (PowerShell, from the project folder):
    Start-Process -FilePath .venv\Scripts\python.exe -ArgumentList scripts\watch_adapted.py -WindowStyle Hidden

Every 5 minutes it reads the run's status (read-only; this script never calls adapt, upload or AutoScientist, so it
cannot spend credits). When the status is succeeded (or failed: the partial download is gated and the report
says FAILED), it does, by itself:
  1. download as jsonl  -> data/rows/train_export_v1_adapted.jsonl
  2. gate mode "ours"   -> data/rows/train_adapted_v1.jsonl   (THE training file: Adaption's prompt, OUR gold)
  3. gate mode "theirs" -> data/rows/train_export_v1_theirs*  (Adaption's own answers, statistics only)
  4. scripts/adapted_stats.py -> data/rows/adapted_v1_report.md (owner's step-6 report)
Log: data/rows/adapted_v1_watch.log. A lock file stops two watchers; a finished report stops a rerun.
The run id comes from data/rows/adaption_state_full.json (written by scripts/adaption_run.py --job full run).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from drift.console import utf8_stdout  # noqa: E402

ROWS = ROOT / "data" / "rows"
STATE = ROWS / "adaption_state_full.json"
DOWNLOAD = ROWS / "train_export_v1_adapted.jsonl"
TRAIN = ROWS / "train_adapted_v1.jsonl"
REPORT = ROWS / "adapted_v1_report.md"
LOG = ROWS / "adapted_v1_watch.log"
LOCK = ROWS / "adapted_v1_watch.lock"
STATUS = ROWS / "train_export_v1_adapted.status"    # run status at download time (succeeded / failed)
PY = sys.executable
EVERY = 300                      # seconds
MAX_HOURS = 24
SFT_MIN_ROWS = 1000              # AutoScientist docs: SFT minimum


def pid_alive(pid: str) -> bool:
    """Windows-safe liveness check (os.kill(pid, 0) would TERMINATE the process on Windows)."""
    if not pid.isdigit():
        return False
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return pid in out.split()


def say(msg: str) -> None:
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")
    print(msg, flush=True)


def step(args: list[str], name: str) -> str:
    say(f"step {name}: {' '.join(Path(a).name if os.sep in a else a for a in args)}")
    p = subprocess.run([PY, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    say(f"step {name}: exit {p.returncode}")
    if p.returncode != 0:
        say(p.stderr[-3000:])
        raise SystemExit(f"{name} failed")
    return p.stdout


def wait_for_run(state: dict) -> str:
    import adaption_run as a
    c = a.client()
    ds = state.get("run_dataset_id") or state["dataset_id"]
    deadline = time.time() + MAX_HOURS * 3600
    last = None
    while time.time() < deadline:
        try:
            st = a.dump(c.datasets.get_status(ds))
        except Exception as exc:                      # network blips: log and keep waiting
            say(f"status check failed ({type(exc).__name__}: {str(exc)[:200]}); retry in {EVERY}s")
            time.sleep(EVERY)
            continue
        line = f"status {st['status']} progress {st.get('progress')}"
        if line != last:
            say(line)
            last = line
        if st["status"] in ("succeeded", "failed"):
            for attempt in range(3):
                try:
                    DOWNLOAD.write_bytes(c.datasets.download(ds, file_format="jsonl").read())
                    break
                except Exception as exc:
                    say(f"download failed ({type(exc).__name__}); retry in 60s")
                    time.sleep(60)
            else:
                raise SystemExit("download failed 3 times")
            say(f"downloaded {DOWNLOAD.name} ({DOWNLOAD.stat().st_size} bytes)")
            return st["status"]
        time.sleep(EVERY)
    raise SystemExit(f"run not finished after {MAX_HOURS} h")


def write_report(status: str, stats_out: str, credits: dict) -> None:
    ours = json.loads((ROWS / "train_adapted_v1_report.json").read_text(encoding="utf-8"))
    train = [json.loads(x) for x in TRAIN.read_text(encoding="utf-8").splitlines() if x.strip()]
    nums = json.loads(stats_out.strip().splitlines()[-1])
    a, b = nums["a"], nums["b"]
    cases = Counter(r["case_type"] for r in train)
    src = Counter(r["source"] for r in train)

    def p(n, d):
        return f"{n}/{d} ({100 * n / d:.1f}%)" if d else f"{n}/0"

    lines = [
        "# Adaptive Data full run: gated training file (train_adapted_v1)",
        "",
        f"Written by scripts/watch_adapted.py on {datetime.now():%Y-%m-%d %H:%M}. Run status: **{status}**"
        + (" (PARTIAL: only rows processed before the failure)" if status != "succeeded" else "") + ".",
        "",
        "## (a) Training file, mode \"ours\" (Adaption's prompt, OUR gold)",
        "",
        f"- returned rows: {ours['returned_rows']}; **kept {ours['kept']}**; rejected {ours['rejected']}",
        *[f"  - {k}: {v}" for k, v in ours["rejected_by_reason"].items()],
        f"- case mix of the kept rows: " + ", ".join(f"{k} {v} ({100 * v / len(train):.1f}%)"
                                                  for k, v in sorted(cases.items())),
        f"- sources: " + ", ".join(f"{k} {v}" for k, v in sorted(src.items())),
        f"- AutoScientist SFT minimum {SFT_MIN_ROWS} rows: "
        + ("met" if len(train) >= SFT_MIN_ROWS else f"**NOT met** ({len(train)} rows)"),
        f"- prompts actually reworded: {p(a['reworded'], ours['returned_rows'])}"
        f" (kept and reworded: {ours.get('prompts_reworded_kept')})",
        "",
        "## (b) Adaption's own answers, normal gate (statistics only)",
        "",
        f"- selectors changed on repaired rows: {p(b['changed'], b['repaired_rows'])}",
        f"- rejected: {p(b['rejected'], b['rows'])}",
        f"- invented selectors on gone rows: {p(b['invented_on_gone'], b['gone_rows'])}",
        f"- sibling check failed: {p(b['sibling_failed'], b['repaired_rows'])} of repaired rows "
        f"({p(b['sibling_failed'], b['changed'])} of changed selectors; counted only after check_gold passed)",
        f"- median selector length: ours {b['median_len_ours']}, theirs {b['median_len_theirs']}",
        "",
        "## Credits",
        "",
        f"- estimate before the run: {credits.get('estimate')} credits (reserved when the run started).",
        "- actual charge: NOT available through the API (no credit-history endpoint); read the balance in the web app.",
        "",
        "## Full statistics output (with 3 reworded instruction examples)",
        "",
        "```",
        stats_out.strip(),
        "```",
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    say(f"wrote {REPORT.name}")


def main() -> int:
    utf8_stdout()
    if REPORT.exists():
        say(f"{REPORT.name} already exists: nothing to do (delete it to redo the gating)")
        return 0
    if LOCK.exists():
        pid = LOCK.read_text().strip()
        if pid_alive(pid):
            say(f"another watcher is running (pid {pid}); exiting")
            return 0
        say(f"stale lock (pid {pid} not running) removed")
    LOCK.write_text(str(os.getpid()))
    try:
        state = json.loads(STATE.read_text(encoding="utf-8"))
        say(f"watching run {state.get('run_id')} (dataset {state.get('run_dataset_id')})")
        if DOWNLOAD.exists() and STATUS.exists():         # a restart after the download: reuse it
            status = STATUS.read_text().strip()
            say(f"using {DOWNLOAD.name} (run status {status})")
        else:
            status = wait_for_run(state)
            STATUS.write_text(status)
        step(["scripts/gate_adapted.py", "--adapted", str(DOWNLOAD), "--mode", "ours",
              "--name", "train_adapted_v1", "--out", str(TRAIN)], "gate ours")
        step(["scripts/gate_adapted.py", "--adapted", str(DOWNLOAD), "--mode", "theirs",
              "--name", "train_export_v1_theirs"], "gate theirs")
        stats = step(["scripts/adapted_stats.py", "--ours", str(ROWS / "train_adapted_v1_report.json"),
                      "--theirs", str(ROWS / "train_export_v1_theirs_report.json"), "--adapted", str(DOWNLOAD)],
                     "stats")
        est = [e["data"] for e in state.get("log", []) if e["step"] == "adapt"]
        write_report(status, stats, {"estimate": est[-1].get("estimated_credits_consumed") if est else None})
        say("done")
    finally:
        LOCK.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
