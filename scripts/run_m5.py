r"""Unattended M5 run (owner, 7 Dec 2026). Safe to stop at any time and start again: every network
response is cached, the cache-only steps are redone (minutes), and the collector resumes where it was.

Start or resume (PowerShell, from the project folder):
    Start-Process -FilePath .venv\Scripts\python.exe -ArgumentList scripts\run_m5.py -WindowStyle Hidden

Steps (log: data/rows/run_m5.log):
  1. cache only : re-label the pilot pages with rules A-C        -> wayback_pilot_v2.jsonl / _report.json
  2. cache only : wayback_synth rows from train-role new pages    -> wayback_synth.jsonl / _report.json
  3. cache only : M5 tables (before/after etc.)                   -> m5_report.md
  4. cache only : compact review, 12 real + 6 synth rows          -> review_m5.md
  5. plan for collection run 2                                    -> wayback_run2_plan.json
  6. NETWORK    : collection run 2 (progress every 50 requests in wayback_run2.log), with
                  scripts/watch_wayback.py watching it: when the collector exits for any reason, the watcher
                  labels from the cache, writes wayback_run2_report.json, review_run2.md, m5_report.md, pytest.
A lock file stops two copies running at once.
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

PY = sys.executable
ROWS = ROOT / "data" / "rows"
LOG = ROWS / "run_m5.log"
LOCK = ROWS / "run_m5.lock"
PLAN = ROWS / "wayback_run2_plan.json"
COLLECT_PID = ROWS / "wayback_run2_collect.pid"
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}
DETACHED = 0x00000008 | 0x00000200          # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP (Windows)


def say(msg: str) -> None:
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")


def alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def step(name: str, args: list[str]) -> int:
    say(f"step {name}: start")
    with LOG.open("a", encoding="utf-8") as f:
        code = subprocess.run([PY, *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=ENV).returncode
    say(f"step {name}: exit {code}")
    return code


def make_plan() -> dict:
    """Run-2 order (owner): test-role domains first. 40 URLs for test domains that produced rows or now label
    under rule C (listing from the cache); then the 15 new candidate test domains (ONE probe query each);
    then pilot domains whose listing failed (rule D: one retry, per-year queries; 40 URLs if test-role,
    15 if train-role). Domains whose pattern matched nothing in the pilot are left out."""
    cfg = json.loads((ROOT / "configs" / "wayback_domains.json").read_text(encoding="utf-8"))
    rep = json.loads((ROWS / "wayback_pilot_v2_report.json").read_text(encoding="utf-8"))
    per_dom, per_field = rep["per_domain"], rep["per_field"]

    def productive(dom):
        return any(k.split("/")[0] == dom and (v.get("rows", 0) or v.get("rule_h1", 0)) for k, v in per_field.items())

    pilot = [d for d in cfg["domains"] if not d.get("added")]
    plan = [{"domain": d["domain"], "urls": 40, "listing": "full", "why": "test domain with rows or rule-C labels"}
            for d in pilot if d["role"] == "real_test" and productive(d["domain"])]
    plan += [{"domain": d["domain"], "urls": 40, "listing": "probe", "why": "new candidate test domain"}
             for d in cfg["domains"] if d.get("added") == "run2"]
    failed = [d for d in pilot if per_dom.get(d["domain"], {}).get("cdx_failed_old_listing")]
    plan += [{"domain": d["domain"], "urls": 40 if d["role"] == "real_test" else 15, "listing": "per_year",
              "why": "pilot listing failed (rule D retry)"}
             for d in sorted(failed, key=lambda d: d["role"] != "real_test")]
    return {"made": f"{datetime.now():%Y-%m-%d %H:%M}", "domains": plan}


def wait_for(pid: int) -> None:
    import time
    while alive(pid):
        time.sleep(60)


def main() -> int:
    utf8_stdout()
    if LOCK.exists():
        try:
            pid = int(LOCK.read_text().split()[0])
        except ValueError:
            pid = 0
        if pid and alive(pid):
            print(f"run_m5 is already running (pid {pid}); not starting a second copy")
            return 1
    LOCK.write_text(f"{os.getpid()}\n")
    try:
        say(f"run_m5 started (pid {os.getpid()})")
        step("1 relabel pilot (cache only)", ["scripts/collect_wayback.py", "--offline", "--name", "wayback_pilot_v2"])
        step("2 wayback_synth (cache only)", ["scripts/synth_wayback.py",
                                              "--labels", "data/rows/wayback_pilot_v2_labels.jsonl"])
        step("3 M5 tables", ["scripts/m5_tables.py"])
        step("4 review", ["scripts/review_rows.py", "--real", "data/rows/wayback_pilot_v2.jsonl", "--n-real", "12",
                          "--synth", "data/rows/wayback_synth.jsonl", "--n-synth", "6",
                          "--out", "data/rows/review_m5.md"])
        plan = make_plan()
        PLAN.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        say(f"step 5 plan: {len(plan['domains'])} domains -> {PLAN.name}")
        if COLLECT_PID.exists():
            old_pid = int(COLLECT_PID.read_text().split()[0] or 0)
            if old_pid and alive(old_pid):
                say(f"step 6: a collector from an earlier start is still running (pid {old_pid}); waiting for it "
                    "instead of starting a second one (its watcher will label and report)")
                wait_for(old_pid)
                return 0
        say("step 6 collection run 2: start (network)")
        log2 = ROWS / "wayback_run2.log"
        with (ROWS / "wayback_run2_collect.out").open("a", encoding="utf-8") as out:
            proc = subprocess.Popen([PY, "scripts/collect_wayback.py", "--plan", str(PLAN), "--sample", "spread",
                                     "--cap-per-field", "12", "--name", "wayback_run2_collect", "--log", str(log2)],
                                    cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, env=ENV)
            COLLECT_PID.write_text(str(proc.pid))
            say(f"collector pid {proc.pid}; starting watcher")
            subprocess.Popen([PY, "scripts/watch_wayback.py", "--pid", str(proc.pid)], cwd=ROOT, env=ENV,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=DETACHED)
            code = proc.wait()
        say(f"step 6 collection run 2: exit {code} (the watcher now labels and reports)")
        return 0
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
