r"""Watch the AutoScientist training run; when it finishes, download the adapter, check it, write the report.

    Start / restart (PowerShell, from the project folder):
    Start-Process -FilePath .venv\Scripts\python.exe -ArgumentList scripts\watch_train.py -WindowStyle Hidden

Every 5 minutes it reads the run (autoscientist.get; read-only, this script never creates or cancels a run and
never pushes to Kaggle). Network errors or hung calls are retried every 60 s, forever (scripts/watch_common.py);
an hourly "still waiting" line shows it is alive. When the run has succeeded and its artifact is downloadable
(or it failed / was cancelled), it does by itself:
  1. download the adapter tar -> data/models/train_v1/<run id>.tgz (retried forever);
  2. scripts/kaggle_eval_adapter.py --tar <it> --dry-run (checks the two files, LoRA, base model; packages
     data/kaggle/adapter/ and writes the notebook; pushes NOTHING);
  3. data/rows/train_v1_report.md: status, iterations, best win rate vs target, the chosen hyperparameters
     ("recipe"), timings, the dry-run result.
Log: data/rows/train_v1_watch.log. The run id comes from data/rows/adaption_state_train.json.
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
sys.path.insert(0, str(ROOT / "scripts"))

from drift.console import utf8_stdout  # noqa: E402
from watch_common import Log, poll, retry_forever, take_lock  # noqa: E402

ROWS = ROOT / "data" / "rows"
STATE = ROWS / "adaption_state_train.json"
MODELS = ROOT / "data" / "models" / "train_v1"
REPORT = ROWS / "train_v1_report.md"
LOG = ROWS / "train_v1_watch.log"
LOCK = ROWS / "train_v1_watch.lock"
EVERY = 300
say = Log(LOG)


def finished(run: dict) -> bool:
    return run["status"] in ("failed", "cancelled") or (run["status"] == "succeeded" and run.get("download_available"))


def describe(run: dict) -> str:
    return (f"status {run['status']} iterations {run.get('iterations_completed')}/{run.get('max_iterations')} "
            f"best_win_rate {run.get('best_win_rate')} target {run.get('target_win_rate')} "
            f"download_available {run.get('download_available')}")


def write_report(run: dict, state: dict, tar: Path | None, dry: tuple[int, str] | None) -> None:
    hp = run.get("best_hyperparams") or {}
    started = state.get("train_started_local")
    lines = [
        "# AutoScientist training run train_v1",
        "",
        f"Written by scripts/watch_train.py on {datetime.now():%Y-%m-%d %H:%M}.",
        "",
        f"- run id: `{run['id']}`; dataset `{run.get('dataset_id')}` (selector-repair-train-v1, raw, 1,361 rows)",
        f"- model: {run.get('model')}; training method: {run.get('training_method')}",
        f"- status: **{run['status']}**" + (f"; error: {run.get('error')}" if run.get("error") else ""),
        f"- started (local): {started}; created_at (API, UTC): {run.get('created_at')}; "
        f"completed_at (UTC): {run.get('completed_at')}",
        f"- iterations completed: {run.get('iterations_completed')} of max {run.get('max_iterations')}",
        f"- best win rate: {run.get('best_win_rate')} (target {run.get('target_win_rate')}). The API gives only the "
        "best win rate, not one per iteration; per-iteration numbers, if any, are in the web app.",
        "- win rate = AutoScientist's own comparison of base vs trained model on evals it derives from the dataset "
        "(its judge is not documented). It is NOT our metric: our locked metrics come from evaluate.py on "
        "test_real_v1 / test_swde_v1.",
        "",
        "## Chosen recipe (best_hyperparams, the ones the downloadable adapter was trained with)",
        "",
        "| hyperparameter | value |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in hp.items() if v is not None],
        "",
        "## Adapter",
        "",
    ]
    if tar is None:
        lines.append("- no adapter downloaded (the run did not succeed).")
    else:
        lines.append(f"- downloaded: `{tar.relative_to(ROOT)}` ({tar.stat().st_size:,} bytes)")
        code, out = dry
        lines += [f"- `kaggle_eval_adapter.py --dry-run`: exit {code} ({'OK' if code == 0 else 'FAILED'}); "
                  "nothing was pushed to Kaggle.", "", "```", out.strip()[-3000:], "```"]
    lines += ["", "## Full run record (API)", "", "```json", json.dumps(run, indent=1, ensure_ascii=False), "```", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    say(f"wrote {REPORT.name}")


def main() -> int:
    utf8_stdout()
    if REPORT.exists():
        say(f"{REPORT.name} already exists: nothing to do (delete it to redo)")
        return 0
    if not take_lock(LOCK, say):
        return 0
    try:
        import adaption_run as a
        state = json.loads(STATE.read_text(encoding="utf-8"))
        rid = state["experiment_id"]
        say(f"watching AutoScientist run {rid}")
        c = a.client()
        run = poll(lambda: a.dump(c.autoscientist.get(rid)), describe, finished, say, every=EVERY)
        tar, dry = None, None
        if run["status"] == "succeeded":
            MODELS.mkdir(parents=True, exist_ok=True)
            tar = MODELS / f"{rid}.tgz"
            data = retry_forever(lambda: c.autoscientist.download(rid, timeout=1800).read(), say, "download",
                                 deadline=3600)
            tar.write_bytes(data)
            say(f"downloaded {tar.name} ({len(data):,} bytes)")
            p = subprocess.run([sys.executable, str(ROOT / "scripts" / "kaggle_eval_adapter.py"), "--tar", str(tar),
                                "--dry-run"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                               errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            dry = (p.returncode, p.stdout + p.stderr)
            say(f"dry run exit {p.returncode}")
        write_report(run, state, tar, dry)
        say("done")
    finally:
        LOCK.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
