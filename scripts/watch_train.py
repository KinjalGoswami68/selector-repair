r"""Watch the AutoScientist training run; when it finishes, download the adapter, check it, write the report.

    Start / restart (PowerShell, from the project folder):
    Start-Process -FilePath .venv\Scripts\python.exe -ArgumentList scripts\watch_train.py -WindowStyle Hidden
    Start-Process -FilePath .venv\Scripts\python.exe -ArgumentList "scripts\watch_train.py --job train_v2" -WindowStyle Hidden
    Start-Process -FilePath .venv\Scripts\python.exe -ArgumentList "scripts\watch_train.py --job train_9b" -WindowStyle Hidden

--job train (default): run train_v1, paths *_v1, step 2 is a --dry-run.
--job train_v2 (owner, 10 Dec 2026): run 2 on selector-repair-train-v2; step 2 is the REAL Kaggle eval exactly like v1
(scripts/kaggle_eval_adapter.py --run qwen35_4b_lora_v2: push the adapter to the private dataset, same notebook and
settings, score the four sets, combiner with the cutoff from val), then scripts/metrics_table.py.

Every 5 minutes it reads the run (autoscientist.get; read-only, this script never creates or cancels a run and
never pushes to Kaggle). Network errors or hung calls are retried every 60 s, forever (src/drift/watch.py);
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
from drift.watch import Log, poll, retry_forever, take_lock  # noqa: E402

ROWS = ROOT / "data" / "rows"
JOBS = {"train": {"tag": "v1", "dataset": "selector-repair-train-v1, raw, 1,361 rows", "eval": "dry"},
        "train_v2": {"tag": "v2", "dataset": "selector-repair-train-v2, raw, 1,665 rows", "eval": "kaggle"},
        # owner, 10 Dec 2026: run 3 = Qwen/Qwen3.5-9B on the same dataset; step 2 = scripts/kaggle_eval_9b.py (waits
        # for the 4B beam kernels, then untuned 9B + tuned 9B, normal decoding; stops if 9B does not fit or fails twice)
        "train_9b": {"tag": "9b", "dataset": "selector-repair-train-v2 (same upload as train_v2), raw, 1,665 rows",
                     "eval": "kaggle9b", "run_name": "qwen35_9b_lora_v2"}}
JOB = sys.argv[sys.argv.index("--job") + 1] if "--job" in sys.argv else "train"
CFG = JOBS[JOB]
STATE = ROWS / f"adaption_state_{JOB}.json"
MODELS = ROOT / "data" / "models" / f"train_{CFG['tag']}"
REPORT = ROWS / f"train_{CFG['tag']}_report.md"
LOG = ROWS / f"train_{CFG['tag']}_watch.log"
LOCK = ROWS / f"train_{CFG['tag']}_watch.lock"
RUN_NAME = CFG.get("run_name", f"qwen35_4b_lora_{CFG['tag']}")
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
        f"# AutoScientist training run train_{CFG['tag']}",
        "",
        f"Written by scripts/watch_train.py on {datetime.now():%Y-%m-%d %H:%M}.",
        "",
        f"- run id: `{run['id']}`; dataset `{run.get('dataset_id')}` ({CFG['dataset']})",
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
        what = ("`kaggle_eval_adapter.py --dry-run` (nothing pushed)" if CFG["eval"] == "dry" else
                f"Kaggle eval `kaggle_eval_9b.py --run {RUN_NAME}` (untuned 9B + tuned 9B, metrics_table inside)"
                if CFG["eval"] == "kaggle9b" else
                f"Kaggle eval `kaggle_eval_adapter.py --run {RUN_NAME}` + metrics_table.py")
        lines += [f"- {what}: exit {code} ({'OK' if code == 0 else 'FAILED'})", "", "```", out.strip()[-6000:], "```"]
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
            args = ["--dry-run"] if CFG["eval"] == "dry" else ["--run", RUN_NAME]
            script = "kaggle_eval_9b.py" if CFG["eval"] == "kaggle9b" else "kaggle_eval_adapter.py"
            say(f"step 2: {script} {' '.join(args)} (a Kaggle eval can take hours)")
            p = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--tar", str(tar),
                                *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                               errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            out = p.stdout + p.stderr
            say(f"step 2 exit {p.returncode}")
            if CFG["eval"] == "kaggle9b" and p.returncode == 3:
                say("step 2 STOPPED: 9B does not fit or failed twice (owner: stop and tell me); see the report")
            if CFG["eval"] == "kaggle" and p.returncode == 0:
                t = subprocess.run([sys.executable, str(ROOT / "scripts" / "metrics_table.py")], cwd=ROOT,
                                   capture_output=True, text=True, encoding="utf-8", errors="replace",
                                   env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                out += "\n\n" + t.stdout + t.stderr
                say(f"metrics_table exit {t.returncode} -> data/eval/locked_metrics.md")
                # owner, 10 Dec 2026: when v2's adapter exists, also run the verify-and-pick beam eval for it
                say("step 3: kaggle_beam_eval.py (verify-and-pick, top-4 beams; can take hours)")
                b = subprocess.run([sys.executable, str(ROOT / "scripts" / "kaggle_beam_eval.py"), "--tar", str(tar),
                                    "--run", RUN_NAME, "--no-untuned"], cwd=ROOT, capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                out += f"\n\n## verify-and-pick beam eval: exit {b.returncode}\n" + (b.stdout + b.stderr)[-4000:]
                say(f"step 3 exit {b.returncode}")
            dry = (p.returncode, out)
        write_report(run, state, tar, dry)
        say("done")
    finally:
        LOCK.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
