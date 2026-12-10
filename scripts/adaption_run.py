r"""Adaption jobs: upload, estimate, Adaptive Data run, download, raw upload. Credits only as the owner approves.

    .venv\Scripts\python scripts\adaption_run.py --job full info        # read-only: datasets, models
    .venv\Scripts\python scripts\adaption_run.py --job full upload      # the job's file -> new dataset (once)
    .venv\Scripts\python scripts\adaption_run.py --job full estimate    # adapt(estimate=True): price only, no run
    .venv\Scripts\python scripts\adaption_run.py --job full run         # re-estimates; refuses if > the job's cap
    .venv\Scripts\python scripts\adaption_run.py --job raw upload       # raw processing (no adaptation, no run)

Jobs (owner approvals):
  pilot (10 Dec 2026): adaption_pilot_20.jsonl, cap 30 credits, prompt rephrasing OFF.
  full  (10 Dec 2026): train_export_v1.jsonl (1,361 rows), cap 150 credits, prompt rephrasing ON.
  raw   (10 Dec 2026): train_adapted_v1.jsonl uploaded with processing_mode "raw", for AutoScientist. No run.
  train (10 Dec 2026): train_export_v1.jsonl raw as selector-repair-train-v1 (must show 1,361 rows), then
        `train` starts ONE AutoScientist run: Qwen/Qwen3.5-4B, instruction, LoRA, max_iterations 3, default target.
The key is read from .env (ADAPTION_API_KEY) and never printed. State per job (dataset ids, run id, estimates)
goes to data/rows/adaption_state_<job>.json (gitignored), so no upload or run happens twice by accident.
The API has no balance endpoint for tabular datasets (preprocessing-credits answers 400 "only applicable to
document datasets"), so the balance must be read in the web app; credits are tracked from the estimates.
The blueprint is ONE freeform system prompt (brand_controls.blueprint) for generated completions; whether the
prompt rephraser also reads it is not documented. A run may report a NEW dataset id; poll and download that one.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from drift.console import utf8_stdout  # noqa: E402
from drift.net import use_system_certificates  # noqa: E402

ROWS = ROOT / "data" / "rows"
MAPPING = {"prompt": "prompt", "completion": "completion"}
BLUEPRINT = (
    "This is a dataset for repairing broken web-scraper CSS selectors. Follow these rules exactly.\n"
    "1. Never change, reformat, shorten or re-indent the HTML snippet in the prompt; keep it exactly as given.\n"
    "2. The completion must be exactly one JSON object and nothing else, either "
    '{"status": "repaired", "selector": "<css selector>"} or {"status": "gone", "selector": null}. '
    "No prose, no code fences, no explanation, no reasoning.\n"
    "3. Keep the selector in the given completion unless it does not extract the field's value from the snippet; "
    "only then replace it with a CSS selector that does. Keep a gone answer as gone."
)
REWORD_RULE = (
    "\n4. When rewording a prompt, reword only the instruction text. Never change the HTML snippet, the field name, "
    "the old selector or the last known value: copy those exactly, character for character."
)
JOBS = {
    "pilot": {"file": ROWS / "adaption_pilot_20.jsonl", "name": "selector-repair-pilot-20", "cap": 30.0,
              "rephrase": False, "blueprint": BLUEPRINT, "out": ROWS / "adaption_pilot_20_adapted.jsonl"},
    "full": {"file": ROWS / "train_export_v1.jsonl", "name": "selector-repair-train-export-v1", "cap": 150.0,
             "rephrase": True, "blueprint": BLUEPRINT + REWORD_RULE, "out": ROWS / "train_export_v1_adapted.jsonl"},
    "raw": {"file": ROWS / "train_adapted_v1.jsonl", "name": "selector-repair-train-adapted-v1", "cap": 0.0,
            "processing_mode": "raw"},
    # owner, 10 Dec 2026: ONE AutoScientist run on our own verified rows, raw processing (no adaptation)
    "train": {"file": ROWS / "train_export_v1.jsonl", "name": "selector-repair-train-v1", "cap": 0.0,
              "processing_mode": "raw", "expect_rows": 1361,
              "autoscientist": {"model": "Qwen/Qwen3.5-4B", "training_method": "instruction", "max_iterations": 3,
                                "hyperparams": {"training_type": "lora"},
                                # a raw dataset stores the mapped columns as original_prompt / original_completion
                                # (checked 10 Dec 2026: identical to the export; "prompt" was refused with a 400)
                                "column_mapping": {"prompt": "original_prompt",
                                                   "completion": "original_completion"}}},
    # owner, 10 Dec 2026: training data v2 (Visualize gaps), uploaded first; ONE AutoScientist run approved later
    # the same day with the same settings as train_v1
    "train_v2": {"file": ROWS / "train_export_v2.jsonl", "name": "selector-repair-train-v2", "cap": 0.0,
                 "processing_mode": "raw", "expect_rows": 1665,
                 "autoscientist": {"model": "Qwen/Qwen3.5-4B", "training_method": "instruction", "max_iterations": 3,
                                   "hyperparams": {"training_type": "lora"},
                                   "column_mapping": {"prompt": "original_prompt",
                                                      "completion": "original_completion"}}},
    # owner, 10 Dec 2026: run 3 = Qwen/Qwen3.5-9B on the SAME uploaded dataset as train_v2 (no new upload), same
    # settings. list_models (10 Dec): Qwen/Qwen3.5-9B offers sft/dpo, LoRA only.
    "train_9b": {"file": ROWS / "train_export_v2.jsonl", "name": "selector-repair-train-v2-9b", "cap": 0.0,
                 "processing_mode": "raw", "expect_rows": 1665, "dataset_from": "train_v2",
                 "autoscientist": {"model": "Qwen/Qwen3.5-9B", "training_method": "instruction", "max_iterations": 3,
                                   "hyperparams": {"training_type": "lora"},
                                   "column_mapping": {"prompt": "original_prompt",
                                                      "completion": "original_completion"}}},
}


def settings(job: dict) -> dict:
    return dict(column_mapping=MAPPING,
                recipe_specification={"recipes": {"prompt_rephrase": job["rephrase"], "deduplication": False,
                                                  "reasoning_traces": False}},
                brand_controls={"blueprint": job["blueprint"], "length": "minimal"},
                training_type="instruction_dataset")


def client():
    from adaption import Adaption
    from dotenv import dotenv_values
    key = dotenv_values(ROOT / ".env").get("ADAPTION_API_KEY") or os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY missing in .env")
    use_system_certificates()
    return Adaption(api_key=key)


class State:
    def __init__(self, job_name: str):
        self.path = ROWS / f"adaption_state_{job_name}.json"
        self.d = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def log(self, step: str, data) -> None:
        self.d.setdefault("log", []).append({"at": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "step": step, "data": data})
        self.path.write_text(json.dumps(self.d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def dump(obj):
    return obj.model_dump(mode="json") if hasattr(obj, "model_dump") else obj


def cost_of(r: dict):
    return r.get("estimated_credits_consumed", r.get("estimatedCreditsConsumed"))


def cmd_info(c, job, st):
    ds = dump(c.datasets.list())
    for d in ds.get("datasets", []):
        print(f"  {d['dataset_id']}  {d['status']:<15} rows {d['row_count']}  {d['name']}")
    models = dump(c.autoscientist.list_models())
    print("autoscientist models:", ", ".join(m["id"] for m in models["models"]))
    st.log("info", {"datasets": len(ds.get("datasets", [])), "models": [m["id"] for m in models["models"]]})


def cmd_upload(c, job, st):
    if st.d.get("dataset_id"):
        raise SystemExit(f"already uploaded as {st.d['dataset_id']}; not uploading twice")
    kw = {}
    if job.get("processing_mode") == "raw":
        kw = {"processing_mode": "raw", "column_mapping": dict(MAPPING)}
    r = dump(c.datasets.upload_file(job["file"], name=job["name"], **kw))
    st.d["dataset_id"] = r.get("dataset_id") or r.get("id")
    st.log("upload", {"file": job["file"].name, **r, **({"processing_mode": "raw"} if kw else {})})
    print(json.dumps(r, indent=1, ensure_ascii=False))
    if kw:
        status = dump(c.datasets.wait_for_completion(st.d["dataset_id"], timeout=3600))
        st.log("status", status)
        print("status:", json.dumps(status, ensure_ascii=False))
        want = job.get("expect_rows")
        if want is not None and status.get("row_count") != want:
            raise SystemExit(f"dataset shows {status.get('row_count')} rows, expected {want}: stop and check")


def estimate(c, job, st) -> dict:
    r = dump(c.datasets.adapt(st.d["dataset_id"], estimate=True, **settings(job)))
    st.log("estimate", r)
    return r


def cmd_estimate(c, job, st):
    r = estimate(c, job, st)
    print(json.dumps({k: v for k, v in r.items() if k != "blueprint"}, indent=1, ensure_ascii=False))
    print("blueprint saved:", r.get("blueprint") == job["blueprint"])
    print(f"cap {job['cap']} ->", "OK" if cost_of(r) is not None and cost_of(r) <= job["cap"] else "OVER CAP / unknown")


def cmd_run(c, job, st):
    if st.d.get("run_id"):
        print("run already started:", st.d["run_id"], "(waiting / downloading only)")
    else:
        r = estimate(c, job, st)
        cost = cost_of(r)
        if cost is None or cost > job["cap"]:
            raise SystemExit(f"estimate {cost} credits > cap {job['cap']}: NOT running")
        run = dump(c.datasets.adapt(st.d["dataset_id"], job_specification={"idempotency_key": f"{job['name']}-run-1"},
                                    **settings(job)))
        st.d["run_id"] = run.get("run_id")
        st.d["run_dataset_id"] = run.get("dataset_id") or st.d["dataset_id"]
        st.log("adapt", run)
        print(json.dumps({k: v for k, v in run.items() if k != "blueprint"}, indent=1, ensure_ascii=False))
    ds = st.d.get("run_dataset_id", st.d["dataset_id"])
    status = dump(c.datasets.wait_for_completion(ds, timeout=6 * 3600))
    st.log("status", status)
    print("status:", json.dumps(status, ensure_ascii=False)[:1500])
    job["out"].write_bytes(c.datasets.download(ds, file_format="jsonl").read())
    st.log("download", {"file": job["out"].name, "bytes": job["out"].stat().st_size})
    print(f"downloaded {job['out']} ({job['out'].stat().st_size} bytes)")


def cmd_train(c, job, st):
    """Start ONE AutoScientist run (owner approval per run). Refuses if this job already started one."""
    if st.d.get("experiment_id"):
        raise SystemExit(f"AutoScientist already started for this job: {st.d['experiment_id']}; not starting another")
    status = dump(c.datasets.get_status(st.d["dataset_id"]))
    if status.get("status") != "succeeded":
        raise SystemExit(f"dataset not ready: {status}")
    spec = job["autoscientist"]
    run = dump(c.autoscientist.create(dataset_id=st.d["dataset_id"], idempotency_key=f"{job['name']}-train-2",
                                      **spec))
    st.d["experiment_id"] = run["id"]
    st.d["train_started_local"] = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
    st.log("autoscientist_create", {"request": spec, "response": run})
    print(json.dumps(run, indent=1, ensure_ascii=False))


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=sorted(JOBS), required=True)
    ap.add_argument("cmd", choices=("info", "upload", "estimate", "run", "train"))
    args = ap.parse_args()
    job, st = JOBS[args.job], State(args.job)
    if job.get("dataset_from") and not st.d.get("dataset_id"):
        if args.cmd == "upload":
            raise SystemExit(f"{args.job} reuses the dataset of {job['dataset_from']}: no upload")
        src = State(job["dataset_from"]).d.get("dataset_id")
        if not src:
            raise SystemExit(f"{job['dataset_from']} has no uploaded dataset")
        st.d["dataset_id"] = src
        st.log("dataset_from", {"job": job["dataset_from"], "dataset_id": src})
    if args.cmd == "train" and ("autoscientist" not in job or not st.d.get("dataset_id")):
        raise SystemExit("train: needs a job with an autoscientist spec, uploaded first")
    if args.cmd in ("estimate", "run"):
        if job.get("processing_mode") == "raw":
            raise SystemExit("raw job: upload only, no adaptation run")
        if not st.d.get("dataset_id"):
            raise SystemExit("upload first")
    c = client()
    {"info": cmd_info, "upload": cmd_upload, "estimate": cmd_estimate, "run": cmd_run,
     "train": cmd_train}[args.cmd](c, job, st)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
