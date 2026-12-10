r"""Adaption pilot (owner, 10 Dec 2026): credits approved for THIS PILOT ONLY, hard cap 30 credits in total.

    .venv\Scripts\python scripts\adaption_pilot.py info       # read-only: datasets, balance (if a dataset exists), models
    .venv\Scripts\python scripts\adaption_pilot.py upload     # data/rows/adaption_pilot_20.jsonl -> new dataset (once)
    .venv\Scripts\python scripts\adaption_pilot.py estimate   # adapt(estimate=True): price only, no run
    .venv\Scripts\python scripts\adaption_pilot.py run        # re-estimates; refuses if > CAP; adapt, wait, download jsonl
    .venv\Scripts\python scripts\adaption_pilot.py balance

The key is read from .env (ADAPTION_API_KEY) and never printed. State (dataset id, run id, estimates, balances)
goes to data/rows/adaption_pilot_state.json (gitignored), so no step is done twice by accident.
The API has no balance endpoint for tabular datasets (preprocessing-credits answers 400 "only applicable to
document datasets"), so the balance must be read in the web app; credits are tracked from the estimates.
Blueprint rules are ONE freeform system prompt (brand_controls.blueprint) that steers generated completions only.
The snippet rule cannot be set as a rule, so prompt rephrasing is turned OFF (prompts come back as sent).
"""

from __future__ import annotations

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
PILOT = ROWS / "adaption_pilot_20.jsonl"
STATE = ROWS / "adaption_pilot_state.json"
OUT = ROWS / "adaption_pilot_20_adapted.jsonl"
CAP = 30.0                                       # credits, whole pilot (owner)
NAME = "selector-repair-pilot-20"
MAPPING = {"prompt": "prompt", "completion": "completion"}
RECIPES = {"recipes": {"prompt_rephrase": False, "deduplication": False, "reasoning_traces": False}}
BLUEPRINT = (
    "This is a dataset for repairing broken web-scraper CSS selectors. Follow these rules exactly.\n"
    "1. Never change, reformat, shorten or re-indent the HTML snippet in the prompt; keep it exactly as given.\n"
    "2. The completion must be exactly one JSON object and nothing else, either "
    '{"status": "repaired", "selector": "<css selector>"} or {"status": "gone", "selector": null}. '
    "No prose, no code fences, no explanation, no reasoning.\n"
    "3. Keep the selector in the given completion unless it does not extract the field's value from the snippet; "
    "only then replace it with a CSS selector that does. Keep a gone answer as gone."
)
SETTINGS = dict(column_mapping=MAPPING, recipe_specification=RECIPES,
                brand_controls={"blueprint": BLUEPRINT, "length": "minimal"},
                training_type="instruction_dataset")


def client():
    from adaption import Adaption
    from dotenv import dotenv_values
    key = dotenv_values(ROOT / ".env").get("ADAPTION_API_KEY") or os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY missing in .env")
    use_system_certificates()
    return Adaption(api_key=key)


def state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def save(st: dict) -> None:
    STATE.write_text(json.dumps(st, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def log(st: dict, step: str, data) -> None:
    st.setdefault("log", []).append({"at": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "step": step, "data": data})
    save(st)


def dump(obj):
    return obj.model_dump(mode="json") if hasattr(obj, "model_dump") else obj


def balance(c, dataset_id: str):
    """Team balance. The API exposes it only for DOCUMENT datasets (preprocessing-credits returns 400 for
    tabular ones, checked 10 Dec 2026), so for this pilot it is usually None: read it in the web app."""
    from adaption import BadRequestError
    try:
        return c.datasets.get_preprocessing_credits(dataset_id).available_credits
    except BadRequestError:
        return None


def cmd_info(c, st):
    ds = dump(c.datasets.list())
    print("datasets:", json.dumps(ds, ensure_ascii=False)[:1500])
    ids = [d.get("dataset_id") or d.get("id") for d in (ds.get("data") or ds.get("datasets") or [])] \
        if isinstance(ds, dict) else []
    ids = [i for i in ids if i] or ([st["dataset_id"]] if st.get("dataset_id") else [])
    if ids:
        b = balance(c, ids[0])
        print("balance (team credits):", b if b is not None else "not available through the API (web app only)")
        log(st, "balance", b)
    else:
        print("balance: no dataset yet, the SDK reads the balance only through a dataset")
    models = dump(c.autoscientist.list_models())
    print("autoscientist models:", json.dumps(models, indent=1, ensure_ascii=False))
    log(st, "list_models", models)


def cmd_upload(c, st):
    if st.get("dataset_id"):
        raise SystemExit(f"already uploaded as {st['dataset_id']}; not uploading twice")
    r = dump(c.datasets.upload_file(PILOT, name=NAME))
    st["dataset_id"] = r.get("dataset_id") or r.get("id")
    log(st, "upload", r)
    print(json.dumps(r, indent=1, ensure_ascii=False))
    print("balance after upload:", balance(c, st["dataset_id"]))


def estimate(c, st) -> dict:
    r = dump(c.datasets.adapt(st["dataset_id"], estimate=True, **SETTINGS))
    log(st, "estimate", r)
    return r


def cmd_estimate(c, st):
    r = estimate(c, st)
    print(json.dumps(r, indent=1, ensure_ascii=False))
    print("CAP", CAP, "->", "OK" if r["estimatedCreditsConsumed" if "estimatedCreditsConsumed" in r
                                       else "estimated_credits_consumed"] <= CAP else "OVER CAP")


def cmd_run(c, st):
    if st.get("run_id"):
        print("run already started:", st["run_id"], "(waiting / downloading only)")
    else:
        r = estimate(c, st)
        cost = r.get("estimated_credits_consumed", r.get("estimatedCreditsConsumed"))
        if cost is None or cost > CAP:
            raise SystemExit(f"estimate {cost} credits > cap {CAP}: NOT running")
        st["balance_before_run"] = balance(c, st["dataset_id"])
        run = dump(c.datasets.adapt(st["dataset_id"], job_specification={"idempotency_key": f"{NAME}-run-1"},
                                    **SETTINGS))
        st["run_id"] = run.get("run_id")
        st["run_dataset_id"] = run.get("dataset_id") or st["dataset_id"]   # the run may write to a new dataset id
        log(st, "adapt", run)
        print(json.dumps(run, indent=1, ensure_ascii=False))
    status = dump(c.datasets.wait_for_completion(st.get("run_dataset_id", st["dataset_id"]), timeout=3 * 3600))
    log(st, "status", status)
    print("status:", json.dumps(status, ensure_ascii=False)[:1500])
    resp = c.datasets.download(st.get("run_dataset_id", st["dataset_id"]), file_format="jsonl")
    OUT.write_bytes(resp.read())
    st["balance_after_run"] = balance(c, st["dataset_id"])
    log(st, "download", {"file": OUT.name, "bytes": OUT.stat().st_size,
                         "balance_after_run": st["balance_after_run"]})
    print(f"downloaded {OUT} ({OUT.stat().st_size} bytes)")
    print("balance before run:", st.get("balance_before_run"), " after:", st["balance_after_run"])


def main() -> int:
    utf8_stdout()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "info"
    c, st = client(), state()
    if cmd != "info" and cmd != "upload" and not st.get("dataset_id"):
        raise SystemExit("upload first")
    {"info": cmd_info, "upload": cmd_upload, "estimate": cmd_estimate, "run": cmd_run,
     "balance": lambda c, st: print("balance:", balance(c, st["dataset_id"]))}[cmd](c, st)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
