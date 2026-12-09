r"""M6 baselines on the frozen sets.

    .venv\Scripts\python scripts\run_baselines.py

1. text_search threshold: tuned on VAL ONLY (val_swde_v1 + val_real_v1 together, best overall accuracy;
   ties -> the lower threshold). The test files are not opened for this step.
2. keep_old and text_search (tuned threshold) on val_swde_v1, val_real_v1, test_real_v1 and test_swde_v1
   (text_search records also store "similarity" for scripts/combine_preds.py); plus a "gold" run that
   answers the stored gold, as a HARNESS CHECK only (it should score ~100%; not a baseline).
Predictions -> data/preds/<name>__<set>.jsonl; scores -> data/eval/ (via scripts/evaluate.py).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from drift.baselines import answer, keep_old, text_search_find  # noqa: E402
from drift.console import utf8_stdout  # noqa: E402
from drift.evaluate import Scorer, aggregate, parse_output, value_changed  # noqa: E402
from drift.prompt import visible  # noqa: E402
from drift.schema import read_jsonl  # noqa: E402
from evaluate import SWDE_ROOT, WAYBACK_CACHE, evaluate  # noqa: E402

ROWS = ROOT / "data" / "rows"
PREDS = ROOT / "data" / "preds"
EVAL = ROOT / "data" / "eval"
GRID = [round(0.30 + 0.05 * i, 2) for i in range(14)]          # 0.30 .. 0.95


def found_for(rows) -> dict:
    return {r.id: text_search_find(visible(r)) for r in rows}


def ts_output(f, threshold: float) -> str:
    return answer("gone") if f.ratio < threshold or not f.selector else answer("repaired", f.selector)


def tune(val_rows) -> tuple[float, list]:
    scorer = Scorer(SWDE_ROOT, WAYBACK_CACHE)
    found = found_for(val_rows)
    cache: dict = {}
    table = []
    for th in GRID:
        results = []
        for r in val_rows:
            out = ts_output(found[r.id], th)
            if (r.id, out) not in cache:
                pred, _ = parse_output(out)
                cache[(r.id, out)] = (pred, scorer.score(r, pred))
            pred, s = cache[(r.id, out)]
            results.append({"id": r.id, "case_type": r.case_type, "source": r.source, "lang": r.lang,
                            "field": r.field, "value_changed": value_changed(r), "status": pred["status"], **s})
        agg = aggregate(results)
        table.append({"threshold": th, "acc": agg["overall"]["acc"],
                      "false_repair_on_gone": agg["false_repair_rate_on_gone"]})
    best = max(table, key=lambda t: (t["acc"], -t["threshold"]))
    return best["threshold"], table


def write_preds(path: Path, outputs: dict, extra: dict | None = None) -> None:
    """extra: {id: {field: value}} stored next to the output (text_search: "similarity", for the combiner)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rid, out in outputs.items():
            f.write(json.dumps({"id": rid, "output": out, **(extra or {}).get(rid, {})}, ensure_ascii=False) + "\n")


def main() -> int:
    utf8_stdout()
    val = list(read_jsonl(ROWS / "val_swde_v1.jsonl")) + list(read_jsonl(ROWS / "val_real_v1.jsonl"))
    th, table = tune(val)
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / "text_search_tuning.json").write_text(json.dumps({"tuned_on": ["val_swde_v1", "val_real_v1"],
                                                             "val_rows": len(val), "chosen": th, "grid": table},
                                                            indent=2) + "\n", encoding="utf-8")
    print(f"text_search threshold tuned on val ({len(val)} rows): {th}")
    for t in table:
        print(f"  th {t['threshold']:.2f}  val acc {t['acc']}  false repair on gone {t['false_repair_on_gone']}")
    summary = {}
    # val predictions too (text_search with similarity, gold harness), for scripts/combine_preds.py tuning
    for test in ("val_swde_v1", "val_real_v1", "test_real_v1", "test_swde_v1"):
        rows = list(read_jsonl(ROWS / f"{test}.jsonl"))
        found = found_for(rows)
        runs = {
            "keep_old": {r.id: keep_old(visible(r)) for r in rows},
            "text_search": {r.id: ts_output(found[r.id], th) for r in rows},
            "gold_harness_check": {r.id: answer(r.gold_status, r.gold_selector) for r in rows},
        }
        sim = {r.id: {"similarity": round(found[r.id].ratio, 4)} for r in rows}
        for name, outs in runs.items():
            p = PREDS / f"{name}__{test}.jsonl"
            write_preds(p, outs, sim if name == "text_search" else None)
            agg = evaluate(p, ROWS / f"{test}.jsonl", name)
            summary[f"{name}/{test}"] = agg["overall"]
            print(f"{name:<20} {test:<14} acc {agg['overall']['acc']}  ({agg['overall']['pass']}/{agg['overall']['n']})")
    (EVAL / "baselines_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
