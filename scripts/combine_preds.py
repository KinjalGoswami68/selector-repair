r"""System row: "text_search then model fallback". Takes two prediction runs, gives one.

    .venv\Scripts\python scripts\combine_preds.py --model <model run name> [--ts text_search] [--name <out name>]
        [--tune-on val_swde_v1,val_real_v1] [--apply-to test_real_v1,test_swde_v1]

Prediction files are data/preds/<run>__<set>.jsonl. Steps:
1. Tune the cutoff on the --tune-on sets (VAL only; this script refuses any set whose name starts with "test"):
   every cutoff in drift.combine.CUTOFF_GRID is scored on the val rows together; best overall accuracy wins,
   ties -> the LOWER cutoff (fewer fallbacks).
2. Write data/preds/<name>__<set>.jsonl for every --apply-to set and score it with scripts/evaluate.py.
Writes data/eval/<name>_cutoff_tuning.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from drift.combine import CUTOFF_GRID, combine  # noqa: E402
from drift.console import utf8_stdout  # noqa: E402
from drift.evaluate import Scorer, aggregate  # noqa: E402
from drift.schema import read_jsonl  # noqa: E402
from evaluate import SWDE_ROOT, WAYBACK_CACHE, evaluate, score_outputs  # noqa: E402

ROWS = ROOT / "data" / "rows"
PREDS = ROOT / "data" / "preds"
EVAL = ROOT / "data" / "eval"


def records(run: str, set_name: str) -> dict[str, dict]:
    path = PREDS / f"{run}__{set_name}.jsonl"
    if not path.exists():
        raise SystemExit(f"missing predictions file: {path}")
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out[d["id"]] = d
    return out


def tune(ts_run: str, model_run: str, sets: list[str]) -> tuple[float, list[dict]]:
    bad = [s for s in sets if s.startswith("test")]
    if bad:
        raise SystemExit(f"refusing to tune on test sets {bad}: tune on val only")
    scorer = Scorer(SWDE_ROOT, WAYBACK_CACHE)
    data = []
    for s in sets:
        rows = list(read_jsonl(ROWS / f"{s}.jsonl"))
        data.append((rows, records(ts_run, s), records(model_run, s)))
    table = []
    for cutoff in CUTOFF_GRID:
        results, n_fallback = [], 0
        for rows, ts, model in data:
            comb = combine(ts, model, cutoff, [r.id for r in rows])
            n_fallback += sum(c["from"] == "model" for c in comb)
            results += score_outputs({c["id"]: c["output"] for c in comb}, rows, scorer)
        agg = aggregate(results)
        table.append({"cutoff": cutoff, "acc": agg["overall"]["acc"], "n": agg["overall"]["n"],
                      "fallback_rows": n_fallback, "false_repair_on_gone": agg["false_repair_rate_on_gone"]})
    best = max(table, key=lambda t: (t["acc"], -t["cutoff"]))
    return best["cutoff"], table


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--ts", default="text_search")
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--tune-on", default="val_swde_v1,val_real_v1")
    ap.add_argument("--apply-to", default="test_real_v1,test_swde_v1")
    args = ap.parse_args()
    name = args.name or f"{args.ts}_then_{args.model}"
    tune_sets = [s for s in args.tune_on.split(",") if s]
    cutoff, table = tune(args.ts, args.model, tune_sets)
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / f"{name}_cutoff_tuning.json").write_text(json.dumps(
        {"ts": args.ts, "model": args.model, "tuned_on": tune_sets, "chosen": cutoff, "grid": table},
        indent=2) + "\n", encoding="utf-8")
    print(f"cutoff tuned on {tune_sets}: {cutoff}")
    for t in table:
        print(f"  cutoff {t['cutoff']:.2f}  acc {t['acc']}  fallback rows {t['fallback_rows']}/{t['n']}  "
              f"false repair on gone {t['false_repair_on_gone']}")
    for s in [x for x in args.apply_to.split(",") if x]:
        rows = list(read_jsonl(ROWS / f"{s}.jsonl"))
        comb = combine(records(args.ts, s), records(args.model, s), cutoff, [r.id for r in rows])
        out = PREDS / f"{name}__{s}.jsonl"
        with out.open("w", encoding="utf-8", newline="\n") as f:
            for c in comb:
                f.write(json.dumps({**c, "cutoff": cutoff}, ensure_ascii=False) + "\n")
        agg = evaluate(out, ROWS / f"{s}.jsonl", name)
        nf = sum(c["from"] == "model" for c in comb)
        print(f"{name} {s}: acc {agg['overall']['acc']} ({agg['overall']['pass']}/{agg['overall']['n']}), "
              f"model used on {nf} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
