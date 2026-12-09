r"""Score a predictions file against a frozen test (or val) file.

    .venv\Scripts\python scripts\evaluate.py --pred data\preds\keep_old_test_real_v1.jsonl
                                             --test data\rows\test_real_v1.jsonl --name keep_old

Predictions JSONL: one {"id": <row id>, "output": <raw model text>} per line. Rows without a prediction count
as failures ("missing"). Writes data/eval/<name>__<test>.md, .json and a per-row _rows.jsonl.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from drift.console import utf8_stdout  # noqa: E402
from drift.evaluate import Scorer, aggregate, parse_output, to_markdown, value_changed  # noqa: E402
from drift.schema import read_jsonl  # noqa: E402

SWDE_ROOT = ROOT / "data" / "raw" / "swde"
WAYBACK_CACHE = ROOT / "data" / "raw" / "wayback"
EVAL_DIR = ROOT / "data" / "eval"


def read_preds(pred_path: Path) -> dict:
    preds = {}
    for line in Path(pred_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            preds[d["id"]] = d.get("output")
    return preds


def score_outputs(preds: dict, rows, scorer: Scorer | None = None) -> list[dict]:
    """Per-row results for {id: raw output}; rows without a prediction count as failures ("missing")."""
    scorer = scorer or Scorer(SWDE_ROOT, WAYBACK_CACHE)
    results = []
    for row in rows:
        if row.id not in preds:
            pred, why, status = None, "missing", "missing"
        else:
            pred, why = parse_output(preds[row.id])
            status = pred["status"] if pred else "invalid"
        s = scorer.score(row, pred)
        results.append({"id": row.id, "case_type": row.case_type, "source": row.source, "lang": row.lang,
                        "field": row.field, "value_changed": value_changed(row), "status": status,
                        "parse": why, "selector": pred["selector"] if pred else None, **s})
    return results


def evaluate(pred_path: Path, test_path: Path, name: str, out_dir: Path = EVAL_DIR) -> dict:
    preds = read_preds(pred_path)
    results = score_outputs(preds, read_jsonl(test_path))
    agg = aggregate(results)
    agg["extra_predictions_not_in_test"] = len(set(preds) - {r["id"] for r in results})
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{name}__{test_path.stem}"
    (out_dir / f"{stem}.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / f"{stem}.md").write_text(to_markdown(name, test_path.name, agg), encoding="utf-8")
    with (out_dir / f"{stem}_rows.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return agg


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    agg = evaluate(Path(args.pred), Path(args.test), args.name)
    print(to_markdown(args.name, Path(args.test).name, agg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
