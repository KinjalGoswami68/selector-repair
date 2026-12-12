r"""Apply the verify-and-pick rule (locked by the owner on 10 Dec 2026, before any test run) to top-4 beam candidates, then score.

    .venv\Scripts\python scripts\verify_pick.py --model qwen35_4b_untuned --sets val_real_v1 val_swde_v1
    .venv\Scripts\python scripts\verify_pick.py --model qwen35_4b_lora_v1 --sets test_real_v1 test_swde_v1

Input: data/preds/beam4_<model>__<set>.jsonl, one {"id", "outputs": [4 replies, best first]} per row (written by the
Kaggle beam notebook). For each row the FULL redesigned page is rebuilt (SWDE: drift.build.rebuild_page from the
stored recipe; Wayback: the cached snapshot) and drift.heal.pick chooses: top answer gone -> gone; else the first
answer that parses, is valid CSS and matches exactly one element with non-empty text; else the top answer.
pick() receives ONLY the replies and the page: never the true value, gold, siblings or the last known value.
Writes, per set:
  data/preds/<model>_verify__<set>.jsonl     the picked reply (the locked system row)
  data/preds/<model>_beam4top__<set>.jsonl   the top beam alone (diagnostic: separates "beam" from "verify")
and data/eval/<model>_verify_pick_stats.json (how often the pick was not the top answer, by set), then scores both
with scripts/evaluate.py.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from selectolax.lexbor import LexborHTMLParser  # noqa: E402

from drift.build import rebuild_page  # noqa: E402
from drift.console import utf8_stdout  # noqa: E402
from drift.evaluate import Scorer  # noqa: E402
from drift.heal import pick  # noqa: E402
from drift.schema import read_jsonl  # noqa: E402

PREDS = ROOT / "data" / "preds"
EVAL = ROOT / "data" / "eval"


def page_tree(row, scorer: Scorer) -> LexborHTMLParser:
    if row.source.startswith("swde"):
        return LexborHTMLParser(rebuild_page(ROOT / "data" / "raw" / "swde", row))
    return scorer.page_tree(row)


def apply_rule(rows: list, beams: dict, tree_of) -> tuple[list[dict], list[dict], Counter]:
    """-> (picked predictions, top-beam predictions, Counter of picked index). tree_of(row) gives the full page."""
    picked, top, idx = [], [], Counter()
    for row in rows:
        outs = beams.get(row.id) or [""]
        r = pick(outs, tree_of(row))
        idx[r["index"]] += 1
        picked.append({"id": row.id, "output": outs[r["index"]], "pick_index": r["index"]})
        top.append({"id": row.id, "output": outs[0]})
    return picked, top, idx


def write(path: Path, recs: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def evaluate(pred: Path, test: str, name: str) -> str:
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--pred", str(pred), "--test",
                        str(ROOT / "data" / "rows" / f"{test}.jsonl"), "--name", name], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise SystemExit(f"evaluate.py failed: {p.stderr[-1500:]}")
    return next((ln for ln in p.stdout.splitlines() if "overall accuracy" in ln), p.stdout[-300:])


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="e.g. qwen35_4b_untuned, qwen35_4b_lora_v1")
    ap.add_argument("--sets", nargs="+", required=True)
    args = ap.parse_args()
    scorer = Scorer(ROOT / "data" / "raw" / "swde", ROOT / "data" / "raw" / "wayback")
    stats_path = EVAL / f"{args.model}_verify_pick_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    for s in args.sets:
        src = PREDS / f"beam4_{args.model}__{s}.jsonl"
        beams = {}
        for line in src.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                beams[rec["id"]] = rec["outputs"]
        rows = list(read_jsonl(ROOT / "data" / "rows" / f"{s}.jsonl"))
        missing = [r.id for r in rows if r.id not in beams]
        picked, top, idx = apply_rule(rows, beams, lambda r: page_tree(r, scorer))
        write(PREDS / f"{args.model}_verify__{s}.jsonl", picked)
        write(PREDS / f"{args.model}_beam4top__{s}.jsonl", top)
        not_top = sum(v for k, v in idx.items() if k != 0)
        stats[s] = {"rows": len(rows), "missing_beam_rows": len(missing), "pick_index": dict(sorted(idx.items())),
                    "pick_not_top": not_top, "pick_not_top_share": round(not_top / len(rows), 4)}
        a = evaluate(PREDS / f"{args.model}_verify__{s}.jsonl", s, f"{args.model}_verify")
        b = evaluate(PREDS / f"{args.model}_beam4top__{s}.jsonl", s, f"{args.model}_beam4top")
        print(f"{s}: verify {a.strip()} | top beam only {b.strip()} | pick not top {not_top}/{len(rows)}"
              + (f" | MISSING beam rows {len(missing)}" if missing else ""), flush=True)
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
