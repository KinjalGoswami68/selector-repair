r"""Gate a file downloaded from Adaption (Adaptive Data output) against OUR export. Nothing is uploaded.

    .venv\Scripts\python scripts\gate_adapted.py --adapted <downloaded file> [--export data\rows\train_export_v1.jsonl]
        [--name adapted_gated] [--prompt-col X] [--completion-col Y] [--id-col Z]

<downloaded file>: .csv, .json, .jsonl, or the .tar.gz of Parquet shards (Parquet needs pyarrow, which is NOT
installed in this project yet; download as jsonl or csv to avoid it). Columns are auto-detected
(prompt: enhanced_prompt > adapted_prompt > prompt > instruction; completion likewise; id: id > row_id),
or given explicitly. The rules are in drift.adapted. Writes (data/rows/, gitignored):
  <name>.jsonl         kept rows in the export format: id, prompt (as returned), completion (normalised JSON),
                       metadata, gold_changed, matched_by;
  <name>_rows.jsonl    the same rows as full Row records (through write_jsonl, which re-validates);
  <name>_report.json   counts kept / rejected by reason, columns used, how rows were matched.
Owner rule (9 Dec 2026): Adaptive Data output never goes to training without passing this script.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from drift.adapted import (COMPLETION_COLS, ID_COLS, PROMPT_COLS, FullPages, Matcher, gate_row,  # noqa: E402
                           pick_col, read_table)
from drift.console import utf8_stdout  # noqa: E402
from drift.evaluate import value_changed  # noqa: E402
from drift.schema import write_jsonl  # noqa: E402

ROWS = ROOT / "data" / "rows"


def our_rows(export_path: Path) -> list:
    """The full Row records behind the export file (export ids looked up in the source files)."""
    from export_train import candidates
    ids = {json.loads(line)["id"] for line in export_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    rows = [r for r in candidates()[0] if r.id in ids]
    missing = ids - {r.id for r in rows}
    if missing:
        raise SystemExit(f"{len(missing)} export ids not found in the source files, e.g. {sorted(missing)[:3]}")
    return rows


def run(adapted: list[dict], rows: list, full_page, cols: dict) -> tuple[list, dict]:
    matcher = Matcher(rows)
    kept, reasons, how_counts, seen = [], Counter(), Counter(), set()
    for rec in adapted:
        prompt = rec.get(cols["prompt"]) or ""
        completion = rec.get(cols["completion"])
        rid = rec.get(cols["id"]) if cols["id"] else None
        row, how = matcher.match(rid, prompt)
        if row is None:
            reasons[how] += 1
            continue
        if row.id in seen:
            reasons["duplicate_of_earlier_row"] += 1
            continue
        seen.add(row.id)
        how_counts[how] += 1
        new, why = gate_row(row, prompt, completion, full_page)
        if new is None:
            reasons[why] += 1
            continue
        kept.append((new, prompt, row, how))
    report = {"returned_rows": len(adapted), "kept": len(kept), "rejected": sum(reasons.values()),
              "rejected_by_reason": dict(reasons.most_common()), "matched_by": dict(how_counts), "columns": cols}
    return kept, report


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapted", required=True)
    ap.add_argument("--export", default=str(ROWS / "train_export_v1.jsonl"))
    ap.add_argument("--name", default="adapted_gated")
    ap.add_argument("--prompt-col")
    ap.add_argument("--completion-col")
    ap.add_argument("--id-col")
    args = ap.parse_args()

    adapted = read_table(args.adapted)
    columns = set().union(*(r.keys() for r in adapted)) if adapted else set()
    cols = {"prompt": pick_col(columns, PROMPT_COLS, args.prompt_col),
            "completion": pick_col(columns, COMPLETION_COLS, args.completion_col),
            "id": pick_col(columns, ID_COLS, args.id_col)}
    if not cols["prompt"] or not cols["completion"]:
        raise SystemExit(f"cannot find prompt/completion columns in {sorted(columns)}; use --prompt-col/--completion-col")
    rows = our_rows(Path(args.export))
    full_page = FullPages(ROOT / "data" / "raw" / "swde", ROOT / "data" / "raw" / "wayback")
    kept, report = run(adapted, rows, full_page, cols)
    report["all_columns"] = sorted(columns)

    out = ROWS / f"{args.name}.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for new, prompt, old, how in kept:
            f.write(json.dumps({
                "id": new.id, "prompt": prompt,
                "completion": json.dumps({"status": new.gold_status, "selector": new.gold_selector}, ensure_ascii=False),
                "source": new.source, "site": new.site, "lang": new.lang, "field": new.field,
                "case_type": new.case_type, "value_changed": value_changed(new),
                "old_selector_style": new.old_selector_style, "gold_changed": new.gold_selector != old.gold_selector,
                "matched_by": how}, ensure_ascii=False) + "\n")
    write_jsonl([k[0] for k in kept], ROWS / f"{args.name}_rows.jsonl")
    report["gold_changed"] = sum(k[0].gold_selector != k[2].gold_selector for k in kept)
    (ROWS / f"{args.name}_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                   encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
