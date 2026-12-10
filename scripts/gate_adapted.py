r"""Gate a file downloaded from Adaption (Adaptive Data output) against OUR export. Nothing is uploaded.

    .venv\Scripts\python scripts\gate_adapted.py --adapted <downloaded file> [--export data\rows\train_export_v1.jsonl]
        [--name adapted_gated] [--prompt-col X] [--completion-col Y] [--id-col Z]

<downloaded file>: .csv, .json, .jsonl, or the .tar.gz of Parquet shards (read with pyarrow, approved by the
owner on 9 Dec 2026). Columns are auto-detected
(prompt: enhanced_prompt > adapted_prompt > prompt > instruction; completion likewise; id: id > row_id),
or given explicitly. The rules are in drift.adapted (a changed SWDE/synth gold must also pass the sibling check). Writes (data/rows/, gitignored):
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

from drift.adapted import (COMPLETION_COLS, ID_COLS, PROMPT_COLS, FullPages, Matcher, gate_ours,  # noqa: E402
                           gate_row, pick_col, read_table)
from drift.console import utf8_stdout  # noqa: E402
from drift.evaluate import value_changed  # noqa: E402
from drift.prompt import to_completion  # noqa: E402
from drift.schema import write_jsonl  # noqa: E402

ROWS = ROOT / "data" / "rows"


def our_rows(export_path: Path) -> list:
    """The full Row records behind the export file (export ids looked up in the source files)."""
    from export_train import V2_EXTRA, candidates
    ids = {json.loads(line)["id"] for line in export_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    rows = [r for r in candidates(extra=V2_EXTRA)[0] if r.id in ids]      # v1 or v2 exports
    missing = ids - {r.id for r in rows}
    if missing:
        raise SystemExit(f"{len(missing)} export ids not found in the source files, e.g. {sorted(missing)[:3]}")
    return rows


def row_prompt(row) -> str:
    from drift.prompt import to_prompt
    return to_prompt(row)


def first_filled(rec: dict, chosen: str, fallbacks: tuple) -> str | None:
    for col in (chosen, *fallbacks):
        if col and rec.get(col) not in (None, ""):
            return rec[col]
    return None


def run(adapted: list[dict], rows: list, full_page, cols: dict, siblings=None, mode: str = "theirs") -> tuple[list, dict]:
    """mode "theirs": Adaption's prompt AND completion (statistics); mode "ours": Adaption's prompt, OUR completion."""
    matcher = Matcher(rows)
    kept, reasons, how_counts, seen, per_row = [], Counter(), Counter(), set(), []
    for rec in adapted:
        # per row: the chosen column, else the next filled one (enhanced_prompt is null when rephrasing is off)
        prompt = first_filled(rec, cols["prompt"], PROMPT_COLS) or ""
        completion = first_filled(rec, cols["completion"], COMPLETION_COLS)
        rid = rec.get(cols["id"]) if cols["id"] else None
        row, how = matcher.match(rid, prompt)
        if row is None:
            reasons[how] += 1
            per_row.append({"id": rid, "result": how})
            continue
        if row.id in seen:
            reasons["duplicate_of_earlier_row"] += 1
            per_row.append({"id": row.id, "result": "duplicate_of_earlier_row"})
            continue
        seen.add(row.id)
        how_counts[how] += 1
        if mode == "ours":
            new, why = gate_ours(row, prompt, full_page)
        else:
            new, why = gate_row(row, prompt, completion, full_page, siblings)
        per_row.append({"id": row.id, "matched_by": how, "result": why, "case_type": row.case_type,
                        "source": row.source, "prompt_unchanged": prompt == row_prompt(row),
                        "completion_returned": completion, "our_gold": row.gold_selector})
        if new is None:
            reasons[why] += 1
            continue
        kept.append((new, prompt, row, how))
    reworded = sum(not r.get("prompt_unchanged", True) for r in per_row)
    report = {"returned_rows": len(adapted), "kept": len(kept), "rejected": sum(reasons.values()),
              "rejected_by_reason": dict(reasons.most_common()), "matched_by": dict(how_counts), "columns": cols, "mode": mode,
              "prompts_reworded": reworded, "prompts_reworded_kept": sum(k[1] != row_prompt(k[2]) for k in kept),
              "per_row": per_row}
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
    ap.add_argument("--mode", choices=("theirs", "ours"), default="theirs",
                    help="ours = Adaption's prompt + OUR completion (training file); theirs = score Adaption's answers")
    ap.add_argument("--out", help="path of the kept-rows file (default data/rows/<name>.jsonl)")
    args = ap.parse_args()

    adapted = read_table(args.adapted)
    columns = set().union(*(r.keys() for r in adapted)) if adapted else set()
    cols = {"prompt": pick_col(columns, PROMPT_COLS, args.prompt_col),
            "completion": pick_col(columns, COMPLETION_COLS, args.completion_col),
            "id": pick_col(columns, ID_COLS, args.id_col)}
    if not cols["prompt"] or not cols["completion"]:
        raise SystemExit(f"cannot find prompt/completion columns in {sorted(columns)}; use --prompt-col/--completion-col")
    rows = our_rows(Path(args.export))
    full_page = FullPages(ROOT / "data" / "raw" / "swde", ROOT / "data" / "raw" / "wayback",
                          [ROWS / "wayback_pilot_v2_labels.jsonl", ROWS / "wayback_rating_labels.jsonl"])
    kept, report = run(adapted, rows, full_page, cols, full_page.siblings, args.mode)
    report["all_columns"] = sorted(columns)

    out = Path(args.out) if args.out else ROWS / f"{args.name}.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for new, prompt, old, how in kept:
            f.write(json.dumps({
                "id": new.id, "prompt": prompt,
                "completion": to_completion(new),          # mode ours: identical to our export completion
                "source": new.source, "site": new.site, "lang": new.lang, "field": new.field,
                "case_type": new.case_type, "value_changed": value_changed(new),
                "old_selector_style": new.old_selector_style, "gold_changed": new.gold_selector != old.gold_selector,
                "prompt_reworded": prompt != row_prompt(old), "template_version": f"adapted:{args.name}:{args.mode}",
                "matched_by": how}, ensure_ascii=False) + "\n")
    write_jsonl([k[0] for k in kept], ROWS / f"{args.name}_rows.jsonl")
    report["gold_changed"] = sum(k[0].gold_selector != k[2].gold_selector for k in kept)
    (ROWS / f"{args.name}_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                   encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_row"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
