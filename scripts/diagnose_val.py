r"""Why did a tuned model lose rows the untuned model got right? VAL SETS ONLY (refuses test sets).

    .venv\Scripts\python scripts\diagnose_val.py --a qwen35_4b_untuned --b qwen35_4b_lora_v1

Reads the scored rows data/eval/<model>__<val set>_rows.jsonl (scripts/evaluate.py) and the rows
data/rows/<val set>.jsonl. For every row A passed and B failed, B's answer is put in exactly one bucket:
  invalid_output              the reply was not one of the two JSON answers
  gone_but_field_exists       answered gone on a loud/silent row
  selector_on_gone_row        gave a selector on a gone row
  invalid_css                 the selector does not parse
  matched_nothing             valid selector, 0 elements on the full redesigned page
  first_match_wrong_multiple  2+ elements matched and the FIRST one is not the current value
  single_match_wrong          exactly 1 element matched, with the wrong text
Also per model and val set: unique-match rate (evaluate.py's page_unique), median selector length of repaired
answers, and the gold median. Writes data/eval/diagnose_<a>_vs_<b>.md; prints the same.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from selectolax.lexbor import LexborHTMLParser  # noqa: E402

from drift.build import rebuild_page  # noqa: E402
from drift.console import utf8_stdout  # noqa: E402
from drift.evaluate import Scorer  # noqa: E402
from drift.judge import normalise  # noqa: E402
from drift.schema import read_jsonl  # noqa: E402

VAL = ("val_real_v1", "val_swde_v1")
EVAL = ROOT / "data" / "eval"


def scored(model: str, val: str) -> dict:
    p = EVAL / f"{model}__{val}_rows.jsonl"
    return {json.loads(x)["id"]: json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()}


def full_tree(row, scorer: Scorer) -> LexborHTMLParser:
    if row.source.startswith("swde"):
        return LexborHTMLParser(rebuild_page(ROOT / "data" / "raw" / "swde", row))
    return scorer.page_tree(row)


def bucket(row, pred: dict, scorer: Scorer) -> tuple[str, int | None]:
    if pred["status"] == "invalid":
        return "invalid_output", None
    if pred["status"] == "gone":
        return ("gone_but_field_exists" if row.case_type != "gone" else "unexpected_gone_fail"), None
    if row.case_type == "gone":
        return "selector_on_gone_row", None
    try:
        hits = full_tree(row, scorer).css(pred["selector"])
    except Exception:
        return "invalid_css", None
    if not hits:
        return "matched_nothing", 0
    if len(hits) > 1:
        return "first_match_wrong_multiple", len(hits)
    ok = normalise(hits[0].text(deep=True)) == normalise(row.true_value)
    return ("single_match_wrong" if not ok else "single_match_right_but_scored_fail"), 1


def snippet_around(row, width: int = 260) -> str:
    html = row.html_snippet
    import re
    for value in (row.true_value, row.last_known_value):        # as element text first, then anywhere
        if not value:
            continue
        m = re.search(r">\s*" + re.escape(value) + r"\s*<", html) or re.search(re.escape(value), html)
        i = m.start() if m else -1
        if i >= 0:
            return " ".join(html[max(0, i - width): i + len(value) + width].split())
    return " ".join(html[:2 * width].split()) + " ... (value not found as text in the snippet)"


def median_len(rows: dict) -> float | None:
    xs = [len(r["selector"]) for r in rows.values() if r["status"] == "repaired" and r["selector"]]
    return statistics.median(xs) if xs else None


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="qwen35_4b_untuned")
    ap.add_argument("--b", default="qwen35_4b_lora_v1")
    ap.add_argument("--sets", nargs="+", default=list(VAL))
    ap.add_argument("--examples", type=int, default=5)
    args = ap.parse_args()
    if any(not s.startswith("val_") for s in args.sets):
        raise SystemExit("diagnosis is for VAL sets only (test sets are never used to choose anything)")
    scorer = Scorer(ROOT / "data" / "raw" / "swde", ROOT / "data" / "raw" / "wayback")
    out, examples, total = [f"# Val diagnosis: {args.a} vs {args.b}", ""], [], Counter()
    out += ["| val set | rows | A pass | B pass | B lost (A ok, B wrong) | B gained | unique A | unique B | "
            "median sel len A | median sel len B | median gold len |", "|" + "---|" * 11]
    for val in args.sets:
        rows = {r.id: r for r in read_jsonl(ROOT / "data" / "rows" / f"{val}.jsonl")}
        a, b = scored(args.a, val), scored(args.b, val)
        lost = sorted(i for i in rows if a[i]["page_pass"] and not b[i]["page_pass"])
        gained = [i for i in rows if b[i]["page_pass"] and not a[i]["page_pass"]]
        golds = [len(r.gold_selector) for r in rows.values() if r.gold_selector]
        out.append(f"| {val} | {len(rows)} | {sum(x['page_pass'] for x in a.values())} | "
                   f"{sum(x['page_pass'] for x in b.values())} | {len(lost)} | {len(gained)} | "
                   f"{sum(x['page_unique'] for x in a.values()) / len(a):.3f} | "
                   f"{sum(x['page_unique'] for x in b.values()) / len(b):.3f} | {median_len(a)} | {median_len(b)} | "
                   f"{statistics.median(golds) if golds else None} |")
        for i in lost:
            why, n = bucket(rows[i], b[i], scorer)
            total[why] += 1
            examples.append((val, rows[i], a[i], b[i], why, n))
    out += ["", f"## Why {args.b} lost rows {args.a} got right (all val sets)", "", "| reason | rows |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in total.most_common()] + [f"| total | {sum(total.values())} |", ""]
    # examples: spread over reasons first
    picked, seen = [], set()
    for ex in examples:
        if ex[4] not in seen:
            picked.append(ex)
            seen.add(ex[4])
    picked += [ex for ex in examples if ex not in picked]
    out += [f"## {min(args.examples, len(picked))} example rows {args.b} lost", ""]
    for val, row, pa, pb, why, n in picked[: args.examples]:
        out += [f"### {row.id} ({val}, {row.case_type}, field {row.field})", "",
                f"- reason: **{why}**" + (f" ({n} matches)" if n and n > 1 else ""),
                f"- old selector: `{row.old_selector}`; last known value: {row.last_known_value!r}; "
                f"current value: {row.true_value!r}",
                f"- {args.a}: `{pa['selector']}` ({pa['status']}, passed)",
                f"- {args.b}: `{pb['selector']}` ({pb['status']}, failed)",
                f"- gold: `{row.gold_selector}`", "", "```html", snippet_around(row), "```", ""]
    text = "\n".join(out)
    (EVAL / f"diagnose_{args.a}_vs_{args.b}.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
