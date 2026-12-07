r"""M5 report tables (markdown): pilot BEFORE (old label rules) vs AFTER (rules A-C, same cached pages),
plus the run-2 summary questions and the wayback_synth summary. Reads only report / row files.

    .venv\Scripts\python scripts\m5_tables.py --out data\rows\m5_report.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from drift.console import utf8_stdout  # noqa: E402
from drift.schema import read_jsonl  # noqa: E402
from drift.selectors import selector_has_hashed  # noqa: E402

ROWS = ROOT / "data" / "rows"


def load(name):
    p = ROWS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def rows_of(rep, dom):
    return sum(v.get("rows", 0) for k, v in rep["per_field"].items() if k.split("/")[0] == dom)


def skips(fc, prefixes=("old_", "new_", "target_not_in", "no_unhashed", "capped")):
    items = sorted(((k, v) for k, v in fc.items() if k.startswith(prefixes)), key=lambda t: -t[1])
    return ", ".join(f"{k} {v}" for k, v in items[:4])


def summary(rows_file: str, cap: int = 12) -> list[str]:
    path = ROWS / rows_file
    if not path.exists():
        return [f"(no {rows_file})"]
    rows = list(read_jsonl(path))
    test = [r for r in rows if r.split == "test"]
    usable = [r for r in test if r.target_in_snippet]
    seen, capped = defaultdict(int), []
    for r in usable:
        if seen[(r.site, r.field)] < cap:
            seen[(r.site, r.field)] += 1
            capped.append(r)
    return [f"- rows {len(rows)} (test {len(test)}, train {len(rows) - len(test)}); case mix "
            f"{dict(Counter(r.case_type for r in rows))}; label_rule {dict(Counter(r.label_rule for r in rows))}",
            f"- usable test rows (target in snippet): {len(usable)}; after the cap of {cap} per (domain, field): "
            f"{len(capped)}",
            f"- test domains: {len({r.site for r in capped})} ({', '.join(sorted({r.site for r in capped}))})",
            f"- languages in test (capped): {dict(Counter(r.lang for r in capped))}",
            f"- hashed golds remaining: {sum(selector_has_hashed(r.gold_selector) for r in rows)} "
            f"(strict audit, every short mixed-case class counted: "
            f"{sum(selector_has_hashed(r.gold_selector, styled=True) for r in rows)}"
            f"{'; flagged: ' + ', '.join(sorted({r.gold_selector for r in rows if selector_has_hashed(r.gold_selector, styled=True)})) if any(selector_has_hashed(r.gold_selector, styled=True) for r in rows) else ''})"]


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", default="wayback_pilot_before_report.json")
    ap.add_argument("--after", default="wayback_pilot_v2_report.json")
    ap.add_argument("--rows", default="wayback_pilot_v2.jsonl")
    ap.add_argument("--synth", default="wayback_synth_report.json")
    ap.add_argument("--out", default=str(ROWS / "m5_report.md"))
    args = ap.parse_args()
    b, a = load(args.before), load(args.after)
    roles = {d["domain"]: (d["role"], d["lang"])
             for d in json.loads((ROOT / "configs" / "wayback_domains.json").read_text(encoding="utf-8"))["domains"]}
    md = ["# M5 report: Wayback pilot before vs after the new label rules (same cached pages)\n",
          f"After: requests {a['requests']}, offline misses {a['offline_misses']} (= pages that failed in the pilot), "
          f"rows {a['rows']}, Gate {a['gate']['accepted']}/{a['gate']['seen']}.\n",
          "## Per domain\n", "| Domain | Role | Lang | Targets in both (before > after) | Rows (before > after) |",
          "|---|---|---|---|---|"]
    for dom, c in a["per_domain"].items():
        if not c.get("both_fetched"):
            continue
        md.append(f"| {dom} | {roles[dom][0]} | {roles[dom][1]} | {b['per_domain'].get(dom, {}).get('field_targets_in_both', 0)}"
                  f" > {c.get('field_targets_in_both', 0)} | {rows_of(b, dom)} > {rows_of(a, dom)} |")
    failed = [d for d, c in a["per_domain"].items() if not c.get("both_fetched")]
    md += ["", f"No pages (listing failed or matched nothing): {', '.join(failed)}", "",
           "## Per field (after; before in brackets)\n",
           "| Field | Targets in both | Rule unique/h1/itemprop | no_break/loud/silent | Rows | Recall | Main skip reasons |",
           "|---|---|---|---|---|---|---|"]
    for k in sorted(set(a["per_field"]) | set(b["per_field"])):
        x, y = b["per_field"].get(k, {}), a["per_field"].get(k, {})
        md.append(f"| {k} | {y.get('target_in_both', 0)} ({x.get('target_in_both', 0)}) | "
                  f"{y.get('rule_unique', 0)}/{y.get('rule_h1', 0)}/{y.get('rule_itemprop', 0)} | "
                  f"{y.get('no_break', 0)}/{y.get('loud', 0)}/{y.get('silent', 0)} | {y.get('rows', 0)} ({x.get('rows', 0)}) | "
                  f"{y.get('recall_inside', 0)}/{y.get('recall_total', 0)} | {skips(y)} |")
    md += ["", "## Summary (after)\n"] + summary(args.rows)
    md += ["", "## Anchor recall by field (after)\n"] + [f"- {k}: {v}" for k, v in a["anchor_recall_by_field"].items()]
    s = load(args.synth)
    if s:
        md += ["", "## wayback_synth (train only)\n",
               f"- rows {s['rows']}; case mix {s['case_mix']}; per domain {s['rows_per_domain']}",
               f"- old selector style {s['old_selector_style']} (path share {s['path_share']})",
               f"- sibling_n {s['sibling_n']}; hashed golds remaining {s['hashed_golds_remaining']}",
               f"- Gate {s['gate']['accepted']}/{s['gate']['seen']}; episodes {s['episodes']}"]
    run2 = load("wayback_run2_report.json")
    if run2:
        md += ["", "## Collection run 2\n", f"- requests {run2['requests']}, backoffs {run2['backoffs']}, "
               f"seconds {run2['seconds']}, cache {run2['cache_mb']} MB, stopped: {run2['stopped']}"]
        md += summary("wayback_run2.jsonl")
        md += ["", "| Domain | listing | result | URLs tried | both fetched | targets in both |", "|---|---|---|---|---|---|"]
        for dom, c in run2["per_domain"].items():
            md.append(f"| {dom} | {c.get('listing_mode')} | {c.get('listing_result')} | {c.get('urls_tried', 0)} | "
                      f"{c.get('both_fetched', 0)} | {c.get('field_targets_in_both', 0)} |")
    Path(args.out).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
