r"""Statistics on an Adaptive Data download, from the two gate reports (scripts/gate_adapted.py).

    .venv\Scripts\python scripts\adapted_stats.py --ours data\rows\<name_ours>_report.json
        --theirs data\rows\<name_theirs>_report.json --adapted <download.jsonl> [--export data\rows\train_export_v1.jsonl]

(a) mode ours: kept / rejected by reason; prompts actually reworded (returned prompt != the one we sent) with 3
    seeded examples of the reworded instruction text (the text before the HTML snippet, ours vs theirs).
(b) mode theirs (Adaption's own answers, statistics only): share of selectors changed on repaired rows, share
    rejected, invented selectors on gone rows, sibling-check failures, median selector length ours vs theirs.
    The gate stops at the FIRST failing check, so sibling_check_failed counts only rows whose selector had
    already passed check_gold.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from drift.adapted import header_text  # noqa: E402
from drift.console import utf8_stdout  # noqa: E402
from drift.evaluate import parse_output  # noqa: E402

SEED = 20261210


def pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.1f}%)" if d else f"{n}/0"


def load_jsonl(path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--theirs", required=True)
    ap.add_argument("--adapted", required=True)
    ap.add_argument("--export", default=str(ROOT / "data" / "rows" / "train_export_v1.jsonl"))
    args = ap.parse_args()
    a = json.loads(Path(args.ours).read_text(encoding="utf-8"))
    b = json.loads(Path(args.theirs).read_text(encoding="utf-8"))
    sent = {r["id"]: r for r in load_jsonl(args.export)}
    back = load_jsonl(args.adapted)
    out = {}

    print(f"(a) mode ours: returned {a['returned_rows']}, kept {a['kept']}, rejected {a['rejected']}")
    for k, v in a["rejected_by_reason"].items():
        print(f"      {k:<32}{v}")
    pcol = a["columns"]["prompt"]
    reworded = []
    for rec in back:
        p = rec.get(pcol) or rec.get("prompt")
        rid = rec.get("id")
        if rid in sent and p and p != sent[rid]["prompt"]:
            reworded.append((rid, header_text(sent[rid]["prompt"]), header_text(p)))
    head_only = sum(1 for rid, h0, h1 in reworded if h0 != h1)
    print(f"    prompts reworded: {pct(len(reworded), len(back))}; instruction text (before the HTML) differs in "
          f"{head_only}; reworded AND kept: {a.get('prompts_reworded_kept')}")
    ex = random.Random(SEED).sample(reworded, min(3, len(reworded)))
    for rid, h0, h1 in ex:
        print(f"\n    --- {rid}\n    OURS:   {h0.strip()!r}\n    THEIRS: {h1.strip()!r}")
    out["a"] = {"kept": a["kept"], "rejected": a["rejected_by_reason"], "reworded": len(reworded),
                "examples": [r[0] for r in ex]}

    rows = [r for r in b["per_row"] if "case_type" in r]
    rep = [r for r in rows if r["case_type"] != "gone"]
    gone = [r for r in rows if r["case_type"] == "gone"]
    theirs_sel = {}
    for r in rows:
        pred, _ = parse_output(r["completion_returned"])
        theirs_sel[r["id"]] = pred
    changed = [r for r in rep if theirs_sel[r["id"]] and theirs_sel[r["id"]]["selector"] != r["our_gold"]]
    invented = [r for r in gone if theirs_sel[r["id"]] and theirs_sel[r["id"]]["status"] != "gone"]
    sib_fail = [r for r in rows if r["result"] == "sibling_check_failed"]
    rejected = [r for r in rows if r["result"] != "ok"]
    ours_len = [len(r["our_gold"]) for r in rep]
    their_len = [len(theirs_sel[r["id"]]["selector"]) for r in rep
                 if theirs_sel[r["id"]] and theirs_sel[r["id"]]["selector"]]
    print(f"\n(b) mode theirs (statistics only): {len(rows)} matched rows")
    print(f"    selectors changed (repaired rows):   {pct(len(changed), len(rep))}")
    print(f"    rejected (all rows):                 {pct(len(rejected), len(rows))}")
    print(f"    invented selector on gone rows:      {pct(len(invented), len(gone))}")
    print(f"    sibling check failed (repaired rows): {pct(len(sib_fail), len(rep))}; of changed selectors: "
          f"{pct(len(sib_fail), len(changed))}")
    print(f"    median selector length: ours {statistics.median(ours_len)}, theirs {statistics.median(their_len)}")
    print("    rejections:", dict(Counter(r["result"] for r in rejected).most_common()))
    out["b"] = {"rows": len(rows), "changed": len(changed), "repaired_rows": len(rep), "rejected": len(rejected),
                "invented_on_gone": len(invented), "gone_rows": len(gone), "sibling_failed": len(sib_fail),
                "median_len_ours": statistics.median(ours_len), "median_len_theirs": statistics.median(their_len)}
    print("\n" + json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
