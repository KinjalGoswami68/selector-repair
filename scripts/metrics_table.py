r"""The locked-metrics table (owner, 9 Dec 2026) from data/eval/<system>__<set>.json. Reads scores only.

    .venv\Scripts\python scripts\metrics_table.py [--systems keep_old text_search ...] [--out data\eval\locked_metrics.md]

PRIMARY: accuracy on test_real_v1 and on test_swde_v1, always SEPARATE (never pooled). Next to them: the
value_changed=yes slice, accuracy by case type, the false-repair rate on gone rows, and (owner, 10 Dec 2026)
accuracy by language. A system without a file for a set shows "n/a".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from drift.console import utf8_stdout  # noqa: E402

EVAL = ROOT / "data" / "eval"
SETS = ("test_real_v1", "test_swde_v1")
SYSTEMS = ("keep_old", "text_search", "qwen35_4b_untuned", "qwen35_4b_lora_v1", "qwen35_4b_lora_v2",
           "qwen35_9b_untuned", "qwen35_9b_lora_v2",
           "text_search_then_qwen35_4b_untuned", "text_search_then_qwen35_4b_lora_v1",
           "text_search_then_qwen35_4b_lora_v2",
           # verify-and-pick (locked 10 Dec 2026): top-4 beams, first unique non-empty match on the full page
           "qwen35_4b_untuned_verify", "qwen35_4b_lora_v1_verify", "text_search_then_qwen35_4b_lora_v1_verify",
           "qwen35_4b_lora_v2_verify", "text_search_then_qwen35_4b_lora_v2_verify")
PICK_STATS = ("qwen35_4b_untuned", "qwen35_4b_lora_v1", "qwen35_4b_lora_v2")


def load(system: str, test: str) -> dict | None:
    p = EVAL / f"{system}__{test}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def cell(x: dict | None) -> str:
    if not x or not x.get("n"):
        return "n/a"
    return f"{x['pass']}/{x['n']} ({100 * x['pass'] / x['n']:.1f}%)"


def tables(systems) -> str:
    out = []
    for test in SETS:
        res = {s: load(s, test) for s in systems}
        any_r = next((r for r in res.values() if r), None)
        if any_r is None:
            continue
        cases = sorted({c for r in res.values() if r for c in r["by_case_type"]})
        langs = sorted({lang for r in res.values() if r for lang in r["by_lang"]},
                       key=lambda lang: -any_r["by_lang"].get(lang, {}).get("n", 0))
        head = ["system", "accuracy (PRIMARY)", "value_changed=yes"] + [f"case {c}" for c in cases] + \
               ["gone false-repair"]
        out += [f"## {test}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for s, r in res.items():
            if r is None:
                out.append(f"| {s} | " + " | ".join(["n/a"] * (len(head) - 1)) + " |")
                continue
            fr = r.get("false_repair_rate_on_gone")
            out.append("| " + " | ".join([s, cell(r["overall"]), cell(r["by_value_changed"].get("yes"))] +
                                         [cell(r["by_case_type"].get(c)) for c in cases] +
                                         ["n/a (no gone rows)" if fr is None else f"{fr:.2f}"]) + " |")
        out += ["", f"By language ({test})", "", "| system | " + " | ".join(langs) + " |",
                "|" + "---|" * (len(langs) + 1)]
        for s, r in res.items():
            out.append(f"| {s} | " + " | ".join(cell(r["by_lang"].get(lang)) if r else "n/a" for lang in langs) + " |")
        out.append("")
    stats = {m: json.loads(p.read_text(encoding="utf-8")) for m in PICK_STATS
             if (p := EVAL / f"{m}_verify_pick_stats.json").exists()}
    if stats:
        out += ["## verify-and-pick: how often the pick was NOT the top beam", "",
                "| model | " + " | ".join(SETS) + " |", "|" + "---|" * (len(SETS) + 1)]
        for m, st in stats.items():
            out.append(f"| {m} | " + " | ".join(f"{st[t]['pick_not_top']}/{st[t]['rows']}" if t in st else "n/a"
                                                for t in SETS) + " |")
        out.append("")
    return "\n".join(out)


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=list(SYSTEMS))
    ap.add_argument("--out", default=str(EVAL / "locked_metrics.md"))
    args = ap.parse_args()
    text = tables(args.systems)
    Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
