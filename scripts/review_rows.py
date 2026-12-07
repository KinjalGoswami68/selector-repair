r"""Compact human review of rows: key fields plus ~300 characters of snippet around the target.

    .venv\Scripts\python scripts\review_rows.py --real data\rows\wayback_pilot_v2.jsonl --n-real 12
        --synth data\rows\wayback_synth.jsonl --n-synth 6 --out data\rows\review_m5.md

Real rows: one per domain where possible, test and train mixed. Seeded, so the same files give the same review.
"""

from __future__ import annotations

import argparse
import html as html_lib
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from selectolax.lexbor import LexborHTMLParser  # noqa: E402

from drift.console import utf8_stdout  # noqa: E402
from drift.schema import read_jsonl  # noqa: E402

WINDOW = 300


def around(row) -> tuple[str, str]:
    """(~300 chars of snippet, where the window is centred)."""
    s = row.html_snippet
    pos, where = -1, "middle (target not found verbatim in the snippet)"
    if row.gold_selector:
        try:
            node = LexborHTMLParser(s).css_first(row.gold_selector)
        except Exception:
            node = None
        tries = ([node.html[:60]] if node is not None and node.html else []) + \
                [row.true_value or "", html_lib.escape(row.true_value or "")]
        for t in tries:
            if t and (pos := s.find(t)) >= 0:
                where = "around the gold target"
                break
    if pos < 0:
        pos = len(s) // 2
    a = max(0, pos - WINDOW // 2)
    text = s[a:a + WINDOW].replace("\n", " ")
    return ("…" if a else "") + text + ("…" if a + WINDOW < len(s) else ""), where


def pick_real(rows, n, seed=7):
    rng = random.Random(seed)
    rows = sorted(rows, key=lambda r: r.id)
    rng.shuffle(rows)
    by_dom = {}
    for r in rows:
        by_dom.setdefault(r.site, []).append(r)
    test = [d for d in by_dom if by_dom[d][0].split == "test"]
    train = [d for d in by_dom if by_dom[d][0].split != "test"]
    order, out = [], []
    while test or train:                       # alternate test / train domains
        for lst in (test, train):
            if lst:
                order.append(lst.pop(0))
    for d in order:
        if len(out) < n:
            out.append(by_dom[d][0])
    i = 1
    while len(out) < n and any(len(v) > i for v in by_dom.values()):   # second row per domain if needed
        out += [v[i] for v in by_dom.values() if len(v) > i][: n - len(out)]
        i += 1
    return out


def block(i, r) -> list[str]:
    snip, where = around(r)
    rule = f", label_rule {r.label_rule}" if r.label_rule else ""
    ops = ""
    if r.recipe:
        ops = f"\n- recipe: break {r.recipe['break']['op']} | noise {[x['op'] for x in r.recipe.get('noise', [])]}"
    return [f"### {i}. {r.site} / {r.field} ({r.case_type}, {r.lang}, {r.split}, {r.source}{rule})",
            f"- old ({r.old_selector_style}): `{r.old_selector}` -> returns now: "
            f"{'nothing' if r.returned_value is None else repr(r.returned_value)}",
            f"- last known: {r.last_known_value!r} | true: {r.true_value!r}",
            f"- gold ({r.gold_style}): `{r.gold_selector}` | target in snippet: {r.target_in_snippet}"
            f" | siblings: {r.sibling_n}{ops}",
            f"- url: {r.url}",
            f"- snippet ({len(r.html_snippet)} chars), ~{WINDOW} chars {where}:",
            "```html", snip, "```", ""]


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--n-real", type=int, default=12)
    ap.add_argument("--synth")
    ap.add_argument("--n-synth", type=int, default=6)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    md = ["# M5 row review\n"]
    real = list(read_jsonl(args.real))
    picked = pick_real(real, args.n_real)
    md.append(f"## {len(picked)} real Wayback rows (from {Path(args.real).name}, {len(real)} rows)\n")
    for i, r in enumerate(picked, 1):
        md += block(i, r)
    if args.synth and Path(args.synth).exists():
        syn = list(read_jsonl(args.synth))
        by_case = {}
        for r in sorted(syn, key=lambda r: r.id):
            by_case.setdefault(r.case_type, []).append(r)
        rng = random.Random(11)
        for v in by_case.values():
            rng.shuffle(v)
        chosen, seen_dom = [], set()
        while len(chosen) < args.n_synth and any(by_case.values()):
            for c in ("loud", "silent", "gone"):
                lst = by_case.get(c, [])
                while lst and len(chosen) < args.n_synth:
                    r = lst.pop(0)
                    if r.site not in seen_dom or len(seen_dom) >= len({x.site for x in syn}):
                        chosen.append(r)
                        seen_dom.add(r.site)
                        break
        md.append(f"## {len(chosen)} wayback_synth rows (from {Path(args.synth).name}, {len(syn)} rows)\n")
        for i, r in enumerate(chosen, 1):
            md += block(i, r)
    Path(args.out).write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {args.out}: {len(picked)} real + {len(md) and args.n_synth} synth requested")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
