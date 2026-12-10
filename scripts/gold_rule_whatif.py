r"""What-if (READ-ONLY, builds nothing): how many train_export_v2 golds would a "specific over short" rule change?

    .venv\Scripts\python scripts\gold_rule_whatif.py

For every v2 training row with a gold selector:
  1. rebuild the full redesigned page (drift.adapted.FullPages: SWDE recipe / cached Wayback snapshot + recipe) and
     find the target as the gold's unique match;
  2. candidates = drift.selectors.derive_selectors on that page (the same generator the builder uses), kept only if
     they pass today's gold checks: <= 120 chars, no hashed names, unique + correct on the full page AND on the
     snippet, and (when the row has siblings) a unique match of each sibling's own value on >= 80% of them;
  3. today's pick = shortest_first (as built; the stored gold is reported if it differs, e.g. episode-shared golds);
     rule S pick = the shortest candidate that is SPECIFIC, else today's pick. SPECIFIC = the selector has a
     combinator (an ancestor step: "a b" or "a > b"), or its single compound joins a tag or a second token to a
     class / attribute ("span.price", ".a.b", "a[data-x]"), or it is an id ("#x": unique by definition).
     A bare ".class", "[attr]" or "tag" is NOT specific. Variant S2: also accept a bare [data-testid="..."].
Writes data/eval/gold_rule_whatif.json (counts + examples) and prints a summary. Episode-level sharing of one gold
across an episode's rows is NOT re-simulated: counts are per row.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from selectolax.lexbor import LexborHTMLParser  # noqa: E402

from drift.adapted import FullPages, sibling_fraction  # noqa: E402
from drift.console import utf8_stdout  # noqa: E402
from drift.judge import check, check_parsed  # noqa: E402
from drift.selectors import derive_selectors, page_is_styled, selector_has_hashed, shortest_first  # noqa: E402
from export_train import V2_EXTRA, candidates  # noqa: E402

ROWS = ROOT / "data" / "rows"
MAX_CHARS = 120
SIB_MIN = 0.8


def is_specific(sel: str, testid_ok: bool = False) -> bool:
    """testid_ok: variant S2, a bare [data-testid="..."] counts as specific (test ids are meant to be unique)."""
    s = sel.strip()
    if testid_ok and re.fullmatch(r'\[data-testid="[^"]*"\]', s):
        return True
    if re.search(r"\s|>|\+|~", re.sub(r"\[[^\]]*\]", "", s)):       # a combinator outside attribute values
        return True
    if re.fullmatch(r"#[-\w]+", s):
        return True
    tokens = re.findall(r"^[a-zA-Z][\w-]*|\.[-\w]+|#[-\w]+|\[[^\]]+\]|:[-\w]+(?:\([^)]*\))?", s)
    return len(tokens) >= 2


def main() -> int:
    utf8_stdout()
    ids = {json.loads(x)["id"] for x in (ROWS / "train_export_v2.jsonl").read_text(encoding="utf-8").splitlines()
           if x.strip()}
    rows = [r for r in candidates(extra=V2_EXTRA)[0] if r.id in ids and r.gold_selector]
    fp = FullPages(ROOT / "data" / "raw" / "swde", ROOT / "data" / "raw" / "wayback",
                   [ROWS / "wayback_pilot_v2_labels.jsonl", ROWS / "wayback_rating_labels.jsonl"])
    c = Counter()
    by_source, examples, lens_now, lens_s = Counter(), [], [], []
    for n, r in enumerate(rows, 1):
        html = fp(r)
        if html is None:
            c["page_unavailable"] += 1
            continue
        tree = LexborHTMLParser(html)
        hits = tree.css(r.gold_selector)
        if len(hits) != 1:
            c["stored_gold_not_unique_on_rebuilt_page"] += 1
            continue
        styled = page_is_styled(html)
        sibs = fp.siblings(r) if r.sibling_ids else []
        pool = []
        for style, g in derive_selectors(tree, hits[0], r.true_value):
            if len(g) > MAX_CHARS or selector_has_hashed(g, styled):
                continue
            if not check_parsed(g, tree, r.true_value, unique=True) or not check(g, r.html_snippet, r.true_value,
                                                                                 unique=True):
                continue
            if sibs and sibling_fraction(g, sibs) < SIB_MIN:
                continue
            pool.append((style, g))
        if not pool:
            c["no_candidate_passes_today"] += 1
            continue
        ranked = shortest_first(pool)
        now = ranked[0][1]
        spec = [g for _, g in ranked if is_specific(g)]
        new = spec[0] if spec else now
        spec2 = [g for _, g in ranked if is_specific(g, testid_ok=True)]
        new2 = spec2[0] if spec2 else now
        c["would_change_S2_testid_ok"] += new2 != now
        c["rows_checked"] += 1
        c["stored_gold_is_today_shortest"] += now == r.gold_selector
        c["today_pick_specific"] += is_specific(now)
        c["no_specific_candidate"] += not spec
        if new != now:
            c["would_change"] += 1
            by_source[r.source] += 1
            if len(examples) < 12:
                examples.append({"id": r.id, "field": r.field, "today": now, "rule_S": new})
        lens_now.append(len(now))
        lens_s.append(len(new))
        if n % 200 == 0:
            print(f"  {n}/{len(rows)} rows, would change so far {c['would_change']}", flush=True)
    stored_bare = sum(not is_specific(r.gold_selector) for r in rows)
    out = {"v2_rows_with_gold": len(rows), "stored_golds_not_specific": stored_bare, "counts": dict(c),
           "would_change_by_source": dict(by_source),
           "median_gold_chars": {"today": statistics.median(lens_now) if lens_now else None,
                                 "rule_S": statistics.median(lens_s) if lens_s else None},
           "examples": examples}
    (ROOT / "data" / "eval" / "gold_rule_whatif.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n",
                                                                  encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
