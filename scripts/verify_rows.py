r"""Independent check of a rows file: rebuild every SWDE row (and its siblings) from the stored recipe and
re-run the judge. Prints problems by kind; exit code 1 if there are any.

    .venv\Scripts\python scripts\verify_rows.py data\rows\swde_v1.jsonl
"""

from __future__ import annotations

import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from drift.build import gold_sibling_fraction, load_site, rebuild_siblings, single_values  # noqa: E402
from drift.changes import apply_recipe  # noqa: E402
from drift.console import utf8_stdout  # noqa: E402
from drift.judge import check, extract, normalise  # noqa: E402
from drift.schema import read_jsonl, validate  # noqa: E402
from drift.swde import find_sites  # noqa: E402


def main() -> int:
    utf8_stdout()
    rows = list(read_jsonl(sys.argv[1]))
    sites = find_sites(ROOT / "data" / "raw" / "swde")
    by = collections.defaultdict(list)
    for r in rows:
        by[(r.vertical, r.site)].append(r)
    prob = collections.Counter()
    for key, rs in sorted(by.items()):
        pages, gt = load_site(*key, sites[key])
        for r in rs:
            values = single_values(gt, r.field, pages)
            if values[r.page_id] != r.last_known_value:
                prob["last_known_mismatch"] += 1
            if not check(r.old_selector, pages[r.page_id], r.last_known_value):
                prob["old_not_ok_on_original"] += 1
            page = apply_recipe(pages[r.page_id], r.last_known_value, r.recipe)
            errs = validate(r, page.html)
            if errs:
                prob["validate:" + ",".join(errs)] += 1
            got = (extract(r.old_selector, page.html) or [None])[0]
            if r.case_type != "loud" and got != r.returned_value:
                prob["returned_mismatch"] += 1
            sibs = rebuild_siblings(pages, values, r.recipe, r.sibling_ids)
            if len(sibs) != r.sibling_n or r.sibling_n < 5:
                prob["sibling_count"] += 1
            if r.page_id in r.sibling_ids:
                prob["row_page_in_siblings"] += 1
            if r.case_type == "gone":
                # each sibling must have lost ITS OWN value (same rule as the builder)
                absent = sum(values[sid] not in normalise(s.tree.root.text(deep=True))
                             for sid, s in zip(r.sibling_ids, sibs)) / len(sibs)
                if absent < 0.8 or abs(absent - r.sibling_pass) > 1e-3:
                    prob["gone_sibling_check"] += 1
            else:
                f = gold_sibling_fraction(r.gold_selector, sibs)
                if abs(f - r.sibling_pass) > 1e-3:
                    prob["sibling_pass_differs"] += 1
                if f < 0.8:
                    prob["sibling_pass_below_0.8"] += 1
                if len(r.gold_selector) > 120:
                    prob["gold_too_long"] += 1
    ids = [r.id for r in rows]
    print("rows checked:", len(rows), "| duplicate ids:", len(ids) - len(set(ids)))
    sp = collections.defaultdict(set)
    for r in rows:
        sp[r.split].add((r.vertical, r.site))
    print("site overlap train/test:", sp["train"] & sp["test"], "train/val:", sp["train"] & sp["val"],
          "val/test:", sp["val"] & sp["test"])
    print("problems:", dict(prob) or "none")
    return 1 if prob else 0


if __name__ == "__main__":
    raise SystemExit(main())
