r"""Print SWDE page counts, fields and usable yield per vertical and site; save to data/swde_stats.json.

Usage (PowerShell, from the project root):
    .venv\Scripts\python scripts\swde_stats.py                       # all pages, all CPU cores
    .venv\Scripts\python scripts\swde_stats.py --max-pages-per-site 50
    .venv\Scripts\python scripts\swde_stats.py --root tests\fixtures\swde --out data\swde_stats_fixture.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from drift.console import utf8_stdout  # noqa: E402
from drift.swde import find_sites, site_stats  # noqa: E402


def _sum(rows: list[dict]) -> dict:
    """Add up per-site field counts into totals for a vertical or for everything."""
    keys = ("pages_with_value", "multi_value_skipped", "pages_used", "present",
            "unique_innermost", "unique_literal", "values_total", "values_decoded")
    tot = {k: sum(f[k] for r in rows for f in r["fields"].values()) for k in keys}
    n = tot["pages_used"]
    tot["yield_innermost"] = round(tot["unique_innermost"] / n, 4) if n else 0.0
    tot["yield_literal"] = round(tot["unique_literal"] / n, 4) if n else 0.0
    tot["pages"] = sum(r["pages"] for r in rows)
    tot["sites"] = len(rows)
    return tot


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(ROOT / "data" / "raw" / "swde"))
    ap.add_argument("--out", default=str(ROOT / "data" / "swde_stats.json"))
    ap.add_argument("--max-pages-per-site", type=int, default=None, help="default: all pages")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    sites = find_sites(args.root)
    if not sites:
        print(f"No SWDE sites found under {args.root}")
        return 1
    started = time.time()
    jobs = [(v, s, info, args.max_pages_per_site) for (v, s), info in sorted(sites.items())]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(site_stats, *zip(*jobs)))

    print(f"{'vertical':<11}{'site':<17}{'pages':>6}  per field: OFFICIAL yield (innermost) / literal  (n = single-value pages used)")
    by_vertical: dict[str, list[dict]] = {}
    for r in results:
        by_vertical.setdefault(r["vertical"], []).append(r)
        notes = []
        if r["missing_pages_dir"]:
            notes.append("NO PAGE FOLDER")
        if r["pages_without_header"]:
            notes.append(f"{r['pages_without_header']} pages without <base> header")
        if set(r["encodings"]) - {"utf-8"}:
            notes.append(f"encodings {r['encodings']}")
        fields = "  ".join(
            f"{f} {c['yield_innermost']:.0%}/{c['yield_literal']:.0%} (n={c['pages_used']})"
            for f, c in r["fields"].items()
        )
        print(f"{r['vertical']:<11}{r['site']:<17}{r['pages']:>6}  {fields}  {'; '.join(notes)}")

    print("\nPer vertical (all fields pooled):")
    verticals = {v: _sum(rows) for v, rows in sorted(by_vertical.items())}
    for v, t in verticals.items():
        print(f"  {v:<11} sites {t['sites']:>2}  pages {t['pages']:>6}  "
              f"yield innermost {t['yield_innermost']:.1%}  literal {t['yield_literal']:.1%}  "
              f"present {t['present'] / max(t['pages_used'], 1):.1%}  "
              f"multi-value pages skipped {t['multi_value_skipped']:,}  values decoded {t['values_decoded']:,}")
    overall = _sum(results)
    print(f"  {'ALL':<11} sites {overall['sites']:>2}  pages {overall['pages']:>6}  "
          f"yield innermost {overall['yield_innermost']:.1%}  literal {overall['yield_literal']:.1%}")
    print(f"\nField-pages with a value: {overall['pages_with_value']:,}; skipped because the field had more than "
          f"one value: {overall['multi_value_skipped']:,}; used: {overall['pages_used']:,}")
    print(f"Ground-truth values changed by HTML-code decoding: {overall['values_decoded']:,} "
          f"of {overall['values_total']:,} (all pages in the ground-truth files, not only extracted ones)")

    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "root": str(args.root),
        "max_pages_per_site": args.max_pages_per_site,
        "seconds": round(time.time() - started, 1),
        "definitions": {
            "yield_innermost": "OFFICIAL. Over single-value pages: the value is the full normalised text "
                               "of exactly one innermost element (an element with no child of the same text)",
            "yield_literal": "same, but counting every element (wrappers with identical text count too)",
            "present": "the value is the full normalised text of at least one element",
            "multi_value_skipped": "pages where the field has more than one ground-truth value; not used",
            "values_decoded": "ground-truth values changed by html.unescape (e.g. &amp; -> &)",
        },
        "overall": overall,
        "verticals": verticals,
        "sites": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {args.out}  ({out['seconds']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
