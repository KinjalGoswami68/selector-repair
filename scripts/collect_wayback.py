r"""M5 pilot: real redesign cases from the Wayback Machine.

    .venv\Scripts\python scripts\collect_wayback.py --per-domain 15 --name wayback_pilot

For each domain in configs/wayback_domains.json:
  1. CDX: detail-page URLs captured 2018-2021 AND 2024-2026 (status 200, HTML), >= 730 days apart.
  2. Fetch both snapshots raw (id_ form), 1 request/second, everything cached in data/raw/wayback.
  3. Structured data (JSON-LD / microdata / Open Graph) -> values; each value only LOCATES the unique
     innermost element, independently in the old and in the new snapshot.
  4. Old selectors from the old snapshot (<= 2 styles); on the new snapshot: correct -> no_break,
     nothing -> loud, wrong text -> silent. No gone rows (cannot be verified automatically).
  5. Gold = shortest unique selector on the new snapshot; anchor picker + prune + Gate as for SWDE.
Safe to stop and rerun: every response is cached. Stops if the cache passes 500 MB.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from selectolax.lexbor import LexborHTMLParser  # noqa: E402

from drift.anchor import pick_anchor  # noqa: E402
from drift.build import target_in_snippet  # noqa: E402
from drift.console import utf8_stdout  # noqa: E402
from drift.judge import check, extract_parsed, normalise  # noqa: E402
from drift.prune import window_many  # noqa: E402
from drift.schema import GOLD_MAX_CHARS, Gate, Row, write_jsonl  # noqa: E402
from drift.selectors import STYLES, derive_selectors, shortest_first  # noqa: E402
from drift.wayback import CacheFull, Wayback, locate, structured_values  # noqa: E402

FL = "urlkey,timestamp,original,statuscode,mimetype"
CDX_LIMIT = 3000


def days_apart(a: str, b: str) -> int:
    return (datetime.strptime(b[:8], "%Y%m%d") - datetime.strptime(a[:8], "%Y%m%d")).days


def same_page(a: str, b: str) -> bool:
    """Same original URL, ignoring scheme, www., trailing slash and the Wayback prefix."""
    def norm(u):
        u = re.sub(r"^https?://web\.archive\.org/web/\d+(id_)?/", "", u)
        u = re.sub(r"^https?://(www\.)?", "", u.split("#")[0]).rstrip("/")
        return u.lower()
    return norm(a) == norm(b)


FILTERS = ["statuscode:200", "mimetype:text/html"]


def old_candidates(wb: Wayback, d: dict, cfg: dict) -> list[dict] | None:
    """Detail-page captures from the old period (one prefix query). None if the CDX server failed.
    A prefix query over the NEW period timed out (504 after 63 s, 5 Dec 2026), so the new capture is
    looked up per URL instead (new_capture)."""
    y0, y1 = cfg["old_years"]
    rows = wb.cdx(url=d["prefix"], matchType="prefix", **{"from": y0, "to": y1},
                  filter=FILTERS, collapse="urlkey", limit=str(CDX_LIMIT), fl=FL)
    if rows is None:
        return None
    rx = re.compile(d["detail_regex"])
    return [r for r in rows if "?" not in r["original"] and rx.search(r["original"])]


def new_capture(wb: Wayback, old: dict, cfg: dict) -> tuple[str | None, str]:
    """(new timestamp or None, reason). One small exact-URL CDX query: the earliest 200/HTML capture in
    the new period that is at least min_days_apart after the old one."""
    y0, y1 = cfg["new_years"]
    rows = wb.cdx(url=old["original"], **{"from": y0, "to": y1}, filter=FILTERS, limit="1", fl=FL)
    if rows is None:
        return None, "cdx_failed"
    if not rows:
        return None, "no_new_capture"
    ts = rows[0]["timestamp"]
    if days_apart(old["timestamp"], ts) < cfg["min_days_apart"]:
        return None, "too_close_in_time"
    return ts, "ok"


def pick_old_selectors(tree, target) -> list[tuple[str, str]]:
    """At most 2 styles; within a style the shortest. Style order as STYLES (id, attribute, class, path)."""
    best = {}
    for style, sel in derive_selectors(tree, target):
        if style not in best or len(sel) < len(best[style]):
            best[style] = sel
    return [(s, best[s]) for s in STYLES if s in best][:2]


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser(description="Wayback pilot")
    ap.add_argument("--per-domain", type=int, default=15)
    ap.add_argument("--domains", nargs="*", help="only these domains")
    ap.add_argument("--lookup-factor", type=int, default=3,
                    help="look up at most per_domain x this many old URLs for a new capture")
    ap.add_argument("--name", default="wayback_pilot")
    ap.add_argument("--budget", type=int, default=6000)
    args = ap.parse_args()
    cfg = json.loads((ROOT / "configs" / "wayback_domains.json").read_text(encoding="utf-8"))
    wb = Wayback(ROOT / "data" / "raw" / "wayback")
    gate = Gate()
    started = time.time()
    rows: list[Row] = []
    per_domain: dict[str, Counter] = defaultdict(Counter)
    per_field: dict[tuple, Counter] = defaultdict(Counter)
    stopped = None
    try:
        for d in cfg["domains"]:
            dom = d["domain"]
            if args.domains and dom not in args.domains:
                continue
            split = "test" if d["role"] == "real_test" else "train"
            c = per_domain[dom]
            olds = old_candidates(wb, d, cfg)
            if olds is None:
                c["cdx_failed_old_listing"] += 1
                print(f"{dom}: {dict(c)}", flush=True)
                continue
            c["old_detail_urls_in_cdx"] = len(olds)
            random.Random(dom).shuffle(olds)
            for old in olds[: args.per_domain * args.lookup_factor]:
                if c["urls_tried"] >= args.per_domain:
                    break
                c["new_lookups"] += 1
                ts_new, why = new_capture(wb, old, cfg)
                if ts_new is None:
                    c[f"lookup_{why}"] += 1
                    continue
                url, ts_old = old["original"], old["timestamp"]
                c["urls_tried"] += 1
                st_o, old_html, fin_o = wb.snapshot(ts_old, url)
                st_n, new_html, fin_n = wb.snapshot(ts_new, url)
                if st_o != 200 or st_n != 200 or not old_html or not new_html:
                    c["snapshot_fetch_failed"] += 1
                    continue
                if not (same_page(fin_o, url) and same_page(fin_n, url)):
                    c["snapshot_redirected_elsewhere"] += 1
                    continue
                c["both_fetched"] += 1
                sd_old, sd_new = structured_values(old_html), structured_values(new_html)
                common = sorted(set(sd_old) & set(sd_new))
                if not common:
                    c["no_structured_data_in_both"] += 1
                    continue
                c["structured_data_in_both"] += 1
                old_tree, new_tree = LexborHTMLParser(old_html), LexborHTMLParser(new_html)
                for f in common:
                    fc = per_field[(dom, f)]
                    fc["pages"] += 1
                    t_old = locate(old_tree, f, sd_old[f][0])
                    t_new = locate(new_tree, f, sd_new[f][0])
                    if t_old is None or t_new is None:
                        fc["target_not_unique_in_both"] += 1
                        continue
                    fc["target_in_both"] += 1
                    c["field_targets_in_both"] += 1
                    old_text, new_text = normalise(t_old.text(deep=True)), normalise(t_new.text(deep=True))
                    for style, old_sel in pick_old_selectors(old_tree, t_old):
                        values = extract_parsed(old_sel, new_tree) or []
                        if values and values[0] == new_text:
                            fc["no_break"] += 1
                            continue
                        case = "silent" if values else "loud"
                        fc[case] += 1
                        anchors = pick_anchor(new_html, f, old_sel, old_text)
                        snippet, kept = window_many(anchors.tree, anchors.nodes, args.budget)
                        inside = target_in_snippet(new_html, t_new, anchors.tree, kept)
                        fc["recall_total"] += 1
                        fc["recall_inside"] += inside
                        if not inside and split != "test":
                            fc["target_not_in_snippet_excluded"] += 1
                            continue
                        golds = [g for g in shortest_first(derive_selectors(new_tree, t_new)) if len(g[1]) <= GOLD_MAX_CHARS]
                        fit = [g for g in golds if not inside or check(g[1], snippet, new_text)]
                        if not fit:
                            fc["no_gold"] += 1
                            continue
                        gold_style, gold = fit[0]
                        rid = hashlib.sha1(f"{url}|{f}|{old_sel}".encode()).hexdigest()[:10]
                        row = Row(
                            id=f"wb-{dom}-{f}-{rid}", source="wayback", site=dom, lang=d["lang"], field=f,
                            old_selector=old_sel, case_type=case, returned_value=values[0] if values else None,
                            last_known_value=old_text, true_value=new_text, html_snippet=snippet,
                            gold_status="repaired", gold_selector=gold, change_types=["real_redesign"], split=split,
                            vertical=d["category"], old_selector_style=style, gold_style=gold_style,
                            target_in_snippet=inside, url=url, old_timestamp=ts_old, new_timestamp=ts_new,
                        )
                        if gate.admit(row, new_html):
                            rows.append(row)
                            fc["rows"] += 1
                print(f"  {dom:<30} {url[:70]}  req {wb.requests}  rows {len(rows)}", flush=True)
            print(f"{dom}: {dict(c)}", flush=True)
    except CacheFull as exc:
        stopped = f"STOPPED: {exc}. Ask the owner before going on."
        print(stopped)
    except KeyboardInterrupt:
        stopped = "STOPPED by keyboard; rerun resumes from the cache"

    out_dir = ROOT / "data" / "rows"
    write_jsonl(rows, out_dir / f"{args.name}.jsonl")
    keys = ("no_break", "loud", "silent", "rows", "recall_inside", "recall_total")
    report = {
        "stopped": stopped,
        "requests": wb.requests, "cache_hits": wb.cache_hits, "backoffs": wb.backoffs,
        "cache_mb": round(wb.cache_bytes / 1e6, 1), "seconds": round(time.time() - started, 1),
        "rows": len(rows), "gate": gate.summary(),
        "case_mix": dict(Counter(r.case_type for r in rows)),
        "rows_per_split": dict(Counter(r.split for r in rows)),
        "rows_per_lang": dict(Counter(r.lang for r in rows)),
        "value_changed_share": round(sum(r.true_value != r.last_known_value for r in rows) / max(len(rows), 1), 4),
        "gold_chars": {"median": statistics.median(len(r.gold_selector) for r in rows),
                       "max": max(len(r.gold_selector) for r in rows)} if rows else {},
        "totals": {k: sum(fc[k] for fc in per_field.values()) for k in keys},
        "per_domain": {dom: dict(c) for dom, c in per_domain.items()},
        "per_field": {f"{dom}/{f}": dict(fc) for (dom, f), fc in sorted(per_field.items())},
    }
    (out_dir / f"{args.name}_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("per_field",)}, indent=2, ensure_ascii=False))

    picked = random.Random(7).sample(rows, min(10, len(rows)))
    md = [f"# Wayback pilot preview: {len(picked)} real redesign cases\n",
          "Old and new are real archived snapshots of the same URL. Refetch: "
          "https://web.archive.org/web/<timestamp>id_/<url>\n"]
    for r in picked:
        md += [f"## {r.id}  ({r.case_type}, {r.lang}, split {r.split})\n",
               f"- url: {r.url}",
               f"- old snapshot: {r.old_timestamp[:8]}  new snapshot: {r.new_timestamp[:8]}",
               f"- field: `{r.field}`",
               f"- old selector ({r.old_selector_style}): `{r.old_selector}`",
               f"- returns on the new page: {'nothing' if r.returned_value is None else repr(r.returned_value)}",
               f"- last known value: {r.last_known_value!r}",
               f"- true value: {r.true_value!r}",
               f"- gold ({r.gold_style}): `{r.gold_selector}`",
               f"- target in snippet: {r.target_in_snippet}",
               f"- snippet ({len(r.html_snippet)} chars):\n", "```html", r.html_snippet, "```\n"]
    (out_dir / f"preview_{args.name}.md").write_text("\n".join(md), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
