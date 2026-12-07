r"""M5: real redesign cases from the Wayback Machine.

    pilot replay, cache only : .venv\Scripts\python scripts\collect_wayback.py --offline --name wayback_pilot_v2
    run 2 (network)          : .venv\Scripts\python scripts\collect_wayback.py --plan configs\wayback_run2.json
                                   --sample spread --cap-per-field 12 --name wayback_run2 --log data\rows\wayback_run2.log
    run 2 labelling (cache)  : same command plus --offline (scripts/watch_wayback.py runs it by itself)

For each domain:
  1. Old-period listing (CDX). Modes: "full" = one prefix query 2018-2021 (the pilot query); "per_year" = one
     small query per year, each tried once (owner rule D for listings that failed); "probe" = ONE small query
     (new candidate domains; failure or empty -> skip the domain at once).
  2. Per old URL, an exact-URL CDX query for its first 2024-2026 capture >= 730 days later.
  3. Fetch both snapshots raw (id_ form), 1 request/second, everything cached in data/raw/wayback.
  4. Structured data gives each field's value; drift.wayback.find_target locates the element independently
     in the old and the new page under the label rules (unique / h1 / itemprop; owner rules B, C).
  5. Old selectors from the old page (<= 2 styles; hashed names allowed, owner rule A). On the new page:
     correct -> no_break (counted only), nothing -> loud, wrong -> silent. No gone rows.
  6. Gold = shortest unique NON-hashed selector on the new page (<= 120 chars); anchor picker + prune + Gate.
Every response is cached, so a stopped run resumes; --offline replays from the cache with no requests.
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
from drift.selectors import STYLES, allow_hashed, derive_selectors, selector_has_hashed, shortest_first  # noqa: E402
from drift.wayback import CacheFull, Wayback, find_target, structured_values  # noqa: E402

FL = "urlkey,timestamp,original,statuscode,mimetype"
FILTERS = ["statuscode:200", "mimetype:text/html"]
CDX_LIMIT = 3000          # "full" listing (pilot)
YEAR_LIMIT = 500          # "per_year" listing, per year
PROBE_YEAR, PROBE_LIMIT = "2019", 1000


def days_apart(a: str, b: str) -> int:
    return (datetime.strptime(b[:8], "%Y%m%d") - datetime.strptime(a[:8], "%Y%m%d")).days


def same_page(a: str, b: str) -> bool:
    """Same original URL, ignoring scheme, www., trailing slash and the Wayback prefix."""
    def norm(u):
        u = re.sub(r"^https?://web\.archive\.org/web/\d+(id_)?/", "", u)
        u = re.sub(r"^https?://(www\.)?", "", u.split("#")[0]).rstrip("/")
        return u.lower()
    return norm(a) == norm(b)


def old_listing(wb: Wayback, d: dict, cfg: dict, mode: str) -> tuple[list[dict] | None, str]:
    """Old-period detail-page captures, and what happened. None = the listing failed."""
    def query(y0, y1, limit, retries=None):
        return wb.cdx(retries=retries, url=d["prefix"], matchType="prefix", **{"from": y0, "to": y1},
                      filter=FILTERS, collapse="urlkey", limit=str(limit), fl=FL)

    if mode == "full":
        rows, why = query(*cfg["old_years"], CDX_LIMIT), "full"
    elif mode == "probe":
        rows, why = query(PROBE_YEAR, PROBE_YEAR, PROBE_LIMIT, retries=1), "probe"
    elif mode == "per_year":
        y0, y1 = (int(y) for y in cfg["old_years"])
        parts = [query(str(y), str(y), YEAR_LIMIT, retries=1) for y in range(y0, y1 + 1)]
        ok = [p for p in parts if p is not None]
        rows = None if not ok else [r for p in ok for r in p]
        why = f"per_year_{len(ok)}_of_{len(parts)}_ok"
    else:
        raise ValueError(mode)
    if rows is None:
        return None, why
    rx = re.compile(d["detail_regex"])
    seen, out = set(), []
    for r in rows:
        if "?" not in r["original"] and rx.search(r["original"]) and r["urlkey"] not in seen:
            seen.add(r["urlkey"])
            out.append(r)
    return out, why


def new_capture(wb: Wayback, old: dict, cfg: dict) -> tuple[str | None, str]:
    """(new timestamp or None, reason). One small exact-URL CDX query: the earliest 200/HTML capture in
    the new period. A prefix query over 2024-2026 timed out (504 after 63 s, 5 Dec 2026)."""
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


def order_candidates(olds: list[dict], dom: str, sample: str, n: int) -> list[dict]:
    """shuffle = the pilot's order (seeded by domain); spread = n URLs evenly spaced over the sorted
    listing, so the sample is not the first ones alphabetically (owner, run 2)."""
    if sample == "shuffle":
        out = list(olds)
        random.Random(dom).shuffle(out)
        return out[:n]
    srt = sorted(olds, key=lambda r: r["urlkey"])
    if len(srt) <= n:
        return srt
    return [srt[int((i + 0.5) * len(srt) / n)] for i in range(n)]


def pick_old_selectors(tree, target) -> list[tuple[str, str]]:
    """At most 2 styles; within a style the shortest. Hashed names allowed for OLD selectors (rule A)."""
    best = {}
    with allow_hashed():
        pairs = derive_selectors(tree, target)
    for style, sel in pairs:
        if style not in best or len(sel) < len(best[style]):
            best[style] = sel
    return [(s, best[s]) for s in STYLES if s in best][:2]


def combined_rule(old_rule: str, new_rule: str) -> str:
    rules = {old_rule, new_rule}
    return "h1" if "h1" in rules else "itemprop" if "itemprop" in rules else "unique"


def load_plan(args, cfg: dict) -> list[tuple[dict, int, str]]:
    """(domain config, URLs to try, listing mode) in run order."""
    by_name = {d["domain"]: d for d in cfg["domains"]}
    if args.plan:
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        return [(by_name[p["domain"]], p["urls"], p["listing"]) for p in plan["domains"]]
    doms = [d for d in cfg["domains"] if not d.get("added")]          # the pilot's 31 domains
    if args.domains:
        doms = [d for d in doms if d["domain"] in args.domains]
    return [(d, args.per_domain, "full") for d in doms]


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser(description="Wayback collector")
    ap.add_argument("--per-domain", type=int, default=15)
    ap.add_argument("--domains", nargs="*", help="only these domains (pilot mode)")
    ap.add_argument("--plan", help="JSON plan: domains in order with urls and listing mode")
    ap.add_argument("--lookup-factor", type=int, default=3,
                    help="look up at most urls x this many old URLs for a new capture")
    ap.add_argument("--sample", choices=("shuffle", "spread"), default="shuffle")
    ap.add_argument("--cap-per-field", type=int, default=0, help="max rows per (domain, field); 0 = no cap")
    ap.add_argument("--offline", action="store_true", help="cache only, no network requests")
    ap.add_argument("--log", help="append a progress line every 50 requests to this file")
    ap.add_argument("--name", default="wayback_pilot")
    ap.add_argument("--budget", type=int, default=6000)
    args = ap.parse_args()
    cfg = json.loads((ROOT / "configs" / "wayback_domains.json").read_text(encoding="utf-8"))
    wb = Wayback(ROOT / "data" / "raw" / "wayback", offline=args.offline)
    gate = Gate()
    started = time.time()
    rows: list[Row] = []
    labels: list[dict] = []
    per_domain: dict[str, Counter] = defaultdict(Counter)
    per_field: dict[tuple, Counter] = defaultdict(Counter)
    state = {"domain": ""}
    log_path = Path(args.log) if args.log else None

    def progress(w: Wayback) -> None:
        if log_path and w.requests % 50 == 0:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] requests {w.requests}  backoffs {w.backoffs}  "
                        f"cache {w.cache_bytes / 1e6:.1f} MB  domain {state['domain']}  rows {len(rows)}\n")
    wb.on_request = progress

    def label_pair(dom, d, split, url, ts_old, ts_new, old_html, new_html, sd_old, sd_new, common, c):
        """Label one (old, new) snapshot pair: every common field -> counters and rows."""
        old_tree, new_tree = LexborHTMLParser(old_html), LexborHTMLParser(new_html)
        for f in common:
            fc = per_field[(dom, f)]
            fc["pages"] += 1
            t_old, r_old = find_target(old_tree, f, sd_old[f][0])
            t_new, r_new = find_target(new_tree, f, sd_new[f][0])
            if t_new is not None:
                labels.append({"domain": dom, "role": d["role"], "lang": d["lang"], "category": d["category"],
                               "url": url, "old_timestamp": ts_old, "new_timestamp": ts_new, "field": f,
                               "new_text": normalise(t_new.text(deep=True)), "new_rule": r_new})
            if t_old is None or t_new is None:
                fc["target_not_found_in_both"] += 1
                if t_old is None:
                    fc[f"old_{r_old}"] += 1
                if t_new is None:
                    fc[f"new_{r_new}"] += 1
                continue
            rule = combined_rule(r_old, r_new)
            fc["target_in_both"] += 1
            fc[f"rule_{rule}"] += 1
            c["field_targets_in_both"] += 1
            old_text, new_text = normalise(t_old.text(deep=True)), normalise(t_new.text(deep=True))
            for style, old_sel in pick_old_selectors(old_tree, t_old):
                values = extract_parsed(old_sel, new_tree) or []
                if values and values[0] == new_text:
                    fc["no_break"] += 1
                    continue
                case = "silent" if values else "loud"
                fc[case] += 1
                if args.cap_per_field and fc["rows"] >= args.cap_per_field:
                    fc["capped"] += 1
                    continue
                anchors = pick_anchor(new_html, f, old_sel, old_text)
                snippet, kept = window_many(anchors.tree, anchors.nodes, args.budget)
                inside = target_in_snippet(new_html, t_new, anchors.tree, kept)
                fc["recall_total"] += 1
                fc["recall_inside"] += inside
                if not inside and split != "test":
                    fc["target_not_in_snippet_excluded"] += 1
                    continue
                golds = [g for g in shortest_first(derive_selectors(new_tree, t_new))
                         if len(g[1]) <= GOLD_MAX_CHARS and not selector_has_hashed(g[1])]
                fit = [g for g in golds if not inside or check(g[1], snippet, new_text)]
                if not fit:
                    fc["no_unhashed_gold_within_120"] += 1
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
                    label_rule=rule,
                )
                if gate.admit(row, new_html):
                    rows.append(row)
                    fc["rows"] += 1


    stopped = None
    try:
        for d, n_urls, mode in load_plan(args, cfg):
            dom = d["domain"]
            state["domain"] = dom
            split = "test" if d["role"] == "real_test" else "train"
            c = per_domain[dom]
            c["listing_mode"] = mode
            olds, why = old_listing(wb, d, cfg, mode)
            c["listing_result"] = why
            if olds is None:
                c["listing_failed_dropped" if mode != "full" else "cdx_failed_old_listing"] += 1
                print(f"{dom}: {dict(c)}", flush=True)
                continue
            c["old_detail_urls_in_cdx"] = len(olds)
            if not olds and mode == "probe":
                c["probe_empty_skipped"] += 1
            for old in order_candidates(olds, dom, args.sample, n_urls * args.lookup_factor):
                if c["urls_tried"] >= n_urls:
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
                try:
                    label_pair(dom, d, split, url, ts_old, ts_new, old_html, new_html, sd_old, sd_new, common, c)
                except CacheFull:
                    raise
                except Exception as exc:      # unattended run: count and go on
                    c[f"page_error_{type(exc).__name__}"] += 1
                print(f"  {dom:<30} {url[:70]}  req {wb.requests}  rows {len(rows)}", flush=True)
            print(f"{dom}: {dict(c)}", flush=True)
    except CacheFull as exc:
        stopped = f"STOPPED: {exc}. Ask the owner before going on."
        print(stopped)
    except KeyboardInterrupt:
        stopped = "STOPPED by keyboard; rerun resumes from the cache"

    out_dir = ROOT / "data" / "rows"
    write_jsonl(rows, out_dir / f"{args.name}.jsonl")
    with (out_dir / f"{args.name}_labels.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for lab in labels:
            fh.write(json.dumps(lab, ensure_ascii=False) + "\n")
    test_rows = [r for r in rows if r.split == "test"]
    keys = ("no_break", "loud", "silent", "rows", "recall_inside", "recall_total")
    report = {
        "stopped": stopped, "offline": args.offline, "offline_misses": wb.offline_misses,
        "requests": wb.requests, "cache_hits": wb.cache_hits, "backoffs": wb.backoffs,
        "cache_mb": round(wb.cache_bytes / 1e6, 1), "seconds": round(time.time() - started, 1),
        "rows": len(rows), "gate": gate.summary(),
        "case_mix": dict(Counter(r.case_type for r in rows)),
        "rows_per_split": dict(Counter(r.split for r in rows)),
        "rows_per_lang": dict(Counter(r.lang for r in rows)),
        "label_rule": dict(Counter(r.label_rule for r in rows)),
        "test": {"rows": len(test_rows), "usable_rows_target_in_snippet": sum(bool(r.target_in_snippet) for r in test_rows),
                 "domains": sorted({r.site for r in test_rows}), "languages": dict(Counter(r.lang for r in test_rows))},
        "hashed_golds_remaining": sum(selector_has_hashed(r.gold_selector) for r in rows),
        "value_changed_share": round(sum(r.true_value != r.last_known_value for r in rows) / max(len(rows), 1), 4),
        "gold_chars": {"median": statistics.median(len(r.gold_selector) for r in rows),
                       "max": max(len(r.gold_selector) for r in rows)} if rows else {},
        "anchor_recall_by_field": {f"{dom}/{f}": f"{fc['recall_inside']}/{fc['recall_total']}"
                                   for (dom, f), fc in sorted(per_field.items()) if fc["recall_total"]},
        "totals": {k: sum(fc[k] for fc in per_field.values()) for k in keys},
        "per_domain": {dom: dict(c) for dom, c in per_domain.items()},
        "per_field": {f"{dom}/{f}": dict(fc) for (dom, f), fc in sorted(per_field.items())},
    }
    (out_dir / f"{args.name}_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("per_field", "per_domain")}, indent=2, ensure_ascii=False))

    picked = random.Random(7).sample(rows, min(10, len(rows)))
    md = [f"# Wayback preview ({args.name}): {len(picked)} real redesign cases\n",
          "Old and new are real archived snapshots of the same URL. Refetch: "
          "https://web.archive.org/web/<timestamp>id_/<url>\n"]
    for r in picked:
        md += [f"## {r.id}  ({r.case_type}, {r.lang}, split {r.split}, label_rule {r.label_rule})\n",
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
