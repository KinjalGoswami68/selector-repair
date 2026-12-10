r"""Training data v2, rating gap (owner, 10 Dec 2026): ratingValue rows from CACHED Wayback pages. No network.

    .venv\Scripts\python scripts\build_rating_synth.py

Visualize found only 6 ratingValue rows in train_export_v1. This script:
  1. scans EVERY cached snapshot (data/raw/wayback, offline: a miss makes no request) of TRAIN-role domains
     (configs/wayback_domains.json role modern_train), minus the val_real domains (goodreads.com,
     tudogostoso.com.br: never train), captured 2024-2026 (the "new" years wayback_synth uses);
  2. labels ratingValue with the collector's rules (drift.wayback.structured_values -> locate: own itemprop, else
     a unique innermost match outside nav/header/footer/aside/repeated blocks; owner, 10 Dec 2026: a <header>
     INSIDE an <article> is allowed, rule "unique_article_header", TRAIN rows only); one capture per URL (the latest);
     labels -> data/rows/wayback_rating_labels.jsonl (same format as wayback_pilot_v2_labels.jsonl, so
     drift.adapted.FullPages can rebuild siblings);
  3. builds wayback_synth episodes on them with the SAME rules as scripts/synth_wayback.py (prepare_group with
     old hashed names allowed, golds never hashed, case mix by deficit, op cap, path quota, siblings kept even if
     < 5); episode numbers continue after the existing wayback_synth episodes of the group, a page that is already
     a wayback_synth row page is never a row page again, at most EP_CAP episodes per (domain, field);
  4. re-checks every saved row independently: full page rebuilt from the cache + recipe, validate(row, full page),
     and the gold on the rebuilt siblings (>= 80% unique match when siblings exist).
Writes data/rows/wayback_synth_rating_v1.jsonl and _report.json.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from selectolax.lexbor import LexborHTMLParser  # noqa: E402

from build_rows import allowed_ops, by_deficit, path_allowed  # noqa: E402
from drift.adapted import FullPages, sibling_fraction  # noqa: E402
from drift.build import BuildLog, build_episode, choose_old, prepare_group  # noqa: E402
from drift.changes import stable_seed  # noqa: E402
from drift.console import utf8_stdout  # noqa: E402
from drift.schema import Gate, read_jsonl, validate, write_jsonl  # noqa: E402
from drift.wayback import Wayback, find_target, structured_values  # noqa: E402

FIELD = "ratingValue"
VAL_DOMAINS = {"goodreads.com", "tudogostoso.com.br"}
YEARS = ("2024", "2025", "2026")
EP_CAP = 12
ROWS = ROOT / "data" / "rows"
CACHE = ROOT / "data" / "raw" / "wayback"
SNAP = re.compile(r"^https://web\.archive\.org/web/(\d{14})id_/(.+)$")


def pid_of(url: str, ts: str) -> str:
    return hashlib.sha1(f"{url}|{ts}".encode()).hexdigest()[:10]


def domain_of(url: str, domains: dict) -> str | None:
    host = re.sub(r"^https?://", "", url).split("/")[0].lower()
    for d in domains:
        if host == d or host.endswith("." + d):
            return d
    return None


def scan(wb: Wayback, domains: dict) -> tuple[list[dict], Counter]:
    """Rating labels from every cached snapshot request of a train-role domain (see module docstring)."""
    seen, stats = {}, Counter()
    for path in sorted(CACHE.rglob("*.gz")):
        with gzip.open(path, "rb") as f:
            meta = json.loads(f.readline())
        m = SNAP.match(meta.get("url", ""))
        if not m:
            continue
        ts, url = m.groups()
        dom = domain_of(url, domains)
        if dom is None:
            continue
        status, html, final = wb.snapshot(ts, url)
        fm = SNAP.match(final)
        cap_ts = fm.group(1) if fm else ts
        if status != 200 or not html or not cap_ts.startswith(YEARS):
            stats["not_200_or_not_2024_2026"] += 1
            continue
        stats[f"pages {dom}"] += 1
        val = structured_values(html).get(FIELD)
        if not val:
            continue
        stats[f"structured_rating {dom}"] += 1
        node, rule = find_target(LexborHTMLParser(html), FIELD, val[0], header_in_article_ok=True)
        if node is None:
            stats[f"not_located:{rule}"] += 1
            continue
        stats[f"located {dom}"] += 1
        d = domains[dom]
        lab = {"category": d["category"], "domain": dom, "field": FIELD, "lang": d["lang"], "new_rule": rule,
               "new_text": val[0], "new_timestamp": ts, "old_timestamp": None, "role": "modern_train", "url": url,
               "capture_timestamp": cap_ts}
        if url not in seen or cap_ts > seen[url]["capture_timestamp"]:   # one capture per URL: the latest
            seen[url] = lab
    return [seen[u] for u in sorted(seen)], stats


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="wayback_synth_rating_v1")
    ap.add_argument("--budget", type=int, default=6000)
    args = ap.parse_args()
    cfg = json.loads((ROOT / "configs" / "wayback_domains.json").read_text(encoding="utf-8"))
    domains = {d["domain"]: d for d in cfg["domains"] if d["role"] == "modern_train" and d["domain"] not in VAL_DOMAINS}
    w = copy.deepcopy(json.loads((ROOT / "configs" / "change_weights.json").read_text(encoding="utf-8")))
    w["sibling"]["min"] = 0                       # wayback_synth rule: keep rows with < 5 siblings
    seed, per_ep, mix = w["seed"], w["rows_per_episode"], w["case_mix"]
    wb = Wayback(CACHE, offline=True)

    labels, scan_stats = scan(wb, domains)
    with (ROWS / "wayback_rating_labels.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for lab in labels:
            f.write(json.dumps(lab, ensure_ascii=False) + "\n")
    print(f"scan: {len(labels)} labelled rating pages {dict(Counter(l['domain'] for l in labels))}", flush=True)

    synth = list(read_jsonl(ROWS / "wayback_synth.jsonl"))
    next_k, used = defaultdict(int), defaultdict(set)
    for r in synth:
        g = (r.site, r.field)
        next_k[g] = max(next_k[g], int(r.episode.rsplit("/e", 1)[1]) + 1)
        used[g].add(r.page_id)
    # counts start from the existing wayback_synth rows (the quota rules of synth_wayback.py)
    cases = Counter(r.case_type for r in synth)
    op_rows = defaultdict(Counter)
    for r in synth:
        op_rows[r.case_type][r.change_types[0]] += 1
    path_rows, built = sum(r.old_selector_style == "path" for r in synth), len(synth)

    groups = defaultdict(list)
    for lab in labels:
        groups[lab["domain"]].append(lab)
    gate, log = Gate(), BuildLog()
    rows, per_group = [], {}
    for dom, labs in sorted(groups.items()):
        pages, gt, extra = {}, {FIELD: {}}, {}
        for lab in labs:
            pid = pid_of(lab["url"], lab["new_timestamp"])
            _, html, _ = wb.snapshot(lab["new_timestamp"], lab["url"])
            pages[pid], gt[FIELD][pid] = html, [lab["new_text"]]
            extra[pid] = {"url": lab["url"], "new_timestamp": lab["new_timestamp"], "label_rule": lab["new_rule"]}
        cat, lang = labs[0]["category"], labs[0]["lang"]
        group = prepare_group(cat, dom, FIELD, "train", pages, gt, w, log, old_hashed_ok=True)
        if group is None:
            per_group[dom] = {"pages": len(pages), "rows": 0, "why": "prepare_group: no old selector"}
            continue
        used_opts, used_pages = [], set(used[(dom, FIELD)])
        rng = random.Random(stable_seed(seed, cat, dom, FIELD, "old", "rating_v1"))
        got_group, k0 = 0, next_k[(dom, FIELD)]
        for k in range(k0, max(k0, EP_CAP)):
            option = choose_old(group, used_opts, rng, w, path_allowed(path_rows, built, per_ep, w["path_max_share"]))
            if option is None:
                log.episodes["no_old_selector_left"] += 1
                break
            used_opts.append(option)
            try:
                got, case = build_episode(group, k, option, by_deficit(mix, cases, built, per_ep),
                                          allowed_ops(w, op_rows, cases, per_ep), w, gate, log, args.budget, seed,
                                          used_pages, per_ep, source="wayback_synth", id_prefix="wbs", lang=lang,
                                          extra=extra)
            except Exception as exc:              # same as synth_wayback.py: count and go on
                log.episodes[f"episode_error_{type(exc).__name__}"] += 1
                continue
            for r in got:
                cases[r.case_type] += 1
                op_rows[r.case_type][r.change_types[0]] += 1
                path_rows += r.old_selector_style == "path"
                built += 1
            rows += got
            got_group += len(got)
            print(f"  {dom:<20}e{k} {option.style:<10}{str(case):<7}rows {len(got)}  total {len(rows)}", flush=True)
        per_group[dom] = {"pages": len(pages), "pages_already_used": len(used[(dom, FIELD)] & set(pages)),
                          "episodes_tried_from": k0, "rows": got_group}

    ids, eps = {r.id for r in synth}, {r.episode for r in synth}
    assert not [r for r in rows if r.id in ids or r.episode in eps], "overlap with wayback_synth"
    assert not [r for r in rows if r.page_id in used[(r.site, r.field)]], "page reused"
    write_jsonl(rows, ROWS / f"{args.name}.jsonl")

    # independent re-check from the cache
    fp = FullPages(ROOT / "data" / "raw" / "swde", CACHE,
                   [ROWS / "wayback_pilot_v2_labels.jsonl", ROWS / "wayback_rating_labels.jsonl"])
    problems = Counter()
    for r in read_jsonl(ROWS / f"{args.name}.jsonl"):
        full = fp(r)
        if full is None:
            problems["page_not_rebuilt"] += 1
            continue
        for p in validate(r, full):
            problems[p] += 1
        if r.gold_selector and r.sibling_ids:
            sibs = fp.siblings(r)
            if sibs is None:
                problems["siblings_not_rebuilt"] += 1
            elif sibling_fraction(r.gold_selector, sibs) < 0.8:
                problems["sibling_check_failed"] += 1
    report = {
        "rows": len(rows), "field": FIELD, "years": YEARS, "episode_cap": EP_CAP,
        "domains_scanned": sorted(domains), "scan": dict(sorted(scan_stats.items())),
        "labelled_pages": dict(Counter(l["domain"] for l in labels)),
        "label_rules": dict(Counter(l["new_rule"] for l in labels)),
        "gate": gate.summary(), "case_mix": dict(Counter(r.case_type for r in rows)),
        "old_selector_style": dict(Counter(r.old_selector_style for r in rows)),
        "gold_style": dict(Counter(r.gold_style for r in rows if r.gold_selector)),
        "golds": [r.gold_selector for r in rows if r.gold_selector],
        "sibling_n": [r.sibling_n for r in rows],
        "page_skips": dict(log.reasons), "groups": dict(log.groups), "episodes": dict(log.episodes),
        "per_group": per_group, "recheck_problems": dict(problems), "offline_misses": wb.offline_misses,
    }
    (ROWS / f"{args.name}_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                   encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
