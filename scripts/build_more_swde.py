r"""Extra SWDE training rows from TRAIN sites only, with nothing shared with swde_v1 (owner, 9 Dec 2026).

    .venv\Scripts\python scripts\build_more_swde.py --total 380

Rules on top of the normal builder (same engine: prepare_group, choose_old, build_episode, Gate):
  - only (site, field) groups of TRAIN sites (data/splits.json); every row has split "train";
  - a NEW global seed (SEED_MORE), so recipes and row seeds are new;
  - no page overlap: a page used by ANY swde_v1 row of the site (any field) is never a row page here;
  - no episode overlap: episode numbers continue after the group's swde_v1 episodes (ids and episodes are new),
    and old selectors already used by swde_v1 for that group are never chosen again;
  - episode cap per (site, field) raised to EP_CAP in total (swde_v1 used 4); groups get ONE new episode per
    pass (round-robin), so rows spread over sites instead of filling the first groups;
  - case mix, the 40% op cap and the 45% path quota are counted on the COMBINED training candidates
    (scripts/export_train.candidates without this file + the new rows), so new rows pull the export toward
    55/25/20 and keep the export's path share <= 45% without a big seeded drop.
Pages: the first 150 per site, as for swde_v1 (train sites used a median of 17 of them, max 44; no extra
extraction was needed). Writes data/rows/swde_more_v1.jsonl and data/rows/swde_more_v1_report.json.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_rows import allowed_ops, by_deficit, group_queues, path_allowed  # noqa: E402
from drift.build import BuildLog, build_episode, choose_old, load_site, prepare_group  # noqa: E402
from drift.changes import stable_seed  # noqa: E402
from drift.console import utf8_stdout  # noqa: E402
from drift.schema import Gate, read_jsonl, write_jsonl  # noqa: E402
from drift.swde import find_sites  # noqa: E402
from export_train import candidates  # noqa: E402

SEED_MORE = 20261210
EP_CAP = 12
NAME = "swde_more_v1"


def existing_state(rows: list) -> tuple[dict, dict, dict]:
    """From swde_v1: used old selectors and next episode number per group, used pages per site."""
    used_sel, next_k, used_pages = defaultdict(set), defaultdict(int), defaultdict(set)
    for r in rows:
        g = (r.vertical, r.site, r.field)
        used_sel[g].add(r.old_selector)
        next_k[g] = max(next_k[g], int(r.episode.rsplit("/e", 1)[1]) + 1)
        used_pages[(r.vertical, r.site)].add(r.page_id)
    return used_sel, next_k, used_pages


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=380, help="new rows to build")
    ap.add_argument("--budget", type=int, default=6000)
    ap.add_argument("--name", default=NAME)
    args = ap.parse_args()
    started = time.time()

    w = json.loads((ROOT / "configs" / "change_weights.json").read_text(encoding="utf-8"))
    stats = json.loads((ROOT / "data" / "swde_stats.json").read_text(encoding="utf-8"))
    splits = json.loads((ROOT / "data" / "splits.json").read_text(encoding="utf-8"))
    mix, per_ep = w["case_mix"], w["rows_per_episode"]
    sites = find_sites(ROOT / "data" / "raw" / "swde")

    swde_v1 = list(read_jsonl(ROOT / "data" / "rows" / "swde_v1.jsonl"))
    used_sel, next_k, site_pages = existing_state(swde_v1)
    episodes_done = Counter({g: len({r.episode for r in swde_v1 if (r.vertical, r.site, r.field) == g})
                             for g in used_sel})

    base, _, _, _ = candidates(include_more=False)            # the training candidates without this file
    cases = Counter(r.case_type for r in base)
    built_all = len(base)
    path_rows = sum(r.old_selector_style == "path" for r in base)
    swde_cases = Counter(r.case_type for r in base if r.source == "swde-synthetic")
    op_rows = defaultdict(Counter)
    for r in base:
        if r.source == "swde-synthetic":
            op_rows[r.case_type][r.change_types[0]] += 1
    print(f"start: {built_all} training candidates, cases {dict(cases)}, path {path_rows}", flush=True)

    queue = group_queues(stats, splits, SEED_MORE, w["min_usable_pages_per_site_field"])["train"]
    gate, log = Gate(), BuildLog()
    groups: dict = {}                 # key -> Group with pages detached (None = could not prepare)
    rngs, used_opts, used_pages, exhausted = {}, defaultdict(list), {}, set()
    new_rows: list = []
    passes = 0
    while len(new_rows) < args.total:
        passes += 1
        added = 0
        by_site = defaultdict(list)
        for key in queue:
            if key in exhausted or episodes_done[key] >= EP_CAP:
                continue
            by_site[(key[0], key[1])].append(key)
        if not by_site:
            break
        for site_key in sorted(by_site, key=lambda sk: min(queue.index(k) for k in by_site[sk])):
            pages, gt = load_site(*site_key, sites[site_key])
            for key in by_site[site_key]:
                if len(new_rows) >= args.total:
                    break
                if key not in groups:
                    g = prepare_group(*key, "train", pages, gt, w, log)
                    if g is not None:
                        g.options = [o for o in g.options if o.selector not in used_sel[key]]
                        g.pages = None
                    groups[key] = g
                    rngs[key] = random.Random(stable_seed(SEED_MORE, *key, "old"))
                    used_pages[key] = set(site_pages[site_key])
                g = groups[key]
                if g is None or not g.options:
                    exhausted.add(key)
                    continue
                g.pages = pages
                p_ok = path_allowed(path_rows, built_all, per_ep, w["path_max_share"])
                option = choose_old(g, used_opts[key], rngs[key], w, p_ok)
                if option is None:
                    if p_ok:                         # nothing fresh left at all
                        exhausted.add(key)
                        log.episodes["no_old_selector_left"] += 1
                    else:
                        log.episodes["path_quota_full"] += 1
                    g.pages = None
                    continue
                used_opts[key].append(option)
                k = next_k[key]
                next_k[key] += 1
                episodes_done[key] += 1
                left = args.total - len(new_rows)
                got, case = build_episode(g, k, option, by_deficit(mix, cases, built_all, per_ep),
                                          allowed_ops(w, op_rows, swde_cases, per_ep), w, gate, log, args.budget,
                                          SEED_MORE, used_pages[key], min(per_ep, left))
                g.pages = None
                for r in got:
                    cases[r.case_type] += 1
                    swde_cases[r.case_type] += 1
                    op_rows[r.case_type][r.change_types[0]] += 1
                    path_rows += r.old_selector_style == "path"
                    built_all += 1
                new_rows += got
                added += len(got)
                print(f"  pass {passes} {key[0]:<11}{key[1]:<17}{key[2]:<17}e{k} {option.style:<10}{str(case):<7}"
                      f"rows {len(got)}  new {len(new_rows)}  {time.time() - started:.0f}s", flush=True)
        if added == 0:
            break

    # overlap checks (owner rule: nothing shared with swde_v1)
    v1_ids = {r.id for r in swde_v1}
    v1_eps = {r.episode for r in swde_v1}
    assert not [r for r in new_rows if r.id in v1_ids], "id overlap with swde_v1"
    assert not [r for r in new_rows if r.episode in v1_eps], "episode overlap with swde_v1"
    assert not [r for r in new_rows if r.page_id in site_pages[(r.vertical, r.site)]], "page overlap with swde_v1"
    assert all(r.split == "train" and splits["splits"][r.vertical][r.site] == "train" for r in new_rows)

    out = ROOT / "data" / "rows" / f"{args.name}.jsonl"
    write_jsonl(new_rows, out)
    non_gone = [r for r in new_rows if r.case_type != "gone"]
    newc = Counter(r.case_type for r in new_rows)
    report = {
        "rows_saved": len(new_rows), "target": args.total, "seed": SEED_MORE, "episode_cap": EP_CAP,
        "passes": passes, "row_attempts": log.attempted, "page_skips_before_gate": dict(log.reasons.most_common()),
        "gate": gate.summary(), "groups": dict(log.groups), "episodes": dict(log.episodes),
        "distinct_episodes": len({r.episode for r in new_rows}),
        "distinct_site_fields": len({(r.vertical, r.site, r.field) for r in new_rows}),
        "distinct_sites": len({(r.vertical, r.site) for r in new_rows}),
        "case_mix_new": dict(newc),
        "case_mix_combined_candidates": dict(cases),
        "case_share_combined": {c: round(v / built_all, 4) for c, v in cases.items()},
        "path_share_combined": round(path_rows / built_all, 4),
        "old_selector_style_new": dict(Counter(r.old_selector_style for r in new_rows)),
        "max_op_share_swde_by_case": {c: round(max(op_rows[c].values()) / swde_cases[c], 4)
                                      for c in mix if swde_cases[c]},
        "value_changed_share_non_gone": round(sum(r.true_value != r.last_known_value for r in non_gone)
                                              / max(len(non_gone), 1), 4),
        "gold_chars": {"median": statistics.median(len(r.gold_selector) for r in non_gone),
                       "max": max(len(r.gold_selector) for r in non_gone)} if non_gone else {},
        "sibling_pass_min": min((r.sibling_pass for r in new_rows), default=None),
        "anchor_recall_train": log.recall.get("train"),
        "rows_per_vertical": dict(sorted(Counter(r.vertical for r in new_rows).items())),
        "overlap_with_swde_v1": {"ids": 0, "episodes": 0, "row_pages": 0},
        "seconds": round(time.time() - started, 1),
    }
    (ROOT / "data" / "rows" / f"{args.name}_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
