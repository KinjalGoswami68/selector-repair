r"""Training data v2, attribute gap (owner, 10 Dec 2026): SWDE episodes with the "modernise" change.

    .venv\Scripts\python scripts\build_modern_swde.py --total 300

Visualize found only 10 attribute-style golds (under 1%) in train_export_v1. Here every recipe gets ONE extra
noise change, drift.changes.op_modernise: all class names hashed CSS-modules style, data-testid on the field
element, data-* on a few ancestors and a distractor data-testid on a neighbour. Repaired golds MUST be attribute
selectors (build_episode(gold_styles={"attribute"})); hashed names can never be golds (rule A).
Same engine and rules as everything else: prepare_group, choose_old, build_episode (siblings, shortest gold,
Gate), case mix by deficit, the 40% op cap and the 45% path quota, all counted on the COMBINED training
candidates (scripts/export_train.candidates with swde_more_v1) plus the new rows.
  - TRAIN sites only (data/splits.json), split "train";
  - a NEW global seed (SEED_MODERN); episode numbers continue after every existing episode of the group;
  - no page overlap: a page used by ANY swde_v1 or swde_more_v1 row of the site is never a row page here;
  - old selectors MAY repeat an earlier episode's (the recipe is new); at most NEW_EP_CAP new episodes per group,
    one per group per pass (round-robin) so rows spread over sites.
Writes data/rows/swde_modern_v1.jsonl and data/rows/swde_modern_v1_report.json.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_rows import allowed_ops, by_deficit, group_queues, path_allowed  # noqa: E402
from drift.build import BuildLog, build_episode, choose_old, load_site, prepare_group  # noqa: E402
from drift.changes import make_modernise_op, stable_seed  # noqa: E402
from drift.console import utf8_stdout  # noqa: E402
from drift.schema import Gate, read_jsonl, write_jsonl  # noqa: E402
from drift.swde import find_sites  # noqa: E402
from export_train import candidates  # noqa: E402

SEED_MODERN = 20261211
NEW_EP_CAP = 3
NAME = "swde_modern_v1"


def modernise_for(field: str):
    """extra_noise callable for build_episode: the field name feeds the data-testid patterns."""
    def make(rng, old_selector, tree, target, site_seed):
        return make_modernise_op(rng, field, old_selector, tree, target, site_seed)
    return make


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=300)
    ap.add_argument("--budget", type=int, default=6000)
    ap.add_argument("--name", default=NAME)
    args = ap.parse_args()
    started = time.time()
    w = json.loads((ROOT / "configs" / "change_weights.json").read_text(encoding="utf-8"))
    stats = json.loads((ROOT / "data" / "swde_stats.json").read_text(encoding="utf-8"))
    splits = json.loads((ROOT / "data" / "splits.json").read_text(encoding="utf-8"))
    mix, per_ep = w["case_mix"], w["rows_per_episode"]
    sites = find_sites(ROOT / "data" / "raw" / "swde")

    earlier = list(read_jsonl(ROOT / "data" / "rows" / "swde_v1.jsonl"))
    earlier += list(read_jsonl(ROOT / "data" / "rows" / "swde_more_v1.jsonl"))
    next_k, site_pages = defaultdict(int), defaultdict(set)
    for r in earlier:
        g = (r.vertical, r.site, r.field)
        next_k[g] = max(next_k[g], int(r.episode.rsplit("/e", 1)[1]) + 1)
        site_pages[(r.vertical, r.site)].add(r.page_id)

    base, _, _, _ = candidates(include_more=True)            # training candidates (v1 sources)
    cases = Counter(r.case_type for r in base)
    built_all = len(base)
    path_rows = sum(r.old_selector_style == "path" for r in base)
    swde_cases = Counter(r.case_type for r in base if r.source == "swde-synthetic")
    op_rows = defaultdict(Counter)
    for r in base:
        if r.source == "swde-synthetic":
            op_rows[r.case_type][r.change_types[0]] += 1
    print(f"start: {built_all} candidates, cases {dict(cases)}, path {path_rows}", flush=True)

    queue = group_queues(stats, splits, SEED_MODERN, w["min_usable_pages_per_site_field"])["train"]
    gate, log = Gate(), BuildLog()
    groups, rngs, used_opts, used_pages = {}, {}, defaultdict(list), {}
    new_eps, exhausted = Counter(), set()
    new_rows: list = []
    passes = 0
    while len(new_rows) < args.total:
        passes += 1
        added = 0
        by_site = defaultdict(list)
        for key in queue:
            if key not in exhausted and new_eps[key] < NEW_EP_CAP:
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
                        g.pages = None
                    groups[key] = g
                    rngs[key] = random.Random(stable_seed(SEED_MODERN, *key, "old"))
                    used_pages[key] = set(site_pages[site_key])
                g = groups[key]
                if g is None:
                    exhausted.add(key)
                    continue
                g.pages = pages
                p_ok = path_allowed(path_rows, built_all, per_ep, w["path_max_share"])
                option = choose_old(g, used_opts[key], rngs[key], w, p_ok)
                if option is None:
                    used_opts[key] = []                  # all options tried once: allow repeats
                    option = choose_old(g, used_opts[key], rngs[key], w, p_ok)
                if option is None:
                    log.episodes["no_old_selector_allowed"] += 1
                    exhausted.add(key)
                    g.pages = None
                    continue
                used_opts[key].append(option)
                k = next_k[key]
                next_k[key] += 1
                new_eps[key] += 1
                left = args.total - len(new_rows)
                got, case = build_episode(g, k, option, by_deficit(mix, cases, built_all, per_ep),
                                          allowed_ops(w, op_rows, swde_cases, per_ep), w, gate, log, args.budget,
                                          SEED_MODERN, used_pages[key], min(per_ep, left),
                                          extra_noise=modernise_for(key[2]), gold_styles={"attribute"})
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

    earlier_ids = {r.id for r in earlier}
    earlier_eps = {r.episode for r in earlier}
    assert not [r for r in new_rows if r.id in earlier_ids], "id overlap"
    assert not [r for r in new_rows if r.episode in earlier_eps], "episode overlap"
    assert not [r for r in new_rows if r.page_id in site_pages[(r.vertical, r.site)]], "page overlap"
    assert all(r.split == "train" and splits["splits"][r.vertical][r.site] == "train" for r in new_rows)
    assert all("modernise" in r.change_types for r in new_rows)
    assert all(r.gold_style == "attribute" for r in new_rows if r.case_type != "gone")

    write_jsonl(new_rows, ROOT / "data" / "rows" / f"{args.name}.jsonl")
    non_gone = [r for r in new_rows if r.case_type != "gone"]
    report = {
        "rows_saved": len(new_rows), "target": args.total, "seed": SEED_MODERN, "new_episode_cap": NEW_EP_CAP,
        "passes": passes, "row_attempts": log.attempted, "page_skips_before_gate": dict(log.reasons.most_common()),
        "gate": gate.summary(), "groups": dict(log.groups), "episodes": dict(log.episodes),
        "distinct_episodes": len({r.episode for r in new_rows}),
        "distinct_site_fields": len({(r.vertical, r.site, r.field) for r in new_rows}),
        "distinct_sites": len({(r.vertical, r.site) for r in new_rows}),
        "case_mix_new": dict(Counter(r.case_type for r in new_rows)),
        "case_share_combined": {c: round(v / built_all, 4) for c, v in cases.items()},
        "path_share_combined": round(path_rows / built_all, 4),
        "old_selector_style_new": dict(Counter(r.old_selector_style for r in new_rows)),
        "gold_style_new": dict(Counter(r.gold_style for r in non_gone)),
        "break_ops_new": dict(Counter(r.change_types[0] for r in new_rows)),
        "max_op_share_swde_by_case": {c: round(max(op_rows[c].values()) / swde_cases[c], 4)
                                      for c in mix if swde_cases[c]},
        "gold_examples": [r.gold_selector for r in non_gone[:8]],
        "gold_chars": {"median": statistics.median(len(r.gold_selector) for r in non_gone),
                       "max": max(len(r.gold_selector) for r in non_gone)} if non_gone else {},
        "sibling_pass_min": min((r.sibling_pass for r in new_rows), default=None),
        "anchor_recall_train": log.recall.get("train"),
        "overlap_with_earlier_swde": {"ids": 0, "episodes": 0, "row_pages": 0},
        "seconds": round(time.time() - started, 1),
    }
    (ROOT / "data" / "rows" / f"{args.name}_report.json").write_text(json.dumps(report, indent=2) + "\n",
                                                                     encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
