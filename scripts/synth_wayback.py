r"""M5: modern synthetic training rows ("wayback_synth") from cached Wayback snapshots. Cache only.

    .venv\Scripts\python scripts\synth_wayback.py --labels data\rows\wayback_pilot_v2_labels.jsonl

For every TRAIN-role domain: the NEW snapshots (2024-2026) where the collector located a field's target
become the pages of a group (domain, field). The SWDE change engine then runs on them with the same
episode rules as build_rows.py (old selector + recipe per episode, up to 4 episodes, max 3 rows each,
case mix by deficit, op cap, path quota). Siblings = other cached pages of the same domain; if fewer than 5
exist the row is kept and sibling_n says how many (owner, 7 Dec 2026). Golds never use hashed names.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_rows import allowed_ops, by_deficit, path_allowed  # noqa: E402
from drift.build import BuildLog, build_episode, choose_old, prepare_group  # noqa: E402
from drift.changes import stable_seed  # noqa: E402
from drift.console import utf8_stdout  # noqa: E402
from drift.schema import Gate, write_jsonl  # noqa: E402
from drift.selectors import selector_has_hashed  # noqa: E402
from drift.wayback import Wayback  # noqa: E402


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser(description="wayback_synth rows from cached new snapshots")
    ap.add_argument("--labels", default=str(ROOT / "data" / "rows" / "wayback_pilot_v2_labels.jsonl"))
    ap.add_argument("--name", default="wayback_synth")
    ap.add_argument("--budget", type=int, default=6000)
    args = ap.parse_args()
    w = json.loads((ROOT / "configs" / "change_weights.json").read_text(encoding="utf-8"))
    w = copy.deepcopy(w)
    w["sibling"]["min"] = 0                     # keep rows with < 5 siblings; sibling_n records it
    seed = w["seed"]
    per_ep = w["rows_per_episode"]
    mix = w["case_mix"]
    wb = Wayback(ROOT / "data" / "raw" / "wayback", offline=True)

    labels = [json.loads(x) for x in Path(args.labels).read_text(encoding="utf-8").splitlines() if x.strip()]
    labels = [lab for lab in labels if lab["role"] == "modern_train"]
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for lab in labels:
        groups[(lab["domain"], lab["field"])].append(lab)

    gate, log = Gate(), BuildLog()
    rows: list = []
    cases, op_rows = Counter(), defaultdict(Counter)
    path_rows = 0
    per_group = {}
    for (dom, fld), labs in sorted(groups.items()):
        pages, gt, extra = {}, {fld: {}}, {}
        for lab in labs:
            pid = hashlib.sha1(f"{lab['url']}|{lab['new_timestamp']}".encode()).hexdigest()[:10]
            if pid in pages:
                continue
            st, html, _ = wb.snapshot(lab["new_timestamp"], lab["url"])
            if st != 200 or not html:
                log.reasons["page_not_in_cache"] += 1
                continue
            pages[pid] = html
            gt[fld][pid] = [lab["new_text"]]
            extra[pid] = {"url": lab["url"], "new_timestamp": lab["new_timestamp"], "label_rule": lab["new_rule"]}
        lang, cat = labs[0]["lang"], labs[0]["category"]
        group = prepare_group(cat, dom, fld, "train", pages, gt, w, log, old_hashed_ok=True)
        if group is None:
            per_group[f"{dom}/{fld}"] = {"pages": len(pages), "rows": 0}
            continue
        log.groups["prepared"] += 1
        used_opts, used_pages = [], set()
        rng = random.Random(stable_seed(seed, cat, dom, fld, "old"))
        got_group = 0
        for k in range(w["episodes_per_site_field"]):
            option = choose_old(group, used_opts, rng, w, path_allowed(path_rows, len(rows), per_ep, w["path_max_share"]))
            if option is None:
                log.episodes["no_old_selector_left"] += 1
                break
            used_opts.append(option)
            try:
                got, case = build_episode(group, k, option, by_deficit(mix, cases, len(rows), per_ep),
                                          allowed_ops(w, op_rows, cases, per_ep), w, gate, log, args.budget, seed,
                                          used_pages, per_ep, source="wayback_synth", id_prefix="wbs", lang=lang,
                                          extra=extra)
            except Exception as exc:          # unattended run: count and go on (modern pages are messy)
                log.episodes[f"episode_error_{type(exc).__name__}"] += 1
                continue
            rows += got
            got_group += len(got)
            for r in got:
                cases[r.case_type] += 1
                op_rows[r.case_type][r.change_types[0]] += 1
                path_rows += r.old_selector_style == "path"
            print(f"  {dom:<28}{fld:<12}e{k} {option.style:<10}{str(case):<7}rows {len(got)}  total {len(rows)}",
                  flush=True)
        per_group[f"{dom}/{fld}"] = {"pages": len(pages), "rows": got_group}

    out = ROOT / "data" / "rows"
    write_jsonl(rows, out / f"{args.name}.jsonl")
    sib = [r.sibling_n for r in rows]
    report = {
        "rows": len(rows), "source": "wayback_synth", "offline_misses": wb.offline_misses,
        "gate": gate.summary(), "case_mix": dict(cases),
        "rows_per_domain": dict(Counter(r.site for r in rows)),
        "rows_per_lang": dict(Counter(r.lang for r in rows)),
        "old_selector_style": dict(Counter(r.old_selector_style for r in rows)),
        "path_share": round(path_rows / max(len(rows), 1), 4),
        "break_op_mix_by_case": {c: dict(op_rows[c]) for c in op_rows},
        "sibling_n": {"min": min(sib), "median": statistics.median(sib), "max": max(sib),
                      "rows_with_lt_5": sum(s < 5 for s in sib)} if sib else {},
        "hashed_golds_remaining": sum(bool(r.gold_selector) and selector_has_hashed(r.gold_selector) for r in rows),
        "page_skips": dict(log.reasons), "groups": dict(log.groups), "episodes": dict(log.episodes),
        "per_group": per_group,
    }
    (out / f"{args.name}_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                  encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_group"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
