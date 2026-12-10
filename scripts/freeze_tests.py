r"""M6: freeze the evaluation sets (owner, 9 Dec 2026).

    .venv\Scripts\python scripts\freeze_tests.py --dry-run     # only print the TEST label table
    .venv\Scripts\python scripts\freeze_tests.py               # write the frozen files + manifest

Real Wayback rows = wayback_pilot_v2 + wayback_run2_collect, de-duplicated by id, minus DROPPED
(domain, field) pairs (bonappetit.com/author: its structured-data "author" is a place).
  test_real_v1 : real-test-role rows, at most 12 per (domain, field) (seeded choice). Rows whose target fell
                 outside the snippet are KEPT (they count as failures, as for SWDE test).
  val_real_v1  : real rows have no val split, so VAL_REAL_DOMAINS (2 train-role domains, picked by seed
                 among train-role domains with >= 10 rows) are held out as val and must never be trained on.
  test_swde_v1 / val_swde_v1 : the SWDE test / val splits of swde_v1.
manifest.json stores counts and sha256 of each file. These files are FROZEN: never used to choose data,
prompts or thresholds (use val for that).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from drift.console import utf8_stdout  # noqa: E402
from drift.schema import read_jsonl, write_jsonl  # noqa: E402

ROWS = ROOT / "data" / "rows"
# (domain, field) pairs whose structured-data label is wrong. bonappetit/author: owner, 9 Dec 2026 ("author"
# is a place). The other two were found in the label table the same day: navbharattimes/name is always
# 'hindi News' (the site's label), simplyrecipes/ratingValue is always '5%' (not a rating).
DROPPED = {("bonappetit.com", "author"), ("navbharattimes.indiatimes.com", "name"),
           ("simplyrecipes.com", "ratingValue")}
CAP = 12
SEED = 20261209


def real_rows() -> list:
    ids = {}
    for name in ("wayback_pilot_v2.jsonl", "wayback_run2_collect.jsonl"):
        for r in read_jsonl(ROWS / name):
            ids.setdefault(r.id, r)
    return sorted((r for r in ids.values() if (r.site, r.field) not in DROPPED), key=lambda r: r.id)


def capped(rows: list, cap: int = CAP) -> list:
    by = defaultdict(list)
    for r in rows:
        by[(r.site, r.field)].append(r)
    out = []
    for key in sorted(by):
        group = sorted(by[key], key=lambda r: r.id)
        random.Random(f"{SEED}|{key[0]}|{key[1]}").shuffle(group)
        out += group[:cap]
    return sorted(out, key=lambda r: r.id)


def val_domains(rows: list) -> list[str]:
    counts = Counter(r.site for r in rows if r.split == "train")
    eligible = sorted(d for d, n in counts.items() if n >= 10)
    return sorted(random.Random(SEED).sample(eligible, 2))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    real = real_rows()
    test_all = [r for r in real if r.split == "test"]
    test = capped(test_all)
    by_all = Counter((r.site, r.field) for r in test_all)
    print("| Domain | Lang | Field | Rows (all) | Rows (frozen, cap 12) | 3 sample true values |")
    print("|---|---|---|---|---|---|")
    by = defaultdict(list)
    for r in test:
        by[(r.site, r.field)].append(r)
    for (dom, fld), rs in sorted(by.items()):
        samples = " / ".join(repr(r.true_value[:60]) for r in random.Random(SEED).sample(rs, min(3, len(rs))))
        print(f"| {dom} | {rs[0].lang} | {fld} | {by_all[(dom, fld)]} | {len(rs)} | {samples} |")
    vdoms = val_domains(real)
    val_real = [r for r in real if r.site in vdoms]
    swde = list(read_jsonl(ROWS / "swde_v1.jsonl"))
    sets = {
        "test_real_v1.jsonl": test,
        "val_real_v1.jsonl": val_real,
        "test_swde_v1.jsonl": [r for r in swde if r.split == "test"],
        "val_swde_v1.jsonl": [r for r in swde if r.split == "val"],
    }
    print(f"\nval_real domains (held out, never train): {vdoms}")
    for name, rs in sets.items():
        print(f"{name}: {len(rs)} rows, {len({r.site for r in rs})} sites")
    if args.dry_run:
        return 0
    manifest = {"frozen": "2026-12-09", "rule": "Frozen. Never used to choose data, prompts or thresholds; use val.",
                "dropped_domain_fields": sorted(f"{d}/{f}" for d, f in DROPPED), "cap_per_domain_field": CAP,
                "seed": SEED, "val_real_domains": vdoms, "files": {}}
    for name, rs in sets.items():
        path = ROWS / name
        if path.exists():
            print(f"{name} already exists: NOT overwritten (frozen). Delete it by hand to refreeze.")
        else:
            write_jsonl(rs, path)
        manifest["files"][name] = {
            "rows": sum(1 for _ in read_jsonl(path)), "sha256": sha256(path),
            "case_mix": dict(Counter(r.case_type for r in read_jsonl(path))),
            "sources": dict(Counter(r.source for r in read_jsonl(path))),
            "langs": dict(Counter(r.lang for r in read_jsonl(path))),
            "sites": len({r.site for r in read_jsonl(path)}),
        }
    old = ROWS / "manifest.json"
    if old.exists() and "derived" in json.loads(old.read_text(encoding="utf-8")):   # keep derived subsets
        manifest["derived"] = json.loads(old.read_text(encoding="utf-8"))["derived"]
    (ROWS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("wrote manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
