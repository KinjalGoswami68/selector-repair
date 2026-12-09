r"""Adaption pilot file: 20 export rows stratified by (source, case type). Nothing is uploaded.

    .venv\Scripts\python scripts\make_pilot.py

Every (source, case) stratum present in data/rows/train_export_v1.jsonl gets at least 1 row; the rest of the 20
are shared out in proportion to stratum size (largest remainder). Rows inside a stratum are a seeded sample.
Writes data/rows/adaption_pilot_20.jsonl with columns id, prompt, completion (exactly as in the export).
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from drift.console import utf8_stdout  # noqa: E402

EXPORT = ROOT / "data" / "rows" / "train_export_v1.jsonl"
OUT = ROOT / "data" / "rows" / "adaption_pilot_20.jsonl"
N = 20
SEED = 20261210


def allocate(sizes: dict, n: int) -> dict:
    alloc = {k: 1 for k in sizes}
    rest = n - len(alloc)
    if rest < 0:
        raise SystemExit(f"{len(sizes)} strata but only {n} rows")
    total = sum(sizes.values())
    share = {k: rest * v / total for k, v in sizes.items()}
    for k in sizes:
        alloc[k] += int(share[k])
    left = n - sum(alloc.values())
    for k in sorted(sizes, key=lambda k: (-(share[k] - int(share[k])), k))[:left]:
        alloc[k] += 1
    return {k: min(alloc[k], sizes[k]) for k in sizes}


def main() -> int:
    utf8_stdout()
    rows = [json.loads(line) for line in EXPORT.read_text(encoding="utf-8").splitlines() if line.strip()]
    strata = defaultdict(list)
    for r in rows:
        strata[(r["source"], r["case_type"])].append(r)
    alloc = allocate({k: len(v) for k, v in strata.items()}, N)
    rng = random.Random(SEED)
    picked = []
    for k in sorted(strata):
        picked += rng.sample(sorted(strata[k], key=lambda r: r["id"]), alloc[k])
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for r in picked:
            f.write(json.dumps({"id": r["id"], "prompt": r["prompt"], "completion": r["completion"]},
                               ensure_ascii=False) + "\n")
    print(f"wrote {OUT} ({len(picked)} rows)")
    for k in sorted(alloc):
        print(f"  {k[0]:<15} {k[1]:<7} {alloc[k]:>2} of {len(strata[k])}")
    print("  langs:", dict(Counter(r["lang"] for r in picked)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
