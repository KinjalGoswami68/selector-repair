r"""Make data/splits.json from data/swde_stats.json (site -> train/val/test), with the seed from
configs/change_weights.json.

    .venv\Scripts\python scripts\make_splits.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from drift.console import utf8_stdout  # noqa: E402
from drift.splits import make_splits  # noqa: E402


def main() -> int:
    utf8_stdout()
    stats = json.loads((ROOT / "data" / "swde_stats.json").read_text(encoding="utf-8"))
    seed = json.loads((ROOT / "configs" / "change_weights.json").read_text(encoding="utf-8"))["seed"]
    out = make_splits(stats, seed)
    print(f"seed {seed}; shared domains kept in train: {', '.join(out['shared_domains_forced_to_train'])}")
    for vertical, sites in out["splits"].items():
        parts = {k: sorted(s for s, v in sites.items() if v == k) for k in ("train", "val", "test")}
        print(f"  {vertical:<11} train {len(parts['train'])}  val {parts['val']}  test {parts['test']}")
    path = ROOT / "data" / "splits.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
