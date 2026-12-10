r"""Record DERIVED subsets of the frozen evaluation sets in data/rows/manifest.json (owner, 9 Dec 2026).

    .venv\Scripts\python scripts\manifest_derived.py

Today there is one: test_swde_v1_groq_sample100.jsonl, the seeded 100-row sample of test_swde_v1 that the Groq
baseline runs on (scripts/run_groq.py: rows sorted by id, random.Random(SAMPLE_SEED).sample). Before writing,
the sample is re-drawn from the frozen parent and must give the same ids and bytes as the file on disk;
the parent's sha256 must still match the manifest. Never touches the frozen files themselves.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from drift.console import utf8_stdout  # noqa: E402
from drift.schema import read_jsonl  # noqa: E402
from run_groq import SAMPLE_FILE, SAMPLE_N, SAMPLE_SEED, swde_sample  # noqa: E402

ROWS = ROOT / "data" / "rows"
MANIFEST = ROWS / "manifest.json"
PARENT = "test_swde_v1.jsonl"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    utf8_stdout()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    parent = ROWS / PARENT
    if sha256(parent) != manifest["files"][PARENT]["sha256"]:
        raise SystemExit(f"{PARENT} no longer matches its frozen sha256: stop and check")
    if not SAMPLE_FILE.exists():
        raise SystemExit(f"{SAMPLE_FILE.name} not found (run_groq.py writes it when it starts)")
    redrawn = swde_sample(list(read_jsonl(parent)))
    on_disk = list(read_jsonl(SAMPLE_FILE))
    if [r.id for r in redrawn] != [r.id for r in on_disk] or redrawn != on_disk:
        raise SystemExit(f"{SAMPLE_FILE.name} differs from a fresh draw (seed {SAMPLE_SEED}): stop and check")
    manifest.setdefault("derived", {})[SAMPLE_FILE.name] = {
        "parent": PARENT, "parent_sha256": manifest["files"][PARENT]["sha256"],
        "how": "rows sorted by id, random.Random(seed).sample(rows, n), result sorted by id (scripts/run_groq.py)",
        "seed": SAMPLE_SEED, "n": SAMPLE_N, "rows": len(on_disk), "sha256": sha256(SAMPLE_FILE),
        "case_mix": dict(Counter(r.case_type for r in on_disk)),
        "sites": len({r.site for r in on_disk}),
        "use": "Groq gpt-oss-120b baseline only; report its score as a SAMPLE, never as test_swde_v1 accuracy",
        "frozen_rule": "derived from a frozen test set: same rule, never used to choose data, prompts or thresholds",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["derived"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
