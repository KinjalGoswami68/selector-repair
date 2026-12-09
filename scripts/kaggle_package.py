r"""Build the PRIVATE Kaggle dataset folder for the untuned-Qwen baseline (does NOT upload anything).

    .venv\Scripts\python scripts\kaggle_package.py --user <your-kaggle-username>

Writes data/kaggle/dataset/ (gitignored):
  prompts_<set>.jsonl for test_real_v1, test_swde_v1, val_real_v1, val_swde_v1 : {"id", "prompt"} built with drift.prompt.to_prompt,
      so the Kaggle notebook needs no project code and uses exactly the same template;
  manifest.json : the frozen-set sha256 values and the prompt template version;
  dataset-metadata.json : title, id <user>/selector-repair-eval-v1, licence placeholder (owner decides).
And fills <user> into notebooks/kaggle_qwen_baseline/kernel-metadata.json.
Upload later, only after the owner confirms:  kaggle datasets create -p data\kaggle\dataset   (private by default)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from drift.console import utf8_stdout  # noqa: E402
from drift.prompt import TEMPLATE_VERSION, to_prompt  # noqa: E402
from drift.schema import read_jsonl  # noqa: E402

OUT = ROOT / "data" / "kaggle" / "dataset"
KERNEL = ROOT / "notebooks" / "kaggle_qwen_baseline"
SLUG = "selector-repair-eval-v1"


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="your Kaggle username")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("test_real_v1", "test_swde_v1", "val_real_v1", "val_swde_v1"):
        with (OUT / f"prompts_{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for r in read_jsonl(ROOT / "data" / "rows" / f"{name}.jsonl"):
                f.write(json.dumps({"id": r.id, "prompt": to_prompt(r)}, ensure_ascii=False) + "\n")
    man = json.loads((ROOT / "data" / "rows" / "manifest.json").read_text(encoding="utf-8"))
    man["prompt_template_version"] = TEMPLATE_VERSION
    (OUT / "manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    (OUT / "dataset-metadata.json").write_text(json.dumps({
        "title": "selector-repair eval v1 (private)",
        "id": f"{args.user}/{SLUG}",
        "licenses": [{"name": "unknown"}],          # placeholder: the owner decides the licence
    }, indent=2) + "\n", encoding="utf-8")
    meta = json.loads((KERNEL / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta["id"] = f"{args.user}/selector-repair-qwen35-4b-untuned"
    meta["dataset_sources"] = [f"{args.user}/{SLUG}"]
    (KERNEL / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} and updated {KERNEL / 'kernel-metadata.json'}; nothing uploaded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
