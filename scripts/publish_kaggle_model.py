r"""Publish the LoRA adapter as a Kaggle Model (model + one variation). DRY RUN unless --confirm.

    .venv\Scripts\python scripts\publish_kaggle_model.py
    .venv\Scripts\python scripts\publish_kaggle_model.py --license "<Kaggle licence name>" --confirm [--public]

Token: the Kaggle CLI credential that already works for the eval (C:\Users\HP\.kaggle\access_token, or a
kaggle.json with username + key in the same folder). Nothing goes in .env. Calls go through scripts/kaggle_cli.py
(truststore) with Windows paths.

Steps:
  1. check the adapter tar in memory (kaggle_eval_adapter.check_adapter_tar);
  2. stage data/release/kaggle_model/model/model-metadata.json (PRIVATE unless --public, the model card as the
     description) and data/release/kaggle_model/instance/ (the two adapter files + model-instance-metadata.json:
     framework, licence, Qwen/Qwen3.5-4B as the external base model);
  3. with --confirm only: refuse on draft markers or a missing --license, then `kaggle models create -p <model>`
     and `kaggle models instances create -p <instance>`.
Metadata fields follow the templates that `kaggle models init` / `kaggle models instances init` write.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from drift.console import utf8_stdout  # noqa: E402
from kaggle_eval_adapter import USER, check_adapter_tar  # noqa: E402
from publish_hf import CARD, TAR, draft_markers  # noqa: E402

STAGE = ROOT / "data" / "release" / "kaggle_model"
MODEL_SLUG = "selector-repair-qwen35-4b-lora"


def body(card: str) -> str:
    """The card without its YAML front matter (Kaggle shows markdown only)."""
    if card.startswith("---\n") and "\n---\n" in card:
        return card.split("\n---\n", 1)[1].lstrip()
    return card


def stage(tar: Path, license_name: str | None, public: bool, framework: str, out: Path = STAGE) -> dict:
    files = check_adapter_tar(tar)
    if out.exists():
        shutil.rmtree(out)
    (out / "model").mkdir(parents=True)
    (out / "instance").mkdir(parents=True)
    card = body(CARD.read_text(encoding="utf-8"))
    model = {"ownerSlug": USER, "title": "selector-repair Qwen3.5-4B LoRA", "slug": MODEL_SLUG,
             "subtitle": "Repairs broken web-scraper CSS selectors after a site redesign",
             "isPrivate": not public, "description": card, "publishTime": "", "provenanceSources": ""}
    inst = {"ownerSlug": USER, "modelSlug": MODEL_SLUG, "instanceSlug": "v2", "framework": framework,
            "overview": "LoRA adapter (peft) for Qwen/Qwen3.5-4B, trained on train_export_v2 (1,665 rows); use it with verify-and-pick (top 4 beams), see the usage notes.",
            "usage": card, "licenseName": license_name or "OWNER_MUST_CHOOSE", "fineTunable": False,
            "trainingData": [], "modelInstanceType": "ExternalVariant", "baseModelInstanceId": 0,
            "externalBaseModelUrl": "https://huggingface.co/Qwen/Qwen3.5-4B"}
    (out / "model" / "model-metadata.json").write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    (out / "instance" / "model-instance-metadata.json").write_text(json.dumps(inst, indent=2) + "\n",
                                                                     encoding="utf-8")
    for name, data in files.items():
        (out / "instance" / name).write_bytes(data)
    return {"model": {**model, "description": f"<{len(card)} chars of the model card>"},
            "instance": {**inst, "usage": f"<{len(card)} chars of the model card>"},
            "instance_files": sorted(p.name for p in (out / "instance").iterdir())}


def kaggle(*args: str) -> None:
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "kaggle_cli.py"), *args], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(f"kaggle {' '.join(args)} -> exit {p.returncode}\n{(p.stdout + p.stderr).strip()[:2000]}")
    if p.returncode != 0:
        raise SystemExit("kaggle call failed")


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", default=str(TAR))
    ap.add_argument("--license", help="Kaggle licence name as listed by Kaggle; the OWNER decides (no default)")
    ap.add_argument("--framework", default="transformers", help="Kaggle framework value (validated by Kaggle)")
    ap.add_argument("--public", action="store_true", help="default: private model")
    ap.add_argument("--confirm", action="store_true", help="actually create and upload (default: dry run)")
    args = ap.parse_args()
    info = stage(Path(args.tar), args.license, args.public, args.framework)
    card = CARD.read_text(encoding="utf-8")
    print(json.dumps({**info, "staged": str(STAGE), "draft_markers_in_card": draft_markers(card)}, indent=1))
    if not args.confirm:
        print("DRY RUN: nothing uploaded. --confirm would run:\n"
              f"  kaggle models create -p {STAGE / 'model'}\n  kaggle models instances create -p {STAGE / 'instance'}")
        return 0
    if draft_markers(card) or not args.license:
        raise SystemExit("refusing: the card still has draft markers or no --license was given")
    kaggle("models", "create", "-p", str(STAGE / "model"))
    kaggle("models", "instances", "create", "-p", str(STAGE / "instance"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
