r"""Publish the dataset LABELS (option b, no HTML) to the Hugging Face Hub. DRY RUN unless --confirm.

    .venv\Scripts\python scripts\publish_hf_dataset.py --repo <hf user>/selector-repair
    .venv\Scripts\python scripts\publish_hf_dataset.py --repo ... --confirm [--public]

Token: HF_TOKEN in .env (write access). Never printed.
Steps:
  1. stage data/release/hf_dataset/ (gitignored): the label files from scripts/rebuild_dataset.py export
     (data/release/dataset/*.jsonl), README.md = release/DATASET_CARD.md, REBUILD.md; print sha256 of every file;
  2. refuse if any label file still has an html_snippet / returned_value field or an HTML tag, or the card has draft
     markers;
  3. with --confirm only: create the dataset repo (PRIVATE unless --public) and upload the folder in one commit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from drift.console import utf8_stdout  # noqa: E402
from publish_hf import draft_markers  # noqa: E402

LABELS = ROOT / "data" / "release" / "dataset"
STAGE = ROOT / "data" / "release" / "hf_dataset"
FILES = ("train.jsonl", "val_real_v1.jsonl", "val_swde_v1.jsonl", "test_real_v1.jsonl", "test_swde_v1.jsonl")
TAG = re.compile(r"<[a-zA-Z][^>]*>")


def check_labels(path: Path) -> int:
    n = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if "html_snippet" in d or "returned_value" in d or TAG.search(line):
            raise SystemExit(f"{path.name}: row {d.get('id')} carries page content: refusing")
        n += 1
    return n


def stage(out: Path = STAGE) -> dict:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rows = {}
    for name in FILES:
        src = LABELS / name
        if not src.exists():
            raise SystemExit(f"{src} missing: run scripts/rebuild_dataset.py export first")
        rows[name] = check_labels(src)
        shutil.copyfile(src, out / name)
    shutil.copyfile(ROOT / "release" / "DATASET_CARD.md", out / "README.md")
    shutil.copyfile(ROOT / "release" / "REBUILD.md", out / "REBUILD.md")
    return {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                     **({"rows": rows[p.name]} if p.name in rows else {})} for p in sorted(out.iterdir())}


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="<user or org>/<name>")
    ap.add_argument("--public", action="store_true", help="default: private repo")
    ap.add_argument("--confirm", action="store_true", help="actually create and upload (default: dry run)")
    args = ap.parse_args()
    manifest = stage()
    card = (STAGE / "README.md").read_text(encoding="utf-8")
    print(json.dumps({"repo": args.repo, "private": not args.public, "staged": str(STAGE), "files": manifest,
                      "draft_markers_in_card": draft_markers(card)}, indent=1))
    if not args.confirm:
        print("DRY RUN: nothing uploaded. Add --confirm to publish.")
        return 0
    if draft_markers(card):
        raise SystemExit("refusing: the dataset card still has draft markers")
    from dotenv import dotenv_values
    from huggingface_hub import HfApi

    from drift.net import use_system_certificates
    token = dotenv_values(ROOT / ".env").get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN missing in .env")
    use_system_certificates()
    api = HfApi(token=token)
    api.create_repo(args.repo, repo_type="dataset", private=not args.public, exist_ok=True)
    info = api.upload_folder(repo_id=args.repo, folder_path=str(STAGE), repo_type="dataset",
                             commit_message="selector-repair labels (option b: no HTML), cards, rebuild guide")
    print("uploaded:", info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
