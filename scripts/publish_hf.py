r"""Publish the LoRA adapter + model card to the Hugging Face Hub. DRY RUN unless --confirm.

    .venv\Scripts\python scripts\publish_hf.py --repo <hf user>/selector-repair-qwen35-4b-lora
    .venv\Scripts\python scripts\publish_hf.py --repo ... --license <id> --confirm [--public]

Token: HF_TOKEN in .env (gitignored), a Hugging Face access token with WRITE permission
(huggingface.co -> Settings -> Access Tokens -> "Write", or a fine-grained token allowed to create and write
model repos in your namespace). Never printed.

Steps:
  1. read the AutoScientist adapter tar IN MEMORY with the same checks as kaggle_eval_adapter.check_adapter_tar
     (one adapter_config.json + one adapter_model.safetensors, LoRA, base Qwen/Qwen3.5-4B, lora_A/B tensors);
  2. stage data/release/hf_model/: the two adapter files and README.md = release/MODEL_CARD.md with the
     front-matter licence filled in from --license; print the sha256 of every file;
  3. with --confirm only: refuse if the card still has draft markers ("_pending_", "_Owner:", "DRAFT") or no
     --license, then create the repo (PRIVATE unless --public) and upload the folder in one commit.
Without --confirm nothing touches the network.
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
from kaggle_eval_adapter import check_adapter_tar  # noqa: E402

CARD = ROOT / "release" / "MODEL_CARD.md"
STAGE = ROOT / "data" / "release" / "hf_model"
TAR = ROOT / "data" / "models" / "train_v2" / "feb9e7a8-b80f-43a3-97c5-dd94b69a07d7.tgz"   # released adapter: v2
DRAFT_MARKERS = ("_pending_", "_Owner:", "DRAFT")


def draft_markers(text: str) -> list[str]:
    return [m for m in DRAFT_MARKERS if m in text]


def card_with_license(text: str, license_id: str | None) -> str:
    """Put `license: <id>` into the YAML front matter (replacing any license line)."""
    if not license_id:
        return text
    head, sep, rest = text.partition("\n---\n")
    if not text.startswith("---\n") or not sep:
        raise SystemExit("model card has no YAML front matter")
    head = re.sub(r"(?m)^license:.*\n?", "", head).rstrip("\n") + f"\nlicense: {license_id}"
    return head + sep + rest


def stage(tar: Path, license_id: str | None, out: Path = STAGE) -> dict:
    files = check_adapter_tar(tar)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    (out / "README.md").write_text(card_with_license(CARD.read_text(encoding="utf-8"), license_id), encoding="utf-8")
    return {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in sorted(out.iterdir())}


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="<user or org>/<name>")
    ap.add_argument("--tar", default=str(TAR))
    ap.add_argument("--license", help="Hugging Face licence id; the OWNER decides it (no default)")
    ap.add_argument("--public", action="store_true", help="default: private repo")
    ap.add_argument("--confirm", action="store_true", help="actually create and upload (default: dry run)")
    args = ap.parse_args()
    manifest = stage(Path(args.tar), args.license)
    readme = (STAGE / "README.md").read_text(encoding="utf-8")
    print(json.dumps({"repo": args.repo, "private": not args.public, "staged": str(STAGE), "files": manifest,
                      "license": args.license, "draft_markers_in_card": draft_markers(readme)}, indent=1))
    if not args.confirm:
        print("DRY RUN: nothing uploaded. Add --license and --confirm to publish.")
        return 0
    if draft_markers(readme) or not args.license:
        raise SystemExit("refusing: the card still has draft markers or no --license was given")
    from dotenv import dotenv_values
    from drift.net import use_system_certificates
    from huggingface_hub import HfApi
    token = dotenv_values(ROOT / ".env").get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN missing in .env")
    use_system_certificates()
    api = HfApi(token=token)
    api.create_repo(args.repo, repo_type="model", private=not args.public, exist_ok=True)
    info = api.upload_folder(repo_id=args.repo, folder_path=str(STAGE), repo_type="model",
                             commit_message="selector-repair LoRA adapter v1 + model card")
    print("uploaded:", info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
