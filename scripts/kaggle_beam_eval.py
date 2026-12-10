r"""Verify-and-pick on Kaggle: top-4 beam candidates for the untuned model and a LoRA adapter, then pick + score.

    .venv\Scripts\python scripts\kaggle_beam_eval.py --tar <adapter .tgz> --run qwen35_4b_lora_v1 [--no-untuned]
        [--dry-run]

Steps (same Kaggle plumbing as scripts/kaggle_eval_adapter.py, but its OWN private dataset and kernel, so a v2 eval
pushing to selector-repair-adapter-v1 can never swap the adapter under this run):
  1. check the adapter tar in memory; package data/kaggle/adapter_beam/ for <user>/selector-repair-adapter-beam with
     eval_config.json (run name, with_untuned);
  2. write notebooks/kaggle_beam_eval (scripts/make_kaggle_beam_notebook.py), push the dataset version and the kernel;
  3. wait (up to 11 h: two passes of beam search), download the output to data/preds/kaggle_beam4_<run>/, copy each
     preds_beam4_<tag>__<set>.jsonl to data/preds/beam4_<tag>__<set>.jsonl;
  4. scripts/verify_pick.py for each tag: VAL sets first, then TEST sets;
  5. scripts/combine_preds.py --model <run>_verify (cutoff tuned on val only).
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
from kaggle_eval_adapter import USER, check_adapter_tar, kaggle, package, push_dataset, wait_kernel  # noqa: E402

SLUG = "selector-repair-adapter-beam"          # + "-<v1|v2>": one dataset and one kernel PER run, so the v2 run
KERNEL = "selector-repair-qwen35-4b-beam4"       # can start while v1's is still going without touching it
KERNEL_DIR = ROOT / "notebooks" / "kaggle_beam_eval"
PREDS = ROOT / "data" / "preds"
VAL = ("val_real_v1", "val_swde_v1")
TEST = ("test_real_v1", "test_swde_v1")
UNTUNED = "qwen35_4b_untuned"


def run_py(*args: str) -> str:
    p = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    print(p.stdout[-4000:], p.stderr[-2000:] if p.returncode else "", flush=True)
    if p.returncode != 0:
        raise SystemExit(f"{args[0]} failed")
    return p.stdout


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True)
    ap.add_argument("--run", required=True, help="e.g. qwen35_4b_lora_v1")
    ap.add_argument("--no-untuned", action="store_true", help="skip pass 1 (the untuned candidates already exist)")
    ap.add_argument("--untuned-only", action="store_true",
                    help="only the untuned pass (the adapter is loaded for its checks, no tuned candidates); "
                         "its own dataset and kernel (-untuned)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.untuned_only and args.no_untuned:
        raise SystemExit("--untuned-only and --no-untuned contradict each other")
    tar = Path(args.tar).resolve()
    tag = "untuned" if args.untuned_only else args.run.rsplit("_", 1)[-1]     # qwen35_4b_lora_v1 -> v1
    slug, kernel = f"{SLUG}-{tag}", f"{KERNEL}-{tag}"
    pkg = ROOT / "data" / "kaggle" / f"adapter_beam_{tag}"
    files = check_adapter_tar(tar)
    cfg = package(files, args.run, tar.name, out=pkg, slug=slug,
                  extra={"with_untuned": not args.no_untuned, "with_tuned": not args.untuned_only},
                  title=f"selector-repair adapter {tag} beam eval")  # Kaggle: 6-50 chars
    from make_kaggle_beam_notebook import write
    write(USER, slug, kernel_slug=kernel)
    print("adapter ok, packaged:", json.dumps(cfg))
    if args.dry_run:
        print("dry run: nothing pushed")
        return 0
    push_dataset(args.run, pkg=pkg, slug=slug)
    kaggle("kernels", "push", "-p", str(KERNEL_DIR))
    state = wait_kernel(max_hours=11.0, slug=kernel)
    out = PREDS / (f"kaggle_beam4_{UNTUNED}" if args.untuned_only else f"kaggle_beam4_{args.run}")
    out.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", f"{USER}/{kernel}", "-p", str(out))
    if state != "complete":
        raise SystemExit(f"kernel finished with status {state}; log downloaded to {out}")
    tags = ([] if args.no_untuned else [UNTUNED]) + ([] if args.untuned_only else [args.run])
    for tag in tags:
        for s in VAL + TEST:
            src = out / f"preds_beam4_{tag}__{s}.jsonl"
            if not src.exists():
                raise SystemExit(f"missing {src.name} in the kernel output")
            shutil.copyfile(src, PREDS / f"beam4_{tag}__{s}.jsonl")
    for tag in tags:                                   # VAL first, then TEST (owner, 10 Dec 2026)
        run_py("scripts/verify_pick.py", "--model", tag, "--sets", *VAL)
    for tag in tags:
        run_py("scripts/verify_pick.py", "--model", tag, "--sets", *TEST)
    if not args.untuned_only:
        run_py("scripts/combine_preds.py", "--model", f"{args.run}_verify",
               "--name", f"text_search_then_{args.run}_verify")
    run_py("scripts/metrics_table.py")
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
