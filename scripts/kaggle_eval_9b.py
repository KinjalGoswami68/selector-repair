r"""Kaggle normal eval of Qwen/Qwen3.5-9B: untuned AND + the run-3 LoRA adapter (one kernel, two passes), then score.

    .venv\Scripts\python scripts\kaggle_eval_9b.py --tar <9B adapter .tgz> [--run qwen35_9b_lora_v2] [--dry-run]

Owner, 10 Dec 2026:
  - normal decoding only (no beam), same prompts and settings as the 4B runs; both T4s if needed;
  - Kaggle order: the running v2 beam and untuned 4B beam kernels finish first, then the 9B eval;
  - if 9B does not fit or fails twice: stop and tell the owner (v2 4B stays the default release).
Steps:
  1. check the adapter tar in memory (LoRA, base named Qwen3.5-9B), package data/kaggle/adapter_9b/ for the PRIVATE
     dataset <user>/selector-repair-adapter-9b, write notebooks/kaggle_9b_eval (scripts/make_kaggle_9b_notebook.py);
  2. wait until the beam kernels (selector-repair-qwen35-4b-beam4-v2 / -untuned) are no longer queued or running;
  3. push the dataset and the kernel; wait; download to data/preds/kaggle_9b_<run>/try<n>/. If the kernel failed
     because the model does not fit (fewer than 2 GPUs, or CUDA out of memory) -> stop at once (exit 3): the same
     push would fail the same way. Any other failure -> one more try; a second failure -> stop (exit 3);
  4. copy preds to data/preds/<tag>__<set>.jsonl for qwen35_9b_untuned and <run>, score each with evaluate.py,
     then scripts/metrics_table.py. No combiner rows (owner asked for the two model rows only).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from drift.console import utf8_stdout  # noqa: E402
from kaggle_eval_adapter import (SETS, USER, check_adapter_tar, kaggle, package, push_dataset,  # noqa: E402
                                 run_py, wait_kernel)

MODEL_9B = "Qwen/Qwen3.5-9B"
UNTUNED_TAG = "qwen35_9b_untuned"
SLUG = "selector-repair-adapter-9b"
KERNEL = "selector-repair-qwen35-9b-eval"
KERNEL_DIR = ROOT / "notebooks" / "kaggle_9b_eval"
PKG = ROOT / "data" / "kaggle" / "adapter_9b"
PREDS = ROOT / "data" / "preds"
WAIT_FOR = ("selector-repair-qwen35-4b-beam4-v2", "selector-repair-qwen35-4b-beam4-untuned")
DOES_NOT_FIT = ("needs 2 T4 GPUs", "OutOfMemoryError", "CUDA out of memory")


def kernel_busy(slug: str) -> bool:
    out = kaggle("kernels", "status", f"{USER}/{slug}", check=False)
    s = (out.stdout + out.stderr).lower()
    return "queued" in s or "running" in s


def wait_for_beams(max_hours: float = 16.0) -> None:
    end = time.time() + max_hours * 3600
    while time.time() < end:
        busy = [k for k in WAIT_FOR if kernel_busy(k)]
        if not busy:
            print("beam kernels done (or absent): starting the 9B eval", flush=True)
            return
        print(f"waiting for {busy} to finish first (owner's Kaggle order)", flush=True)
        time.sleep(300)
    raise SystemExit(f"beam kernels still busy after {max_hours} h")


def failure_reason(folder: Path) -> str | None:
    """'does_not_fit' if any downloaded file (kernel log included) shows the GPU-count stop or a CUDA OOM."""
    for f in folder.rglob("*"):
        if f.is_file() and f.suffix in (".log", ".txt", ".json", ".ipynb", ""):
            text = f.read_text(encoding="utf-8", errors="replace")
            if any(m in text for m in DOES_NOT_FIT):
                return "does_not_fit"
    return None


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True)
    ap.add_argument("--run", default="qwen35_9b_lora_v2")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    tar = Path(args.tar).resolve()
    files = check_adapter_tar(tar, base=MODEL_9B)
    cfg = package(files, args.run, tar.name, out=PKG, slug=SLUG, title="selector-repair adapter 9b (private)",
                  base=MODEL_9B)
    from make_kaggle_9b_notebook import write
    write(USER, SLUG, kernel_slug=KERNEL)
    print("adapter ok, packaged:", json.dumps(cfg), flush=True)
    if args.dry_run:
        print("dry run: nothing pushed")
        return 0
    wait_for_beams()
    push_dataset(args.run, pkg=PKG, slug=SLUG)
    base_out = PREDS / f"kaggle_9b_{args.run}"
    out = None
    for attempt in (1, 2):
        kaggle("kernels", "push", "-p", str(KERNEL_DIR))
        state = wait_kernel(max_hours=10.0, slug=KERNEL)
        out = base_out / f"try{attempt}"
        out.mkdir(parents=True, exist_ok=True)
        kaggle("kernels", "output", f"{USER}/{KERNEL}", "-p", str(out), check=False)
        if state == "complete":
            break
        reason = failure_reason(out)
        print(f"9B kernel try {attempt}: status {state}, reason {reason or 'unknown'}; output in {out}", flush=True)
        if reason == "does_not_fit":
            print("STOP: Qwen3.5-9B does not fit on this Kaggle machine (owner: stop and tell me). "
                  "v2 4B stays the default release.", flush=True)
            return 3
        if attempt == 2:
            print("STOP: the 9B eval failed twice (owner: stop and tell me). v2 4B stays the default release.",
                  flush=True)
            return 3
    for tag in (UNTUNED_TAG, args.run):
        for s in SETS:
            src = out / f"preds_{tag}__{s}.jsonl"
            if not src.exists():
                raise SystemExit(f"missing {src.name} in the kernel output")
            shutil.copyfile(src, PREDS / f"{tag}__{s}.jsonl")
            run_py("scripts/evaluate.py", "--pred", str(PREDS / f"{tag}__{s}.jsonl"),
                   "--test", str(ROOT / "data" / "rows" / f"{s}.jsonl"), "--name", tag)
    run_py("scripts/metrics_table.py")
    print("done: data/eval/ has the scores; run_info.json is in", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
