r"""Evaluate a LoRA adapter from AutoScientist on Kaggle: check, package, push, wait, download, score, combine.

    .venv\Scripts\python scripts\kaggle_eval_adapter.py --tar <downloaded adapter .tgz/.tar> [--run qwen35_4b_lora_v1]
        [--dry-run]            # check + package + write the notebook only; nothing is pushed

Steps:
  1. read the tar IN MEMORY (never extracted, so archive paths cannot write anywhere): exactly one
     adapter_config.json and one adapter_model.safetensors (any folder); the config must parse, be LoRA, and name
     Qwen/Qwen3.5-4B as its base; the safetensors header must parse and hold lora_A/lora_B tensors;
  2. package data/kaggle/adapter/ (gitignored): the two files + eval_config.json (run name, sha256, source tar)
     + dataset-metadata.json for the PRIVATE dataset <user>/selector-repair-adapter-v1 (new version if it exists);
  3. wait until the dataset version is ready, write and push notebooks/kaggle_tuned_eval (GPU T4, private);
  4. poll the kernel every 60 s; download its output to data/preds/kaggle_<run>/, copy the predictions to
     data/preds/<run>__<set>.jsonl;
  5. score each set with scripts/evaluate.py (name <run>), then scripts/combine_preds.py --model <run>
     (cutoff tuned on VAL only; the combiner refuses test sets for tuning).
Kaggle calls go through scripts/kaggle_cli.py (truststore) with Windows paths (the CLI mangles forward slashes).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from drift.console import utf8_stdout  # noqa: E402

USER = "kinjalgoswami12"
ADAPTER_SLUG = "selector-repair-adapter-v1"
KERNEL_SLUG = "selector-repair-qwen35-4b-lora-eval"
BASE = "Qwen/Qwen3.5-4B"
PKG = ROOT / "data" / "kaggle" / "adapter"
KERNEL_DIR = ROOT / "notebooks" / "kaggle_tuned_eval"
PREDS = ROOT / "data" / "preds"
SETS = ("val_real_v1", "val_swde_v1", "test_real_v1", "test_swde_v1")
NEEDED = ("adapter_config.json", "adapter_model.safetensors")
PY = sys.executable


# ------------------------------------------------------------------ 1. check the tar

def safetensors_keys(data: bytes) -> list[str]:
    """Tensor names from a safetensors header (8-byte little-endian length + JSON), no torch needed."""
    if len(data) < 8:
        raise ValueError("file too short for safetensors")
    (n,) = struct.unpack("<Q", data[:8])
    if n <= 0 or 8 + n > len(data):
        raise ValueError("bad safetensors header length")
    header = json.loads(data[8:8 + n].decode("utf-8"))
    return [k for k in header if k != "__metadata__"]


def check_adapter_tar(path: Path, base: str = BASE) -> dict[str, bytes]:
    """-> {"adapter_config.json": bytes, "adapter_model.safetensors": bytes}; SystemExit with the reason if not ok."""
    try:
        tf = tarfile.open(path)
    except (tarfile.TarError, OSError) as exc:
        raise SystemExit(f"{path}: not a readable tar ({exc})") from exc
    found: dict[str, list] = {n: [] for n in NEEDED}
    with tf:
        for m in tf.getmembers():
            name = m.name.replace("\\", "/").rsplit("/", 1)[-1]
            if m.isfile() and name in found:
                found[name].append(tf.extractfile(m).read())
    for name, hits in found.items():
        if len(hits) != 1:
            raise SystemExit(f"{path}: expected exactly one {name}, found {len(hits)}")
    files = {n: hits[0] for n, hits in found.items()}
    try:
        cfg = json.loads(files["adapter_config.json"].decode("utf-8"))
    except ValueError as exc:
        raise SystemExit(f"adapter_config.json is not JSON ({exc})") from exc
    if str(cfg.get("peft_type", "")).upper() != "LORA":
        raise SystemExit(f"adapter_config.json: peft_type {cfg.get('peft_type')!r}, expected LORA")
    got = str(cfg.get("base_model_name_or_path") or "")
    if got.rstrip("/").split("/")[-1].lower() != base.split("/")[-1].lower():
        raise SystemExit(f"adapter base model {got!r} is not {base}")
    try:
        keys = safetensors_keys(files["adapter_model.safetensors"])
    except (ValueError, UnicodeDecodeError) as exc:
        raise SystemExit(f"adapter_model.safetensors: {exc}") from exc
    if not any("lora_A" in k for k in keys) or not any("lora_B" in k for k in keys):
        raise SystemExit(f"adapter_model.safetensors holds no lora_A/lora_B tensors ({len(keys)} tensors)")
    return files


# ------------------------------------------------------------------ 2. package

def package(files: dict[str, bytes], run: str, tar_name: str, user: str = USER, out: Path = PKG,
            slug: str = ADAPTER_SLUG, extra: dict | None = None, title: str = "selector-repair adapter v1 (private)",
            base: str = BASE) -> dict:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    cfg = {"run": run, "base_model": base, "source_tar": tar_name,
           "sha256": {n: hashlib.sha256(d).hexdigest() for n, d in files.items()}, **(extra or {})}
    (out / "eval_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (out / "dataset-metadata.json").write_text(json.dumps({
        "title": title, "id": f"{user}/{slug}",
        "licenses": [{"name": "unknown"}]}, indent=2) + "\n", encoding="utf-8")
    return cfg


# ------------------------------------------------------------------ 3-5. Kaggle

def kaggle(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    p = subprocess.run([PY, str(ROOT / "scripts" / "kaggle_cli.py"), *args], cwd=ROOT, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    print(f"kaggle {' '.join(args)} -> exit {p.returncode}\n{(p.stdout + p.stderr).strip()[:1500]}", flush=True)
    if check and p.returncode != 0:
        raise SystemExit(f"kaggle {args[0]} {args[1] if len(args) > 1 else ''} failed")
    return p


def push_dataset(run: str, pkg: Path = PKG, slug: str = ADAPTER_SLUG) -> None:
    p = kaggle("datasets", "version", "-p", str(pkg), "-m", f"adapter for {run}", check=False)
    if p.returncode != 0 or "not found" in (p.stdout + p.stderr).lower():
        kaggle("datasets", "create", "-p", str(pkg))          # private by default
    for _ in range(60):
        s = kaggle("datasets", "status", f"{USER}/{slug}", check=False)
        if "ready" in s.stdout.lower():
            return
        time.sleep(30)
    raise SystemExit("adapter dataset not ready after 30 min")


def wait_kernel(max_hours: float = 4.0, slug: str = KERNEL_SLUG) -> str:
    end = time.time() + max_hours * 3600
    while time.time() < end:
        # read only Kaggle's status value: a network error message also contains the word "error" (12 Dec 2026)
        m = re.search(r"KernelWorkerStatus\.(\w+)", kaggle("kernels", "status", f"{USER}/{slug}", check=False).stdout)
        s = m.group(1).lower() if m else ""
        for word in ("complete", "error", "cancel"):
            if word in s:
                return word
        time.sleep(60)
    raise SystemExit(f"kernel not finished after {max_hours} h")


def run_py(*args: str) -> str:
    p = subprocess.run([PY, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(p.stdout[-4000:], p.stderr[-2000:] if p.returncode else "", flush=True)
    if p.returncode != 0:
        raise SystemExit(f"{args[0]} failed")
    return p.stdout


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True)
    ap.add_argument("--run", default="qwen35_4b_lora_v1")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    tar = Path(args.tar).resolve()
    files = check_adapter_tar(tar)
    cfg = package(files, args.run, tar.name)
    from make_kaggle_tuned_notebook import write
    write(USER, ADAPTER_SLUG, kernel_slug=KERNEL_SLUG)
    print(f"adapter ok, packaged in {PKG}: {json.dumps(cfg)}")
    if args.dry_run:
        print("dry run: nothing pushed")
        return 0
    push_dataset(args.run)
    kaggle("kernels", "push", "-p", str(KERNEL_DIR))
    state = wait_kernel()
    out = PREDS / f"kaggle_{args.run}"
    out.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", f"{USER}/{KERNEL_SLUG}", "-p", str(out))
    if state != "complete":
        raise SystemExit(f"kernel finished with status {state}; log downloaded to {out}")
    for s in SETS:
        src = out / f"preds_{args.run}__{s}.jsonl"
        if not src.exists():
            raise SystemExit(f"missing {src.name} in the kernel output")
        shutil.copyfile(src, PREDS / f"{args.run}__{s}.jsonl")
        run_py("scripts/evaluate.py", "--pred", str(PREDS / f"{args.run}__{s}.jsonl"),
               "--test", str(ROOT / "data" / "rows" / f"{s}.jsonl"), "--name", args.run)
    run_py("scripts/combine_preds.py", "--model", args.run, "--name", f"text_search_then_{args.run}")
    print("done: data/eval/ has the scores; run_info.json is in", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
