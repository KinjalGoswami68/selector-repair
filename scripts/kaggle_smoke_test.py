r"""Smoke test of the model card's "Use it" path on a Kaggle GPU (private kernel). Nothing runs locally.

    .venv\Scripts\python scripts\kaggle_smoke_test.py            # package, push, wait, download, print
    .venv\Scripts\python scripts\kaggle_smoke_test.py --dry-run  # write the files only

Steps:
  1. code: `git archive HEAD` (committed code only) -> private Kaggle dataset <user>/selector-repair-code;
  2. adapter: the PRIVATE Kaggle model instance (no HF token anywhere), mounted read-only by the kernel and passed to
     demo/logic.real_model_fn() through SELECTOR_REPAIR_ADAPTER (a local folder);
  3. the kernel installs requirements.txt + transformers 5.27.0/peft (as the eval notebooks), then runs the python
     block under "## Use it" in release/MODEL_CARD.md VERBATIM on the loud page (its arguments are the block's own:
     "price", "span.price", "$25.00"), and heal() with the same model_fn on 3 hand-made pages (loud, silent, gone),
     recording the model's 4 raw answers;
  4. output smoke_results.json -> data/kaggle/smoke_test/ (gitignored); printed here.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from drift.console import utf8_stdout  # noqa: E402
from kaggle_eval_adapter import USER, kaggle, wait_kernel  # noqa: E402
from make_kaggle_tuned_notebook import notebook  # noqa: E402

CODE_SLUG = "selector-repair-code"
KERNEL_SLUG = "selector-repair-smoke-test"
MODEL_SOURCE = f"{USER}/selector-repair-qwen35-4b-lora/transformers/v2/1"
WORK = ROOT / "data" / "kaggle" / "smoke_test"
WORK_CPU = ROOT / "data" / "kaggle" / "smoke_test_cpu"   # --cpu: same pages, 4 beams, float32 on Kaggle CPU

# hand-made pages; the true value is never passed to heal(), only the last known value
CASES = [
    {"case": "loud", "field": "price", "old_selector": "span.price", "last_known_value": "$25.00",
     "expect": "$25.00",
     "html": '<html><body><div class="product-card"><h1 class="product-title">Blue Cotton Shirt</h1>'
             '<div class="pricing"><span class="amount" data-testid="product-price">$25.00</span></div>'
             '<p class="desc">Soft cotton shirt, regular fit.</p></div></body></html>'},
    {"case": "silent", "field": "price", "old_selector": "div.info > span:nth-child(2)", "last_known_value": "$21.50",
     "expect": "$19.99",
     "html": '<html><body><h1>Trail Running Shoe</h1><div class="info"><span class="brand">Acme</span>'
             '<span class="stock">In stock</span><span class="price-now">$19.99</span></div>'
             '<p class="ship">Free delivery over $50</p></body></html>'},
    {"case": "gone", "field": "rating", "old_selector": "span.rating-value", "last_known_value": "4.5",
     "expect": None,
     "html": '<html><body><h1 class="name">Ceramic Mug</h1><span class="price">$12.00</span>'
             '<p class="details">Dishwasher safe, 350 ml.</p><div class="shipping">Ships in 2 days</div>'
             '</body></html>'},
]


def use_it_block() -> str:
    card = (ROOT / "release" / "MODEL_CARD.md").read_text(encoding="utf-8")
    section = card[card.index("## Use it\n"):]
    m = re.search(r"```python\n(.*?)```", section, re.S)
    block = m.group(1)
    for needed in ('real_model_fn()', 'heal(new_page_html, "price", "span.price", "$25.00", model_fn)'):
        if needed not in block:
            raise SystemExit(f"the Use it block changed: {needed!r} not found; update CASES[0]")
    return block


SETUP = r"""import glob, os, shutil, subprocess, sys, zipfile
hits = glob.glob('/kaggle/input/**/src/drift/heal.py', recursive=True)
if not hits:                                    # uploaded as a zip and not unpacked
    z = glob.glob('/kaggle/input/**/repo*.zip', recursive=True)[0]
    zipfile.ZipFile(z).extractall('/kaggle/working/unz')
    hits = glob.glob('/kaggle/working/unz/**/src/drift/heal.py', recursive=True)
REPO = '/kaggle/working/repo'
shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(hits[0]))), REPO, dirs_exist_ok=True)
os.chdir(REPO)
print('repo:', sorted(os.listdir(REPO)))
!pip install -q -r requirements.txt
!pip install -q transformers==5.27.0 accelerate peft
!pip uninstall -y -q torchao
cfg = glob.glob('/kaggle/input/**/adapter_config.json', recursive=True)
assert len(cfg) == 1, cfg
os.environ['SELECTOR_REPAIR_ADAPTER'] = os.path.dirname(cfg[0])
print('adapter folder:', os.environ['SELECTOR_REPAIR_ADAPTER'], sorted(os.listdir(os.environ['SELECTOR_REPAIR_ADAPTER'])))
import torch
DEVICE = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU (no GPU), float32'
print('device:', DEVICE)"""

RUN = r"""import json, hashlib, transformers, peft, torch
CASES = json.loads(%r)
USE_IT = %r
results = {'use_it_block_verbatim': None, 'cases': []}
c = CASES[0]
ns = {'new_page_html': c['html']}
exec(USE_IT, ns)                                  # the card's block, unchanged
results['use_it_block_verbatim'] = {k: ns['result'][k] for k in ns['result']}
results['use_it_block_verbatim']['price_variable'] = ns.get('price')
model_fn = ns['model_fn']
heal = ns['heal']
for c in CASES:
    raw = []
    def recording(prompt):
        r = model_fn(prompt); raw.append(r); return r
    out = heal(c['html'], c['field'], c['old_selector'], c['last_known_value'], recording)
    ok = (out['status'] == 'gone') if c['expect'] is None else (out.get('value') == c['expect'])
    results['cases'].append({'case': c['case'], 'field': c['field'], 'old_selector': c['old_selector'],
                             'last_known_value': c['last_known_value'], 'expected': c['expect'], 'result': out,
                             'model_answers': raw[0] if raw else None, 'as_expected': ok})
ad = os.environ['SELECTOR_REPAIR_ADAPTER']
results['ran_on'] = DEVICE
results['run_info'] = {'device': DEVICE, 'transformers': transformers.__version__,
                       'peft': peft.__version__, 'torch': torch.__version__, 'adapter_folder': ad,
                       'adapter_sha256': {f: hashlib.sha256(open(os.path.join(ad, f), 'rb').read()).hexdigest()
                                          for f in ('adapter_config.json', 'adapter_model.safetensors')}}
json.dump(results, open('/kaggle/working/smoke_results.json', 'w'), indent=2, ensure_ascii=False, default=str)
print(json.dumps(results, indent=2, ensure_ascii=False, default=str))"""


def write(cpu: bool = False) -> Path:
    """Package the code and the kernel; returns the work folder. cpu: no GPU, own slug and folder."""
    work, slug = (WORK_CPU, KERNEL_SLUG + "-cpu") if cpu else (WORK, KERNEL_SLUG)
    if work.exists():
        shutil.rmtree(work)
    code = work / "code"
    (code / "repo").mkdir(parents=True)
    tar = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(code / "repo", filter="data")
    (code / "dataset-metadata.json").write_text(json.dumps(
        {"title": CODE_SLUG, "id": f"{USER}/{CODE_SLUG}", "licenses": [{"name": "apache-2.0"}]}, indent=2))
    kern = work / "kernel"
    kern.mkdir()
    title = "# selector-repair: smoke test of the model card's Use it block" + (" (Kaggle CPU, float32)" if cpu else "")
    cells = [("markdown", title), ("code", SETUP), ("code", RUN % (json.dumps(CASES), use_it_block()))]
    (kern / "smoke_test.ipynb").write_text(json.dumps(notebook(cells), indent=1, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
    meta = {"id": f"{USER}/{slug}", "title": slug.replace("-", " "), "code_file": "smoke_test.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": "true",
            "enable_gpu": "false" if cpu else "true", "enable_internet": "true",
            "dataset_sources": [f"{USER}/{CODE_SLUG}"], "model_sources": [MODEL_SOURCE],
            "competition_sources": [], "kernel_sources": []}
    if not cpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (kern / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return work


def push_code(work: Path) -> None:
    code = str(work / "code")
    p = kaggle("datasets", "version", "-p", code, "-m", "code at HEAD", "--dir-mode", "zip", check=False)
    if p.returncode != 0 or "not found" in (p.stdout + p.stderr).lower():
        kaggle("datasets", "create", "-p", code, "--dir-mode", "zip")      # private by default
    for _ in range(60):
        if "ready" in kaggle("datasets", "status", f"{USER}/{CODE_SLUG}", check=False).stdout.lower():
            return
        time.sleep(30)
    raise SystemExit("code dataset not ready after 30 min")


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="Kaggle CPU, float32 (slow); own kernel and folder")
    args = ap.parse_args()
    work = write(cpu=args.cpu)
    slug = KERNEL_SLUG + ("-cpu" if args.cpu else "")
    print(f"wrote {work}")
    if args.dry_run:
        return 0
    push_code(work)
    time.sleep(60)                          # let the new dataset version propagate before the kernel mounts it
    kaggle("kernels", "push", "-p", str(work / "kernel"))
    state = wait_kernel(max_hours=8.0 if args.cpu else 2.0, slug=slug)
    out = work / "output"
    kaggle("kernels", "output", f"{USER}/{slug}", "-p", str(out), check=False)
    res = out / "smoke_results.json"
    if state != "complete" or not res.exists():
        raise SystemExit(f"kernel finished with status {state}; log in {out}")
    print(res.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
