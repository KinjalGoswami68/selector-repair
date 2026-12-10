r"""Write notebooks/kaggle_tuned_eval/qwen35_4b_lora_eval.ipynb: Qwen/Qwen3.5-4B + a LoRA adapter (peft).

    .venv\Scripts\python scripts\make_kaggle_tuned_notebook.py

The cells are DERIVED from the untuned notebook (scripts/make_kaggle_notebook.py CELLS) by a fixed list of
replacements, each of which must hit exactly once, so prompts, chat template, thinking OFF, greedy decoding,
max 128 new tokens, batch 4 and fp16 stay identical to the untuned run. The only differences:
  - transformers is pinned to 5.27.0 (the version the untuned run got from `pip -U`), plus peft; torchao is
    uninstalled (Kaggle's 0.10.0 makes current peft raise ImportError; inference does not use it);
  - the adapter (adapter_config.json + adapter_model.safetensors) is found in the mounted adapter dataset and
    loaded with peft.PeftModel on top of the base model; the notebook STOPS if no LoRA weight was loaded
    (all lora_B still zero) or the adapter's base model is not Qwen/Qwen3.5-4B;
  - the run name comes from eval_config.json in the adapter dataset (written by scripts/kaggle_eval_adapter.py);
  - run_info.json also records peft, the adapter config and the adapter files' sha256.
Nothing here pushes to Kaggle.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from drift.console import utf8_stdout  # noqa: E402
from make_kaggle_notebook import CELLS as UNTUNED  # noqa: E402

OUT_DIR = ROOT / "notebooks" / "kaggle_tuned_eval"
NOTEBOOK = "qwen35_4b_lora_eval.ipynb"

HEADER = """# selector-repair: Qwen/Qwen3.5-4B + LoRA adapter (AutoScientist), evaluation

Identical to the untuned baseline notebook (same precomputed prompts, chat template with thinking OFF, greedy,
max 128 new tokens, batch 4, fp16, transformers 5.27.0), plus the LoRA adapter loaded with peft.
Sets: val_real_v1, val_swde_v1 (combiner cutoff), test_real_v1, test_swde_v1.
Outputs: `/kaggle/working/preds_<run>__<set>.jsonl` with `{"id", "output"}` per row, and run_info.json."""

ADAPTER_CELL = """INPUT = '/kaggle/input'
cfg_hits = sorted(glob.glob(f'{INPUT}/**/adapter_config.json', recursive=True))
if len(cfg_hits) != 1:
    raise SystemExit(f'expected exactly one adapter_config.json under {INPUT}, found {cfg_hits}')
ADAPTER = os.path.dirname(cfg_hits[0])
for need in ('adapter_config.json', 'adapter_model.safetensors', 'eval_config.json'):
    if not os.path.exists(os.path.join(ADAPTER, need)):
        raise SystemExit(f'{need} missing in {ADAPTER}: {os.listdir(ADAPTER)}')
ADAPTER_CONFIG = json.load(open(os.path.join(ADAPTER, 'adapter_config.json')))
EVAL_CONFIG = json.load(open(os.path.join(ADAPTER, 'eval_config.json')))
RUN = EVAL_CONFIG['run']
base = ADAPTER_CONFIG.get('base_model_name_or_path') or ''
if base.rstrip('/').split('/')[-1].lower() != MODEL.split('/')[-1].lower():
    raise SystemExit(f'adapter base model {base!r} is not {MODEL}')
print('adapter folder:', ADAPTER, os.listdir(ADAPTER))
print('run:', RUN, '| peft_type:', ADAPTER_CONFIG.get('peft_type'), '| r:', ADAPTER_CONFIG.get('r'),
      '| target_modules:', ADAPTER_CONFIG.get('target_modules'))"""

# Run 2 (10 Dec 2026) loaded 0 of 256 tensors: AutoScientist trained on the multimodal Qwen3.5 wrapper, whose text
# layers are named model.language_model.layers.N, while AutoModelForCausalLM (the untuned run's class, kept) names
# them model.layers.N. So: let peft build the LoRA modules, then load the file ourselves under the ONE name mapping
# that matches every tensor, and stop unless all tensors land and every lora_B is non-zero.
LOAD_ADAPTER = """from peft import PeftModel, set_peft_model_state_dict
from safetensors.torch import load_file
model = PeftModel.from_pretrained(model, ADAPTER)
want = {n.replace('.default', '') for n in model.state_dict() if 'lora_' in n}
raw = load_file(os.path.join(ADAPTER, 'adapter_model.safetensors'))
KEY_MAPPING = None
for old, new in (('', ''), ('model.language_model.', 'model.')):
    mapped = {k.replace(old, new) if old else k: v for k, v in raw.items()}
    if set(mapped) == want:
        KEY_MAPPING = (old, new)
        break
if KEY_MAPPING is None:
    raise SystemExit(f'adapter names do not match the model: e.g. file {sorted(raw)[:2]} vs model {sorted(want)[:2]}')
res = set_peft_model_state_dict(model, mapped)
bad = [k for k in getattr(res, 'unexpected_keys', []) if 'lora_' in k]
if bad:
    raise SystemExit(f'unexpected adapter keys: {bad[:3]}')
lora_b = [p for n, p in model.named_parameters() if 'lora_B' in n]
LORA_MODULES = len(lora_b)
LORA_B_NONZERO = sum(int(p.detach().abs().sum().item() > 0) for p in lora_b)
LORA_TENSORS_LOADED = len(mapped)
print('key mapping:', KEY_MAPPING, '| tensors loaded:', LORA_TENSORS_LOADED, '| LoRA B matrices:', LORA_MODULES,
      'non-zero:', LORA_B_NONZERO)
if LORA_MODULES == 0 or LORA_B_NONZERO != LORA_MODULES or LORA_TENSORS_LOADED != 2 * LORA_MODULES:
    raise SystemExit('the LoRA weights were not all loaded into the model: stopping')
model.eval()"""

# (cell index, old text, new text): every old text must occur exactly once in that cell
EDITS = [
    # torchao: Kaggle's image has 0.10.0 and current peft refuses any torchao < 0.16 when it is installed
    # (ImportError in PeftModel.from_pretrained, run 1 on 10 Dec 2026); fp16 inference does not use it.
    (1, "!pip install -q -U transformers accelerate",
     "!pip install -q transformers==5.27.0 accelerate peft\n!pip uninstall -y -q torchao"),
    (1, "import torch, transformers\n", "import torch, transformers, peft\n"),
    (1, "print(torch.__version__, transformers.__version__,", "print(torch.__version__, transformers.__version__, peft.__version__,"),
    (4, "model.eval()\nprint('loaded with'", LOAD_ADAPTER + "\nprint('loaded with'"),
    (5, "out_path = f'/kaggle/working/preds_qwen35_4b_untuned__{name}.jsonl'",
     "out_path = f'/kaggle/working/preds_{RUN}__{name}.jsonl'"),
    (6, "info = {'model': MODEL, ",
     "import hashlib\n"
     "sha = {f: hashlib.sha256(open(os.path.join(ADAPTER, f), 'rb').read()).hexdigest()\n"
     "       for f in ('adapter_config.json', 'adapter_model.safetensors')}\n"
     "info = {'model': MODEL, 'run': RUN, 'adapter_config': ADAPTER_CONFIG, 'adapter_sha256': sha,\n"
     "        'eval_config': EVAL_CONFIG, 'peft': peft.__version__, 'lora_modules': LORA_MODULES,\n"
     "        'lora_b_nonzero': LORA_B_NONZERO, 'key_mapping': KEY_MAPPING,\n"
     "        'lora_tensors_loaded': LORA_TENSORS_LOADED, "),
]


def tuned_cells() -> list[tuple[str, str]]:
    cells = [list(c) for c in UNTUNED]
    cells[0][1] = HEADER
    for i, old, new in EDITS:
        n = cells[i][1].count(old)
        if n != 1:
            raise SystemExit(f"cell {i}: expected the text once, found {n} times: {old[:60]!r}")
        cells[i][1] = cells[i][1].replace(old, new)
    cells.insert(3, ["code", ADAPTER_CELL])            # after the dataset cell (needs MODEL, glob, os, json)
    return [tuple(c) for c in cells]


def notebook(cells) -> dict:
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}},
          "cells": []}
    for i, (kind, src) in enumerate(cells):
        cell = {"cell_type": kind, "id": f"c{i}", "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        nb["cells"].append(cell)
    return nb


def write(user: str = "kinjalgoswami12", adapter_slug: str = "selector-repair-adapter-v1",
          eval_slug: str = "selector-repair-eval-v1", kernel_slug: str = "selector-repair-qwen35-4b-lora-eval") -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / NOTEBOOK).write_text(json.dumps(notebook(tuned_cells()), indent=1, ensure_ascii=False) + "\n",
                                    encoding="utf-8")
    meta = {"id": f"{user}/{kernel_slug}", "title": kernel_slug.replace("-", " "), "code_file": NOTEBOOK,
            "language": "python", "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true",
            "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [f"{user}/{eval_slug}", f"{user}/{adapter_slug}"],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return OUT_DIR / NOTEBOOK


def main() -> int:
    utf8_stdout()
    print(f"wrote {write()} and kernel-metadata.json; nothing pushed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
