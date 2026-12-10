r"""Write notebooks/kaggle_9b_eval/: normal (greedy) eval of Qwen/Qwen3.5-9B untuned AND + its LoRA adapter, one kernel.

    .venv\Scripts\python scripts\make_kaggle_9b_notebook.py

Owner, 10 Dec 2026: run 3 trains Qwen/Qwen3.5-9B on selector-repair-train-v2; evaluate the untuned 9B and the tuned 9B
with normal decoding only (no beam), same prompts and settings as the 4B runs, both T4s if needed.
Cells are DERIVED from the untuned 4B notebook (scripts/make_kaggle_notebook.py CELLS) by fixed replacements that must
each hit exactly once, so prompts, chat template, thinking switch, fp16, greedy decoding, max 128 new tokens and
batch 4 stay identical. Differences:
  - MODEL = Qwen/Qwen3.5-9B; transformers 5.27.0 + peft, torchao uninstalled (as in the tuned 4B notebook);
  - 9.65B parameters in fp16 are about 19.3 GB, more than one T4 (14.56 GiB): the notebook STOPS unless it sees
    2 GPUs, and loads the model with device_map='auto' (layers split over both; same arithmetic);
  - pass 1: untuned -> preds_qwen35_9b_untuned__<set>.jsonl; pass 2: the adapter, loaded with the SAME code and
    guards as the tuned 4B notebook (make_kaggle_tuned_notebook.LOAD_ADAPTER) -> preds_<run>__<set>.jsonl;
  - run_info.json records both passes and the GPU count. Nothing here pushes to Kaggle.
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
from make_kaggle_tuned_notebook import ADAPTER_CELL, LOAD_ADAPTER, notebook  # noqa: E402

OUT_DIR = ROOT / "notebooks" / "kaggle_9b_eval"
NOTEBOOK = "qwen35_9b_eval.ipynb"
MODEL_9B = "Qwen/Qwen3.5-9B"
UNTUNED_TAG = "qwen35_9b_untuned"

HEADER = """# selector-repair: Qwen3.5-9B untuned and + LoRA adapter (normal decoding)

Same prompts, chat template (thinking OFF), fp16, greedy decoding, batch 4 and max 128 new tokens as the 4B baseline
notebook. The 9B model needs both T4 GPUs (device_map='auto'). Pass 1: Qwen/Qwen3.5-9B untuned. Pass 2: + the LoRA
adapter. Outputs: `/kaggle/working/preds_<tag>__<set>.jsonl` and run_info.json."""

PASSES_NEW = f"""TIMINGS = {{}}
TAG = '{UNTUNED_TAG}'
TIMINGS[TAG] = {{name: run(name) for name in SETS}}
print(TAG, TIMINGS[TAG])"""

TUNED_PASS = LOAD_ADAPTER + """
TAG = RUN
TIMINGS[TAG] = {name: run(name) for name in SETS}
print(TAG, TIMINGS[TAG])"""

# (cell index, old text, new text): every old text must occur exactly once in that cell of the UNTUNED notebook
EDITS = [
    (1, "!pip install -q -U transformers accelerate",
     "!pip install -q transformers==5.27.0 accelerate peft\n!pip uninstall -y -q torchao\n"
     "import os\nos.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'   # less fragmentation; before torch"),
    (1, "import torch, transformers\n", "import torch, transformers, peft\n"),
    (2, 'MODEL = "Qwen/Qwen3.5-4B"\n', f'MODEL = "{MODEL_9B}"\n'),
    (2, "BATCH = 4\n", "BATCH = 4\nN_GPUS = torch.cuda.device_count()\nprint('GPUs:', N_GPUS)\n"
                       "if N_GPUS < 2:\n"
                       "    raise SystemExit(f'9B in fp16 (~19.3 GB) needs 2 T4 GPUs, this machine has {N_GPUS}')\n"),
    (4, "device_map='cuda:0')", "device_map='auto')"),
    (5, "out_path = f'/kaggle/working/preds_qwen35_4b_untuned__{name}.jsonl'",
     "out_path = f'/kaggle/working/preds_{TAG}__{name}.jsonl'"),
    (5, "timings = {name: run(name) for name in SETS}\nprint(timings)", PASSES_NEW),
]

INFO_CELL = """import hashlib
sha = {f: hashlib.sha256(open(os.path.join(ADAPTER, f), 'rb').read()).hexdigest()
       for f in ('adapter_config.json', 'adapter_model.safetensors')}
info = {'model': MODEL, 'run': RUN, 'decoding': {'do_sample': False, 'max_new_tokens': MAX_NEW_TOKENS, 'batch': BATCH},
        'adapter_config': ADAPTER_CONFIG, 'adapter_sha256': sha, 'eval_config': EVAL_CONFIG, 'peft': peft.__version__,
        'lora_modules': LORA_MODULES, 'lora_b_nonzero': LORA_B_NONZERO, 'key_mapping': KEY_MAPPING,
        'lora_tensors_loaded': LORA_TENSORS_LOADED, 'model_class': model_class, 'dtype': 'float16',
        'thinking_off_supported': THINKING_OFF_SUPPORTED, 'transformers': transformers.__version__,
        'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0), 'n_gpus': N_GPUS,
        'timings_rows_seconds': TIMINGS, 'dataset_manifest': json.load(open(f'{DATA}/manifest.json'))}
json.dump(info, open('/kaggle/working/run_info.json', 'w'), indent=2)
print(json.dumps({k: v for k, v in info.items() if k != 'dataset_manifest'}, indent=2))"""


def cells_9b() -> list[tuple[str, str]]:
    cells = [list(c) for c in UNTUNED]
    cells[0][1] = HEADER
    for i, old, new in EDITS:
        n = cells[i][1].count(old)
        if n != 1:
            raise SystemExit(f"cell {i}: expected the text once, found {n} times: {old[:60]!r}")
        cells[i][1] = cells[i][1].replace(old, new)
    if "info = {" not in cells[6][1]:
        raise SystemExit("cell 6 is not the run_info cell")
    cells[6] = ["code", INFO_CELL]
    cells.insert(6, ["code", TUNED_PASS])            # after pass 1, before run_info
    cells.insert(3, ["code", ADAPTER_CELL])          # after the dataset cell (as in the tuned notebook)
    return [tuple(c) for c in cells]


def write(user: str = "kinjalgoswami12", adapter_slug: str = "selector-repair-adapter-9b",
          eval_slug: str = "selector-repair-eval-v1", kernel_slug: str = "selector-repair-qwen35-9b-eval") -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / NOTEBOOK).write_text(json.dumps(notebook(cells_9b()), indent=1, ensure_ascii=False) + "\n",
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
