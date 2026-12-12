r"""Write notebooks/kaggle_beam_eval/: top-4 candidates per row (beam search) for the verify-and-pick rule.

    .venv\Scripts\python scripts\make_kaggle_beam_notebook.py

The rule (locked by the owner on 10 Dec 2026, before any test run) needs the model's top 4 answers: beam search, 4 beams, 4 returned,
same prompt and template, max 128 new tokens, thinking off. Cells are DERIVED from the untuned notebook
(scripts/make_kaggle_notebook.py CELLS) by fixed replacements that must each hit exactly once, so prompts, chat
template, thinking switch, fp16 and max 128 new tokens stay identical. Differences:
  - transformers 5.27.0 + peft, torchao uninstalled (as in the tuned notebook);
  - generation: num_beams=4, num_return_sequences=4 (deterministic, no sampling), one prompt per batch;
    each output row is {"id", "outputs": [4 replies, best beam first]};
  - pass 1 (if eval_config.json says with_untuned): the base model -> preds_beam4_qwen35_4b_untuned__<set>.jsonl;
    pass 2: the LoRA adapter loaded with the SAME code and guards as the tuned notebook
    (make_kaggle_tuned_notebook.LOAD_ADAPTER) -> preds_beam4_<run>__<set>.jsonl;
  - run_info.json records both passes. Nothing here pushes to Kaggle.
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

OUT_DIR = ROOT / "notebooks" / "kaggle_beam_eval"
NOTEBOOK = "qwen35_4b_beam4_eval.ipynb"
NUM_BEAMS = 4

HEADER = """# selector-repair: top-4 candidates (beam search) for verify-and-pick

Same prompts, chat template (thinking OFF), fp16 and max 128 new tokens as the baseline notebook; generation is beam
search with 4 beams and 4 returned answers per row (best first). Pass 1: Qwen/Qwen3.5-4B untuned (if
eval_config.json asks for it). Pass 2: + the LoRA adapter. Outputs: `/kaggle/working/preds_beam4_<run>__<set>.jsonl`
with `{"id", "outputs": [...]}` per row, and run_info.json."""

GENERATE_OLD = """            with torch.no_grad():
                gen = model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                                     pad_token_id=tok.pad_token_id)
            for r, g in zip(batch, gen[:, enc['input_ids'].shape[1]:]):
                f.write(json.dumps({'id': r['id'], 'output': tok.decode(g, skip_special_tokens=True)},
                                   ensure_ascii=False) + '\\n')"""
# Kaggle beam run 2 (10 Dec 2026) ran out of GPU memory on val_swde (13.41 of 14.56 GiB, in attention during the
# beam-search prefill). Now: free the cache after every row; on OOM free it and retry the row once; if it still
# fails, write the row with no outputs and 'error': 'oom' (verify_pick reads that as an invalid answer, so it
# counts as a failure) and list its id in run_info.json. Decoding settings are unchanged.
GENERATE_NEW = """            gen = None
            for attempt in (1, 2):
                try:
                    with torch.no_grad():
                        gen = model.generate(**enc, do_sample=False, num_beams=NUM_BEAMS,
                                             num_return_sequences=NUM_BEAMS, max_new_tokens=MAX_NEW_TOKENS,
                                             pad_token_id=tok.pad_token_id)
                    break
                except torch.OutOfMemoryError:
                    gen = None
                    torch.cuda.empty_cache()
            if gen is None:
                for r in batch:
                    OOM_ROWS.append(f"{TAG}/{name}/{r['id']}")
                    f.write(json.dumps({'id': r['id'], 'outputs': [], 'error': 'oom'}) + '\\n')
            else:
                gen = gen[:, enc['input_ids'].shape[1]:].reshape(len(batch), NUM_BEAMS, -1)
                for r, gs in zip(batch, gen):
                    f.write(json.dumps({'id': r['id'], 'outputs': [tok.decode(g, skip_special_tokens=True)
                                                                   for g in gs]}, ensure_ascii=False) + '\\n')
            del enc, gen
            torch.cuda.empty_cache()"""

PASSES_NEW = """TIMINGS = {}
if EVAL_CONFIG.get('with_untuned', True):
    TAG = 'qwen35_4b_untuned'
    TIMINGS[TAG] = {name: run(name) for name in SETS}
    print(TAG, TIMINGS[TAG])"""

# with_tuned false (owner, 10 Dec 2026: untuned-only run, GPU time is limited): the adapter is still loaded and its
# guards still run (run_info stays complete), but no tuned candidates are generated.
TUNED_PASS = LOAD_ADAPTER + """
if EVAL_CONFIG.get('with_tuned', True):
    TAG = RUN
    TIMINGS[TAG] = {name: run(name) for name in SETS}
    print(TAG, TIMINGS[TAG])"""

# (cell index, old text, new text): every old text must occur exactly once in that cell of the UNTUNED notebook
EDITS = [
    (1, "!pip install -q -U transformers accelerate",
     "!pip install -q transformers==5.27.0 accelerate peft\n!pip uninstall -y -q torchao\n"
     "import os\nos.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'   # less fragmentation; before torch"),
    (1, "import torch, transformers\n", "import torch, transformers, peft\n"),
    (2, "BATCH = 4\n", f"BATCH = 1\nNUM_BEAMS = {NUM_BEAMS}\nOOM_ROWS = []\n"
                       "N_GPUS = torch.cuda.device_count()\nprint('GPUs:', N_GPUS)\n"),
    # two T4s, if the machine has them: splitting the layers over both GPUs adds memory, the arithmetic is the same
    (4, "device_map='cuda:0')", "device_map='auto' if N_GPUS > 1 else 'cuda:0')"),
    (5, "out_path = f'/kaggle/working/preds_qwen35_4b_untuned__{name}.jsonl'",
     "out_path = f'/kaggle/working/preds_beam4_{TAG}__{name}.jsonl'"),
    (5, GENERATE_OLD, GENERATE_NEW),
    (5, "timings = {name: run(name) for name in SETS}\nprint(timings)", PASSES_NEW),
]

INFO_CELL = """import hashlib
sha = {f: hashlib.sha256(open(os.path.join(ADAPTER, f), 'rb').read()).hexdigest()
       for f in ('adapter_config.json', 'adapter_model.safetensors')}
info = {'model': MODEL, 'run': RUN, 'decoding': {'num_beams': NUM_BEAMS, 'num_return_sequences': NUM_BEAMS,
        'do_sample': False, 'max_new_tokens': MAX_NEW_TOKENS, 'batch': BATCH}, 'adapter_config': ADAPTER_CONFIG,
        'adapter_sha256': sha, 'eval_config': EVAL_CONFIG, 'peft': peft.__version__, 'lora_modules': LORA_MODULES,
        'lora_b_nonzero': LORA_B_NONZERO, 'key_mapping': KEY_MAPPING, 'lora_tensors_loaded': LORA_TENSORS_LOADED,
        'model_class': model_class, 'dtype': 'float16', 'thinking_off_supported': THINKING_OFF_SUPPORTED,
        'transformers': transformers.__version__, 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0),
        'timings_rows_seconds': TIMINGS, 'oom_rows': OOM_ROWS, 'n_gpus': N_GPUS, 'dataset_manifest': json.load(open(f'{DATA}/manifest.json'))}
json.dump(info, open('/kaggle/working/run_info.json', 'w'), indent=2)
print(json.dumps({k: v for k, v in info.items() if k != 'dataset_manifest'}, indent=2))"""


def beam_cells() -> list[tuple[str, str]]:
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


def write(user: str = "kinjalgoswami12", adapter_slug: str = "selector-repair-adapter-beam",
          eval_slug: str = "selector-repair-eval-v1", kernel_slug: str = "selector-repair-qwen35-4b-beam4") -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / NOTEBOOK).write_text(json.dumps(notebook(beam_cells()), indent=1, ensure_ascii=False) + "\n",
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
