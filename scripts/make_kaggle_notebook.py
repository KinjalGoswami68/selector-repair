r"""Write notebooks/kaggle_qwen_baseline/qwen35_4b_untuned.ipynb (the UNTUNED Qwen/Qwen3.5-4B baseline).

    .venv\Scripts\python scripts\make_kaggle_notebook.py

The notebook runs on a Kaggle GPU (T4), reads the private dataset made by scripts/kaggle_package.py, applies
the model's own chat template with thinking OFF when the template supports it (and records whether it
did), decodes greedily with max 128 new tokens, and writes predictions JSONL that scripts/evaluate.py
scores locally. Nothing here pushes to Kaggle.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from drift.console import utf8_stdout  # noqa: E402

CELLS = [
    ("markdown", """# selector-repair: untuned Qwen/Qwen3.5-4B baseline

Same prompt template as every other method (prompts are precomputed in the private dataset).
Greedy decoding, max 128 new tokens, thinking OFF if the chat template supports it (recorded in run_info.json).
Sets: val_real_v1, val_swde_v1 (for tuning the combiner cutoff), test_real_v1, test_swde_v1.
Outputs: `/kaggle/working/preds_qwen35_4b_untuned__<set>.jsonl` with `{"id", "output"}` per row."""),
    ("code", """!pip install -q -U transformers accelerate
import json, glob, os, time, platform
import torch, transformers
print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"""),
    ("code", """MODEL = "Qwen/Qwen3.5-4B"
MAX_NEW_TOKENS = 128
BATCH = 4
SETS = ('val_real_v1', 'val_swde_v1', 'test_real_v1', 'test_swde_v1')
hits = sorted(glob.glob('/kaggle/input/**/prompts_test_real_v1.jsonl', recursive=True))
if not hits:
    for d, _, files in os.walk('/kaggle/input'):
        print(d, files[:5])
    raise SystemExit('prompts_test_real_v1.jsonl not found under /kaggle/input')
DATA = os.path.dirname(hits[0])
print('dataset folder:', DATA, os.listdir(DATA))"""),
    ("code", """from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = 'left'
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
msgs = [{'role': 'user', 'content': 'hello'}]
plain = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
try:
    off = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
except TypeError:
    off = plain
THINKING_OFF_SUPPORTED = off != plain
print('thinking-off supported by the chat template:', THINKING_OFF_SUPPORTED)
print(repr(off))"""),
    ("code", """import transformers as T
model, model_class = None, None
for cls_name in ('AutoModelForCausalLM', 'AutoModelForImageTextToText'):
    try:
        model = getattr(T, cls_name).from_pretrained(MODEL, torch_dtype=torch.float16, device_map='cuda:0')
        model_class = cls_name
        break
    except Exception as exc:
        print(cls_name, 'failed:', type(exc).__name__, str(exc)[:200])
model.eval()
print('loaded with', model_class, type(model).__name__)"""),
    ("code", """def render(prompt):
    m = [{'role': 'user', 'content': prompt}]
    kw = {'enable_thinking': False} if THINKING_OFF_SUPPORTED else {}
    return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **kw)

def run(name):
    rows = [json.loads(l) for l in open(f'{DATA}/prompts_{name}.jsonl', encoding='utf-8')]
    rows.sort(key=lambda r: len(r['prompt']))            # similar lengths per batch = less padding
    out_path = f'/kaggle/working/preds_qwen35_4b_untuned__{name}.jsonl'
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)['id'] for l in open(out_path, encoding='utf-8')}
    todo = [r for r in rows if r['id'] not in done]
    t0 = time.time()
    with open(out_path, 'a', encoding='utf-8') as f:
        for i in range(0, len(todo), BATCH):
            batch = todo[i:i + BATCH]
            enc = tok([render(r['prompt']) for r in batch], return_tensors='pt', padding=True,
                      add_special_tokens=False).to('cuda:0')
            with torch.no_grad():
                gen = model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                                     pad_token_id=tok.pad_token_id)
            for r, g in zip(batch, gen[:, enc['input_ids'].shape[1]:]):
                f.write(json.dumps({'id': r['id'], 'output': tok.decode(g, skip_special_tokens=True)},
                                   ensure_ascii=False) + '\\n')
            f.flush()
            if (i // BATCH) % 10 == 0:
                print(name, i + len(batch), '/', len(todo), f'{time.time() - t0:.0f}s')
    return len(rows), time.time() - t0

timings = {name: run(name) for name in SETS}
print(timings)"""),
    ("code", """info = {'model': MODEL, 'model_class': model_class, 'dtype': 'float16', 'greedy': True,
        'max_new_tokens': MAX_NEW_TOKENS, 'batch': BATCH, 'thinking_off_supported': THINKING_OFF_SUPPORTED,
        'thinking': 'off' if THINKING_OFF_SUPPORTED else 'template has no switch (default used)',
        'transformers': transformers.__version__, 'torch': torch.__version__,
        'gpu': torch.cuda.get_device_name(0), 'timings_rows_seconds': timings,
        'dataset_manifest': json.load(open(f'{DATA}/manifest.json'))}
json.dump(info, open('/kaggle/working/run_info.json', 'w'), indent=2)
print(json.dumps({k: v for k, v in info.items() if k != 'dataset_manifest'}, indent=2))"""),
]


def main() -> int:
    utf8_stdout()
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}},
          "cells": []}
    for i, (kind, src) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"c{i}", "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        nb["cells"].append(cell)
    out = ROOT / "notebooks" / "kaggle_qwen_baseline" / "qwen35_4b_untuned.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
