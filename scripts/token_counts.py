r"""Prompt token counts with the Qwen/Qwen3.5-4B tokenizer (tokenizer files only, no weights; owner approved).

    .venv\Scripts\python scripts\token_counts.py

The prompt is wrapped the way Qwen's chat template renders one user turn with thinking OFF
(chat_template.jinja: enable_thinking=false adds an empty think block):
    <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
Writes data/eval/token_counts.json.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tokenizers import Tokenizer  # noqa: E402

from drift.console import utf8_stdout  # noqa: E402
from drift.prompt import to_completion, to_prompt  # noqa: E402
from drift.schema import read_jsonl  # noqa: E402

TOK = ROOT / "data" / "raw" / "hf" / "Qwen3.5-4B" / "tokenizer.json"
WRAP = "<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def stats(xs: list[int]) -> dict:
    return {"n": len(xs), "min": min(xs), "median": int(statistics.median(xs)), "max": max(xs)}


def main() -> int:
    utf8_stdout()
    tok = Tokenizer.from_file(str(TOK))
    out = {}
    for name in ("test_real_v1", "test_swde_v1", "val_real_v1", "val_swde_v1"):
        rows = list(read_jsonl(ROOT / "data" / "rows" / f"{name}.jsonl"))
        counts = [len(tok.encode(WRAP.format(p=to_prompt(r))).ids) for r in rows]
        by_lang = defaultdict(list)
        for r, c in zip(rows, counts):
            by_lang[r.lang].append(c)
        comp = [len(tok.encode(to_completion(r)).ids) for r in rows]
        out[name] = {"prompt": stats(counts), "by_lang": {k: stats(v) for k, v in sorted(by_lang.items())},
                     "gold_completion": stats(comp), "total_prompt_tokens": sum(counts)}
        print(f"{name}: prompt {out[name]['prompt']}  total {sum(counts)}  completion {out[name]['gold_completion']}")
        for k, v in out[name]["by_lang"].items():
            print(f"    {k}: {v}")
    (ROOT / "data" / "eval" / "token_counts.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
