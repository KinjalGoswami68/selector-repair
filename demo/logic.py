"""Demo logic, no Gradio import: run heal() with either a FAKE model (default, no download) or the real model.

The fake model is a stand-in so the demo runs anywhere (laptop, free CPU Space). It is NOT the trained model:
it answers with a simple text search (the selector of the unique element whose text equals the last known value,
else "gone"), and the UI labels its answers as such. heal() still checks every answer on the full page.
The real model is only built when SELECTOR_REPAIR_MODEL=1 is set (e.g. on a GPU Space); nothing here downloads
weights otherwise.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for src in (HERE / "src", HERE.parent / "src"):          # Space: demo/src/drift copied in; repo: ../src
    if (src / "drift").exists():
        sys.path.insert(0, str(src))
        break

from selectolax.lexbor import LexborHTMLParser  # noqa: E402

from drift.heal import heal  # noqa: E402
from drift.judge import normalise  # noqa: E402

EXAMPLE_HTML = """<html><body>
<header class="site-header"><nav><a href="/">Shop</a></nav></header>
<main><article data-component="product">
  <h1 class="title__A3k7xq9B">Blue Cotton Shirt</h1>
  <div class="price-box__Zq81kP2m"><span class="sale__Lm4q7Rt2" data-testid="product-price">$25.00</span>
  <span class="was__Pp9qX1aa" data-testid="old-price">$32.00</span></div>
</article></main>
</body></html>"""
EXAMPLE = {"html": EXAMPLE_HTML, "field": "price", "old_selector": "span.price", "last_known_value": "$25.00"}


def _css_path(node) -> str:
    """A short selector for a node: an id, else data-testid, else tag + nth-of-type path from the body."""
    if node.attributes.get("id"):
        return f"#{node.attributes['id']}"
    if node.attributes.get("data-testid"):
        return f'[data-testid="{node.attributes["data-testid"]}"]'
    parts = []
    while node is not None and node.tag not in ("body", "html"):
        same = [s for s in node.parent.iter() if s.tag == node.tag] if node.parent is not None else [node]
        parts.append(node.tag if len(same) == 1 else f"{node.tag}:nth-of-type({same.index(node) + 1})")
        node = node.parent
    return " > ".join(["body"] + parts[::-1])


def fake_model_fn_for(html: str, last_known_value: str):
    """A model_fn stand-in (text search, NOT the trained model). It sees the full page through a closure,
    which a real model does not: it only exists so the demo runs without weights."""
    want = normalise(last_known_value)

    def model_fn(prompt: str) -> str:
        tree = LexborHTMLParser(html)
        hits = [n for n in (tree.body.traverse() if tree.body else []) if not n.tag.startswith("-")
                and normalise(n.text(deep=True)) == want
                and not any(normalise(c.text(deep=True)) == want for c in n.iter())]
        if len(hits) != 1:
            return json.dumps({"status": "gone", "selector": None})
        return json.dumps({"status": "repaired", "selector": _css_path(hits[0])})
    return model_fn


def real_model_fn():
    """Qwen/Qwen3.5-4B + the LoRA adapter. Only when SELECTOR_REPAIR_MODEL=1 (never in tests or locally)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base, adapter = "Qwen/Qwen3.5-4B", os.environ.get("SELECTOR_REPAIR_ADAPTER", "OWNER/selector-repair-qwen35-4b-lora")
    from huggingface_hub import hf_hub_download
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    tok = AutoTokenizer.from_pretrained(base)
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16,
                                                                           device_map="auto"), adapter)
    # the adapter was trained on the multimodal wrapper (model.language_model.layers.N); the causal-LM class
    # names the same layers model.layers.N (found on the Kaggle eval, 10 Dec 2026)
    raw = load_file(hf_hub_download(adapter, "adapter_model.safetensors"))
    set_peft_model_state_dict(model, {k.replace("model.language_model.", "model."): v for k, v in raw.items()})
    model.eval()

    def model_fn(prompt: str) -> str:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, return_tensors="pt").to(model.device)
        out = model.generate(**ids, max_new_tokens=128, do_sample=False)
        return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return model_fn


_REAL = None


def run(html: str, field: str, old_selector: str, last_known_value: str) -> tuple[str, dict]:
    """-> (which model answered, heal() result)."""
    global _REAL
    if os.environ.get("SELECTOR_REPAIR_MODEL") == "1":
        _REAL = _REAL or real_model_fn()
        return "selector-repair LoRA", heal(html, field, old_selector, last_known_value, _REAL)
    fn = fake_model_fn_for(html, last_known_value)
    return "FAKE model (text search stand-in, not the trained model)", heal(html, field, old_selector,
                                                                             last_known_value, fn)
