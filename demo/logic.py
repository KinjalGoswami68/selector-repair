"""Demo logic, no Gradio import: run heal() with either a FAKE model (default, no download) or the real model.

The fake model is a stand-in so the demo runs anywhere (laptop, free CPU Space). It is NOT the trained model:
it answers with a simple text search (the selector of the unique element whose text equals the last known value,
else "gone"), and the UI labels its answers as such. heal() still checks every answer on the full page.
The real model is only built when SELECTOR_REPAIR_MODEL=1 is set (e.g. on a GPU Space); nothing here downloads
weights otherwise.

Verify-and-pick (shipped rule, owner 10 Dec 2026: v2 + verify beat v2 alone on combined val, 137 vs 113 of 163):
the real model returns its top 4 answers (beam search, 4 beams, 4 returned, greedy, max 128 new tokens, thinking off)
and heal() picks the first one that matches exactly one element with non-empty text on the page (drift.heal.pick).
The fake model also returns a ranked list, so the demo shows the pick working.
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


NUM_BEAMS = 4          # the locked verify-and-pick rule: 4 beams, 4 returned
MAX_NEW_TOKENS = 128


def _answer(selector: str | None) -> str:
    return json.dumps({"status": "gone", "selector": None} if selector is None
                      else {"status": "repaired", "selector": selector})


def fake_model_fn_for(html: str, last_known_value: str):
    """A model_fn stand-in (text search, NOT the trained model). It sees the full page through a closure,
    which a real model does not: it only exists so the demo runs without weights.
    Like the real model it returns a RANKED LIST: first the bare tag name (often matches several elements, so
    verify-and-pick skips it), then a specific selector. No unique text match -> ["gone"]."""
    want = normalise(last_known_value)

    def model_fn(prompt: str) -> list[str]:
        tree = LexborHTMLParser(html)
        hits = [n for n in (tree.body.traverse() if tree.body else []) if not n.tag.startswith("-")
                and normalise(n.text(deep=True)) == want
                and not any(normalise(c.text(deep=True)) == want for c in n.iter())]
        if len(hits) != 1:
            return [_answer(None)]
        return [_answer(hits[0].tag), _answer(_css_path(hits[0]))]
    return model_fn


def beam_kwargs(pad_token_id) -> dict:
    """generate() settings of the locked rule (same as the Kaggle beam eval): deterministic beam search."""
    return {"do_sample": False, "num_beams": NUM_BEAMS, "num_return_sequences": NUM_BEAMS,
            "max_new_tokens": MAX_NEW_TOKENS, "pad_token_id": pad_token_id}


def make_beam_model_fn(tok, model):
    """model_fn(prompt) -> the model's top 4 replies, best beam first. Takes any tokenizer/model pair with the
    transformers interface (tests pass small fakes, so no torch is needed to test it)."""
    def model_fn(prompt: str) -> list[str]:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, return_tensors="pt").to(model.device)
        n = ids["input_ids"].shape[1]
        out = model.generate(**ids, **beam_kwargs(tok.pad_token_id))
        return [tok.decode(seq[n:], skip_special_tokens=True) for seq in out]
    return model_fn


def real_model_fn():
    """Qwen/Qwen3.5-4B + the LoRA adapter. Only when SELECTOR_REPAIR_MODEL=1 (never in tests or locally)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base, adapter = "Qwen/Qwen3.5-4B", os.environ.get("SELECTOR_REPAIR_ADAPTER", "Kinjalgoswami/selector-repair-qwen35-4b-lora")
    from huggingface_hub import hf_hub_download
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    tok = AutoTokenizer.from_pretrained(base)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32     # fp16 on GPU (as evaluated); CPU: fp32
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype,
                                                                           device_map="auto"), adapter)
    # the adapter was trained on the multimodal wrapper (model.language_model.layers.N); the causal-LM class
    # names the same layers model.layers.N (found on the Kaggle eval, 10 Dec 2026)
    # SELECTOR_REPAIR_ADAPTER may be a Hub repo id or a local folder (e.g. the Kaggle model mount)
    weights = (os.path.join(adapter, "adapter_model.safetensors") if os.path.isdir(adapter)
               else hf_hub_download(adapter, "adapter_model.safetensors"))
    raw = load_file(weights)
    set_peft_model_state_dict(model, {k.replace("model.language_model.", "model."): v for k, v in raw.items()})
    model.eval()
    return make_beam_model_fn(tok, model)


_REAL = None


def run(html: str, field: str, old_selector: str, last_known_value: str) -> tuple[str, dict]:
    """-> (which model answered, heal() result)."""
    global _REAL
    if os.environ.get("SELECTOR_REPAIR_MODEL") == "1":
        _REAL = _REAL or real_model_fn()
        return "selector-repair LoRA (top 4 beams, verify-and-pick)", heal(html, field, old_selector, last_known_value, _REAL)
    fn = fake_model_fn_for(html, last_known_value)
    return "FAKE model (text search stand-in, not the trained model)", heal(html, field, old_selector,
                                                                             last_known_value, fn)
