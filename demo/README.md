---
title: selector-repair
sdk: gradio
app_file: app.py
---

# selector-repair demo (DRAFT, not published)

Calls `drift.heal.heal()` on a pasted page. By default it uses a FAKE model, a text-search stand-in clearly
labelled in the UI, so the Space runs on free CPU with no model download. Set the Space variable
`SELECTOR_REPAIR_MODEL=1` (optionally `SELECTOR_REPAIR_ADAPTER=<hf repo>`, default `Kinjalgoswami/selector-repair-qwen35-4b-lora`) on GPU hardware to use
Qwen/Qwen3.5-4B + the LoRA adapter.

Before uploading as a Space: copy `src/drift/` into `demo/src/drift/`, and use `requirements.txt` (add
`torch transformers peft accelerate` only for the real-model mode).

Local check without Gradio: `.venv\Scripts\python -m pytest tests/test_demo.py`.
