"""Gradio app for a Hugging Face Space: paste a redesigned page, the broken selector and the last value; get a
checked new selector. Run locally (after `pip install gradio`): python demo/app.py. Uses the FAKE model unless
SELECTOR_REPAIR_MODEL=1 (see demo/logic.py)."""

import json

import gradio as gr

from logic import EXAMPLE, run


def answer(html, field, old_selector, last_known_value):
    who, r = run(html, field, old_selector, last_known_value)
    verdict = ("verified: exactly one element, value " + json.dumps(r["value"], ensure_ascii=False)
               if r["verified"] else f"not verified: {r['reason']}")
    verdict += f" (used answer {r['candidate_index'] + 1} of {r['candidates']})"
    return who, r["status"], r["selector"] or "", verdict, json.dumps(r, indent=1, ensure_ascii=False)


with gr.Blocks(title="selector-repair") as demo:
    gr.Markdown("# selector-repair\nFix a CSS selector that broke after a site redesign. Every answer is checked "
                "on the page: 'verified' means the selector matches exactly one real element, not that it is "
                "the right field. A 'gone' answer can never be verified. The model gives its top 4 answers; the "
                "first one that matches exactly one element with text is used (verify-and-pick).")
    with gr.Row():
        with gr.Column():
            html = gr.Code(EXAMPLE["html"], language="html", label="New page HTML")
            field = gr.Textbox(EXAMPLE["field"], label="Field")
            old = gr.Textbox(EXAMPLE["old_selector"], label="Old selector")
            last = gr.Textbox(EXAMPLE["last_known_value"], label="Last known value")
            go = gr.Button("Repair")
        with gr.Column():
            who = gr.Textbox(label="Answered by")
            status = gr.Textbox(label="Status")
            sel = gr.Textbox(label="New selector")
            check = gr.Textbox(label="Check on the page")
            raw = gr.Code(language="json", label="heal() result")
    go.click(answer, [html, field, old, last], [who, status, sel, check, raw])

if __name__ == "__main__":
    demo.launch()
