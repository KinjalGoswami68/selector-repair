"""Drop-in selector healing for scrapers: ask a model for a new selector, then CHECK it before trusting it.

    from drift.heal import heal
    result = heal(new_page_html, "price", "span.price", "$25.00", model_fn)
    if result["verified"]:
        value = result["value"]

model_fn is any function that takes the prompt text and returns the model's reply text (a local model, an API
client, a test stub). This module never loads weights and never touches the network itself.

Flow (the same inputs and snippet as the training data, so a fine-tuned model sees what it was trained on):
  1. run the old selector on the page, as a scraper would (first match) -> "Old selector now returns";
  2. pick the snippet window with drift.anchor.pick_anchor (inference-time clues only: field, old selector,
     last known value) and cut it with drift.prune.window_many;
  3. fill the fixed template (drift.prompt.build_prompt), call model_fn, parse the JSON reply
     (drift.evaluate.parse_output: code fences are tolerated);
  4. a repaired selector is verified on the FULL page: it must be valid CSS and match EXACTLY ONE element with
     non-empty text. Otherwise verified=False and `reason` says why.

Returns {"status", "selector", "verified", "reason", "value"}:
  status   "repaired" | "gone" | "invalid_output" (the reply was not one of the two JSON answers)
  verified True only for a repaired selector that passed step 4. A "gone" answer is never verified: the page
           cannot prove a field is absent, so the caller decides (verified=False, reason says so).
  value    the text the verified selector extracts (None otherwise). The true current value is unknown at
           inference time, so "verified" means "a single, real element", not "the right value".
"""

from __future__ import annotations

from typing import Callable

from selectolax.lexbor import LexborHTMLParser

from .anchor import pick_anchor
from .evaluate import parse_output
from .judge import extract_parsed, normalise
from .prompt import build_prompt
from .prune import window_many

BUDGET_CHARS = 6000          # snippet size used for the training data (scripts/build_rows.py --budget)


def make_prompt(html: str, field: str, old_selector: str, last_known_value: str,
                budget_chars: int = BUDGET_CHARS) -> str:
    """Steps 1-2 and the template: the exact prompt heal() sends to model_fn."""
    now = extract_parsed(old_selector, LexborHTMLParser(html)) or []
    returned = now[0] if now else None
    anchors = pick_anchor(html, field, old_selector, last_known_value)
    snippet, _ = window_many(anchors.tree, anchors.nodes, budget_chars)
    return build_prompt(field, old_selector, returned, last_known_value, snippet)


def verify(selector: str, html: str) -> tuple[bool, str, str | None]:
    """-> (verified, reason, value). Unique, non-empty match on the full page."""
    tree = LexborHTMLParser(html)
    try:
        nodes = tree.css(selector)
    except Exception:
        return False, "invalid CSS selector", None
    if not nodes:
        return False, "selector matches no element on the page", None
    if len(nodes) > 1:
        return False, f"selector matches {len(nodes)} elements, not exactly one", None
    value = normalise(nodes[0].text(deep=True))
    if not value:
        return False, "selector matches one element, but it has no text", None
    return True, "selector matches exactly one element with text", value


def heal(html: str, field: str, old_selector: str, last_known_value: str, model_fn: Callable[[str], str],
         budget_chars: int = BUDGET_CHARS) -> dict:
    prompt = make_prompt(html, field, old_selector, last_known_value, budget_chars)
    reply = model_fn(prompt)
    pred, why = parse_output(reply if isinstance(reply, str) else "")
    if pred is None:
        return {"status": "invalid_output", "selector": None, "verified": False,
                "reason": f"model reply is not a valid answer ({why})", "value": None}
    if pred["status"] == "gone":
        return {"status": "gone", "selector": None, "verified": False,
                "reason": "model says the field is gone; a page cannot prove absence, so this is not verified",
                "value": None}
    ok, reason, value = verify(pred["selector"], html)
    return {"status": "repaired", "selector": pred["selector"], "verified": ok, "reason": reason, "value": value}
