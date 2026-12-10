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


def verify(selector: str, html) -> tuple[bool, str, str | None]:
    """-> (verified, reason, value). Unique, non-empty match on the full page (html text or a parsed tree)."""
    tree = html if isinstance(html, LexborHTMLParser) else LexborHTMLParser(html)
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


def pick(replies: list[str], html) -> dict:
    """The verify-and-pick rule (owner, 10 Dec 2026, locked in the project notes). replies = the model's answers in rank order
    (beam order). If the TOP answer is gone -> gone. Otherwise the FIRST answer that parses as a repaired selector and
    verifies (valid CSS, exactly one element, non-empty text on the full page). If none does, the top answer as it is.
    Only the page is read. -> {"index", "pred" (parsed dict or None), "parse", "verified", "reason", "value"}."""
    if not replies:
        raise ValueError("no candidates")
    tree = html if isinstance(html, LexborHTMLParser) else LexborHTMLParser(html)
    parsed = [parse_output(r if isinstance(r, str) else "") for r in replies]
    top, top_why = parsed[0]
    if top is not None and top["status"] == "gone":
        return {"index": 0, "pred": top, "parse": top_why, "verified": False,
                "reason": "top answer is gone; a page cannot prove absence, so this is not verified", "value": None}
    for i, (pred, why) in enumerate(parsed):
        if pred is None or pred["status"] != "repaired" or not pred.get("selector"):
            continue
        ok, reason, value = verify(pred["selector"], tree)
        if ok:
            return {"index": i, "pred": pred, "parse": why, "verified": True, "reason": reason, "value": value}
    if top is None:
        return {"index": 0, "pred": None, "parse": top_why, "verified": False,
                "reason": f"no candidate verified; top answer is not a valid answer ({top_why})", "value": None}
    ok, reason, value = verify(top["selector"], tree)
    return {"index": 0, "pred": top, "parse": top_why, "verified": ok,
            "reason": f"no candidate verified; top answer kept: {reason}", "value": value}


def heal(html: str, field: str, old_selector: str, last_known_value: str, model_fn: Callable[[str], str | list[str]],
         budget_chars: int = BUDGET_CHARS) -> dict:
    """model_fn returns one reply, or a LIST of replies in rank order (e.g. 4 beams): then the verify-and-pick rule
    (pick) chooses. The result also carries "candidate_index" (which reply was used) and "candidates"."""
    prompt = make_prompt(html, field, old_selector, last_known_value, budget_chars)
    reply = model_fn(prompt)
    replies = list(reply) if isinstance(reply, (list, tuple)) else [reply]
    if not replies:
        replies = [""]
    r = pick(replies, html)
    pred = r["pred"]
    base = {"candidate_index": r["index"], "candidates": len(replies)}
    if pred is None:
        return {"status": "invalid_output", "selector": None, "verified": False,
                "reason": f"model reply is not a valid answer ({r['parse']})", "value": None, **base}
    if pred["status"] == "gone":
        return {"status": "gone", "selector": None, "verified": False,
                "reason": "model says the field is gone; a page cannot prove absence, so this is not verified",
                "value": None, **base}
    reason = r["reason"].removeprefix("no candidate verified; top answer kept: ") if len(replies) == 1 else r["reason"]
    return {"status": "repaired", "selector": pred["selector"], "verified": r["verified"], "reason": reason,
            "value": r["value"], **base}
