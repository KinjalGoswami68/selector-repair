"""One fixed template that turns a Row into (prompt text, completion JSON) for training and evaluation.

The prompt shows only what the model may see: field, old selector, what it returns now, the LAST KNOWN
value and the snippet. true_value, gold_selector, recipe and split never appear in it
(tests/test_prompt.py checks this).
"""

from __future__ import annotations

import json

from .schema import Row

TEMPLATE_VERSION = 1

TEMPLATE = """You repair broken web-scraper CSS selectors after a website redesign.

Field: {field}
Old selector: {old_selector}
Old selector now returns: {returned}
Last known value (before the redesign, may have changed since): {last_known}

New page HTML (pruned):
{snippet}

Reply with JSON only, one of:
{{"status": "repaired", "selector": "<css selector for the field on the new page>"}}
{{"status": "gone", "selector": null}}"""


VISIBLE = ("field", "old_selector", "returned_value", "last_known_value", "html_snippet")


def visible(row: Row) -> dict:
    """Exactly what a model or baseline may see at inference time (the prompt's inputs). true_value,
    gold, recipe, split and page ids are NOT here; baselines take this dict, never the Row."""
    return {k: getattr(row, k) for k in VISIBLE}


def build_prompt(field: str, old_selector: str, returned_value: str | None, last_known_value: str,
                 snippet: str) -> str:
    """The template filled from the five visible inputs (used by to_prompt and by drift.heal at inference)."""
    returned = "nothing (no element matches)" if returned_value is None else json.dumps(returned_value, ensure_ascii=False)
    return TEMPLATE.format(
        field=field,
        old_selector=old_selector,
        returned=returned,
        last_known=json.dumps(last_known_value, ensure_ascii=False),
        snippet=snippet,
    )


def to_prompt(row: Row) -> str:
    return build_prompt(row.field, row.old_selector, row.returned_value, row.last_known_value, row.html_snippet)


def to_completion(row: Row) -> str:
    return json.dumps({"status": row.gold_status, "selector": row.gold_selector}, ensure_ascii=False)


def to_pair(row: Row) -> tuple[str, str]:
    return to_prompt(row), to_completion(row)
