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


def to_prompt(row: Row) -> str:
    returned = "nothing (no element matches)" if row.returned_value is None else json.dumps(row.returned_value, ensure_ascii=False)
    return TEMPLATE.format(
        field=row.field,
        old_selector=row.old_selector,
        returned=returned,
        last_known=json.dumps(row.last_known_value, ensure_ascii=False),
        snippet=row.html_snippet,
    )


def to_completion(row: Row) -> str:
    return json.dumps({"status": row.gold_status, "selector": row.gold_selector}, ensure_ascii=False)


def to_pair(row: Row) -> tuple[str, str]:
    return to_prompt(row), to_completion(row)
