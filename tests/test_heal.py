"""drift.heal: the drop-in library. A fake model_fn only; no weights, no network."""

import json
import subprocess
import sys
from pathlib import Path

from drift.heal import heal, make_prompt
from drift.prompt import build_prompt, to_prompt
from drift.schema import Row

ROOT = Path(__file__).resolve().parent.parent
PAGE = ('<html><head></head><body><nav><a href="/">Home</a></nav><div class="card">'
        '<h1 class="title">Blue Shirt</h1><span class="cost">$25</span><span class="mrp">$40</span>'
        '<span class="mrp">$45</span><span class="tag"></span></div></body></html>')


def model(reply: str):
    seen = []

    def fn(prompt: str) -> str:
        seen.append(prompt)
        return reply
    fn.seen = seen
    return fn


def answer(sel):
    return json.dumps({"status": "repaired", "selector": sel})


def test_verified_unique_selector_returns_its_value():
    r = heal(PAGE, "price", "span.price", "$20", model(answer("span.cost")))
    assert r == {"status": "repaired", "selector": "span.cost", "verified": True,
                 "reason": "selector matches exactly one element with text", "value": "$25"}


def test_unverified_cases_say_why():
    cases = {"span.nothing": "matches no element", "span.mrp": "matches 2 elements", "span[[": "invalid CSS",
             "span.tag": "no text"}
    for sel, why in cases.items():
        r = heal(PAGE, "price", "span.price", "$20", model(answer(sel)))
        assert r["status"] == "repaired" and r["verified"] is False and r["value"] is None, sel
        assert why in r["reason"], (sel, r["reason"])


def test_gone_and_bad_replies_are_never_verified():
    g = heal(PAGE, "price", "span.price", "$20", model('{"status": "gone", "selector": null}'))
    assert g["status"] == "gone" and g["verified"] is False and g["selector"] is None
    for reply in ("sure, try span.cost", "", '{"status": "repaired"}', None):
        b = heal(PAGE, "price", "span.price", "$20", model(reply))
        assert b["status"] == "invalid_output" and b["verified"] is False, reply
    fenced = heal(PAGE, "price", "span.price", "$20", model("```json\n" + answer("span.cost") + "\n```"))
    assert fenced["verified"] is True


def test_prompt_is_the_training_template_with_the_old_selectors_current_output():
    fn = model(answer("span.cost"))
    heal(PAGE, "price", "span.mrp", "$20", fn)                     # silent: old selector now returns "$40"
    p = fn.seen[0]
    assert p.startswith("You repair broken web-scraper CSS selectors")
    assert "Field: price\nOld selector: span.mrp\nOld selector now returns: \"$40\"\n" in p
    assert 'Last known value (before the redesign, may have changed since): "$20"' in p
    assert '<span class="cost">$25</span>' in p and p.endswith('{"status": "gone", "selector": null}')
    loud = make_prompt(PAGE, "price", "span.price", "$20")
    assert "Old selector now returns: nothing (no element matches)" in loud


def test_make_prompt_rebuilds_the_dataset_prompt_from_a_row_page():
    """Same snippet code path as the dataset: build_prompt == to_prompt for the same inputs."""
    row = Row(id="x", source="swde-synthetic", site="s", lang="en", field="price", old_selector="span.price",
              case_type="loud", returned_value=None, last_known_value="$20", true_value="$25",
              html_snippet="<html><body><span class=\"cost\">$25</span></body></html>", gold_status="repaired",
              gold_selector="span.cost", change_types=["rename_class"], split="train", target_in_snippet=True)
    assert to_prompt(row) == build_prompt(row.field, row.old_selector, None, row.last_known_value, row.html_snippet)


def test_example_runs():
    out = subprocess.run([sys.executable, str(ROOT / "examples" / "heal_example.py")], capture_output=True,
                         text=True, check=True).stdout
    assert "'verified': True" in out and "'value': '$25'" in out
