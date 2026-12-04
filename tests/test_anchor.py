"""The anti-leakage tests: the anchor picker may only use inference-time clues."""

import inspect

from conftest import page_html
import drift.build as build
from drift.anchor import pick_anchor, relaxed_selectors, shape
from drift.changes import apply_recipe
from drift.judge import normalise
from drift.selectors import MARKER
from drift.swde import find_sites


def test_signature_has_only_inference_time_inputs():
    params = list(inspect.signature(pick_anchor).parameters)
    assert params == ["html", "field", "old_selector", "last_known_value", "k"]


def test_finds_renamed_field_with_unchanged_value():
    page = apply_recipe(page_html(2), "$114.29", {"case": "loud", "noise": [], "value_change": None,
                                                  "break": {"op": "rename_class", "from": "price", "to": "css-q1w2e3"}})
    a = pick_anchor(page.html, "price", "td.price", "$114.29")
    assert normalise(a.nodes[0].text()) == "$114.29"


def test_finds_field_by_shape_and_tokens_when_value_changed():
    # value changed AND class renamed: no exact text clue left, so shape + tokens + relaxed hits must work
    page = apply_recipe(page_html(2), "$114.29", {"case": "loud", "noise": [],
                                                  "value_change": {"donor_page": "0009", "text": "$163.99"},
                                                  "break": {"op": "rename_class", "from": "price", "to": "price-v2"}})
    a = pick_anchor(page.html, "price", "td.price", "$114.29")
    assert "$163.99" in [normalise(n.text()) for n in a.nodes]


def test_shapes_and_relaxed():
    assert shape("$1,299.00") == "price" and shape("(702) 214-3500") == "phone" and shape("Jan 5, 2011") == "date"
    assert shape("www.aic.edu") == "url" and shape("6' 2\"") == "measure" and shape("12345") == "number"
    rel = [s for s, _ in relaxed_selectors("#main > div:nth-child(2) > span.price")]
    assert "#main > div > span.price" in rel and "span.price" in rel and ".price" in rel


def test_builder_never_feeds_the_answer_to_the_picker(synth_root, weights, monkeypatch):
    """Spy on every pick_anchor call the builder makes. Fails if the picker is given the marked page,
    the true value (when it differs from the last known one), the gold selector or any extra input."""
    calls = []
    real = build.pick_anchor

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(build, "pick_anchor", spy)
    import random
    info = find_sites(synth_root)[("camera", "synth")]
    pages, gt = build.load_site("camera", "synth", info)
    gate, log = build.Gate(), build.BuildLog()
    group = build.prepare_group("camera", "synth", "price", "train", pages, gt, weights, log)
    rows = []
    for k in range(4):                     # several episodes, so some rows have a changed value
        option = build.choose_old(group, [], random.Random(k), weights, path_allowed=True)
        got, _ = build.build_episode(group, k, option, ["loud"], {"loud": weights["break_ops"]["loud"]}, weights,
                                     gate, log, 600, 1, set(), 3)
        rows += got
    assert rows and len(calls) >= len(rows)
    by_page = {r.page_id: r for r in rows}
    for args, kwargs in calls:
        assert not kwargs and len(args) == 4
        html, field, old_sel, lkv = args
        assert MARKER not in html
        assert field == "price" and old_sel in {r.old_selector for r in rows}
    for r in rows:
        # prices differ on every page, so last known value + episode's old selector identify this row's call
        mine = [args for args, _ in calls if args[3] == r.last_known_value and args[2] == r.old_selector
                and args[0] == build.apply_recipe(pages[r.page_id], r.last_known_value, r.recipe).html]
        assert len(mine) == 1
        if r.true_value != r.last_known_value:
            assert r.true_value not in mine[0][1:]
        assert r.gold_selector not in mine[0]
    assert any(r.true_value != r.last_known_value for r in by_page.values())
