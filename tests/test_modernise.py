"""Training data v2 (owner, 10 Dec 2026): the "modernise" change op and the build hooks it uses."""

import random

from selectolax.lexbor import LexborHTMLParser

from conftest import page_html
from drift.changes import (apply_recipe, css_module_name, locate_target, make_modernise_op, make_site_recipe,
                           observed_case)
from drift.judge import check
from drift.selectors import MARKER, looks_hashed

HTML = page_html(3)
PRICE = "$121.39"


def modern_op(seed=7):
    tree = LexborHTMLParser(HTML)
    return make_modernise_op(random.Random(seed), "price", ".price", tree, locate_target(tree, PRICE), 42)


def test_css_module_names_are_deterministic_and_flagged_as_hashed():
    a = css_module_name("price", 5)
    assert a == css_module_name("price", 5) and a != css_module_name("price", 6)
    assert a.startswith("price__") and len(a) == len("price__") + 8
    assert looks_hashed(a, "class")


def test_make_op_is_deterministic():
    assert modern_op(7) == modern_op(7)
    op = modern_op(7)
    assert op["op"] == "modernise" and op["testid"] != op["neighbour_testid"]
    assert all(1 <= m["depth"] <= 4 for m in op["marks"])


def test_modernise_hashes_every_class_and_marks_the_target():
    op = modern_op()
    recipe = {"case": "loud", "break": {"op": "rename_class", "from": "price", "to": "p2"}, "noise": [op],
              "value_change": None}
    page = apply_recipe(HTML, PRICE, recipe)
    assert MARKER not in page.html
    tree = LexborHTMLParser(page.html)
    for n in tree.css("[class]"):
        assert all("__" in t for t in n.attributes["class"].split()), n.attributes["class"]
    assert observed_case(".price", page)[0] == "loud"
    sel = f'[data-testid="{op["testid"]}"]'
    assert check(sel, page.html, PRICE, unique=True)          # the attribute gold works
    assert apply_recipe(HTML, PRICE, recipe).html == page.html  # deterministic


def test_site_recipe_without_extra_noise_is_unchanged(weights):
    refs = [(page_html(i), f"${100 + 7 * i}.{i}9", [(f"{j:04d}", f"${100 + 7 * j}.{j}9") for j in range(10) if j != i])
            for i in range(3)]
    plain = make_site_recipe("loud", "td.price", refs, 42, weights)
    assert plain == make_site_recipe("loud", "td.price", refs, 42, weights, extra_noise=None)
    calls = []

    def extra(rng, old, tree, target, seed):
        calls.append(1)
        return make_modernise_op(rng, "price", old, tree, target, seed)

    modern = make_site_recipe("loud", "td.price", refs, 42, weights, extra_noise=extra)
    assert calls and modern is not None
    assert modern["noise"][-1]["op"] == "modernise" and len(modern["noise"]) <= 3
