from selectolax.lexbor import LexborHTMLParser

from drift.judge import check
from drift.selectors import MARKER, derive_selectors, looks_hashed, selector_tokens, shortest_first

PAGE = """<html><body><div id="main"><div class="box">
<span class="lbl">Price:</span><span class="price css-k3f9a2" itemprop="price" data-drift-target="1">$5.00</span>
<span class="price-old">$7.00</span></div></div></body></html>"""


def _target(html):
    tree = LexborHTMLParser(html)
    return tree, tree.css_first("[itemprop=price]")


def test_all_four_styles_and_each_is_unique_and_correct():
    tree, t = _target(PAGE)
    found = derive_selectors(tree, t)
    styles = [s for s, _ in found]
    assert {"id", "attribute", "class", "path"} <= set(styles)
    assert styles == sorted(styles, key=["id", "attribute", "class", "path"].index)    # preference order
    for _, sel in found:
        assert check(sel, PAGE, "$5.00", unique=True), sel


def test_hashed_names_and_marker_are_never_used():
    tree, t = _target(PAGE)
    for _, sel in derive_selectors(tree, t):
        assert "css-k3f9a2" not in sel and MARKER not in sel


def test_nth_child_only_in_path_style_and_paths_start_at_an_anchor():
    tree, t = _target(PAGE)
    found = derive_selectors(tree, t)
    assert all(":nth-child" not in sel for style, sel in found if style != "path")
    paths = [sel for style, sel in found if style == "path"]
    assert paths[0].startswith("#main") or paths[0].startswith(".box")    # nearest id / distinctive class


def test_shortest_first_is_the_gold_order():
    tree, t = _target(PAGE)
    ranked = shortest_first(derive_selectors(tree, t))
    assert [len(sel) for _, sel in ranked] == sorted(len(sel) for _, sel in ranked)
    assert ranked[0][1] == ".price"


def test_looks_hashed():
    assert looks_hashed("css-k3f9a2") and looks_hashed("sc-a8f3k2") and looks_hashed("_x9k2mq") and looks_hashed("a8f3k2")
    assert not looks_hashed("price") and not looks_hashed("ctl00_lblPrice") and not looks_hashed("product-title")
    assert not looks_hashed("h1") and not looks_hashed("col2")


def test_selector_tokens():
    t = selector_tokens('#main div.box > span[itemprop="price"]')
    assert t["ids"] == ["main"] and t["classes"] == ["box"] and t["attrs"] == [("itemprop", "price")]
    assert "span" in t["tags"] and "div" in t["tags"]
