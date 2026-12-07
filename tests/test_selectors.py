import pytest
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


# ---- owner decision A (7 Dec 2026): golds never use hashed names, old selectors may

HASHED = ["price__9gLfjPSjp", "eErqIx", "fFSkLA", "fMOBgj", "fgPsvs", "text_TAw0W35QK_",
          "ArticleDetail_ArticleDetail__name__3AcuN", "price_1DPoToKrLP8uWvruGqgtaY", "reset_gKJdXkYBaMDV-W3ignvsP",
          "css-1ekj3i", "sc-42ilzc", "_np3qci", "name_RiltKdop13"]
READABLE = ["mntl-bylines__item", "submitter__name", "recipe-title", "shsPlayerName", "js-shsPlayerName",
            "UCMovieSummaryHdr1_GenreLabel", "ctl00_ctl00_MainContentPlaceholder", "publishDate", "gz-pTop3x",
            "userId", "getURL", "shsNamD", "vhMpg", "pcCont", "H1Css", "ePhoto", "zSubNav", "navTabLeftEnd",
            "mediapage4column1and3", "HTMLTag", "col-md-12", "u-bold"]


@pytest.mark.parametrize("name", HASHED)
def test_hashed_names_flagged(name):
    from drift.selectors import looks_hashed
    assert looks_hashed(name)


@pytest.mark.parametrize("name", READABLE)
def test_readable_names_not_flagged(name):
    from drift.selectors import looks_hashed
    assert not looks_hashed(name)


def test_gold_falls_back_from_hashed_class_old_may_use_it():
    from drift.selectors import allow_hashed, selector_has_hashed
    html = ('<html><body><div><span class="price__9gLfjPSjp" itemprop="price">$5</span></div>'
            '<span class="x">$9</span></body></html>')
    tree = LexborHTMLParser(html)
    target = tree.css_first("span[itemprop]")
    gold = shortest_first(derive_selectors(tree, target))
    assert gold and not any(selector_has_hashed(s) for _, s in gold)
    assert ("attribute", '[itemprop="price"]') in gold                          # non-hashed fallbacks exist
    assert gold[0][1] == min((s for _, s in gold), key=len)                      # gold rule stays shortest-first
    with allow_hashed():
        old = derive_selectors(tree, target)
    assert any(s == ".price__9gLfjPSjp" for _, s in old)                        # old selectors may use it
    assert not any(s == ".price__9gLfjPSjp" for _, s in derive_selectors(tree, target))   # switch is reset


def test_selector_has_hashed():
    from drift.selectors import selector_has_hashed
    assert selector_has_hashed(".eErqIx") and selector_has_hashed('h1.text_TAw0W35QK_')
    assert not selector_has_hashed("span.mntl-bylines__item") and not selector_has_hashed('[itemprop="author"]')


def test_kind_and_styled_context():
    from drift.selectors import page_is_styled
    assert looks_hashed("name_RiltKdop13", "class") and not looks_hashed("ctl00_Head1", "id")
    assert not looks_hashed("UCMovieSummaryHdr1_Pipe1Label", "id")
    assert not looks_hashed("hcRjeq") and looks_hashed("hcRjeq", "class", styled=True)
    assert looks_hashed("BaseText-ewhhUZ", "class", styled=True)
    assert not looks_hashed("byline__name-link", "class", styled=True)          # readable stays readable
    assert page_is_styled('<div class="BaseWrap-sc-gjQpdd x">') and page_is_styled('<p class="sc-abc12">')
    assert not page_is_styled('<div class="disc-list">')
    styled = ('<html><body><div class="BaseWrap-sc-gjQpdd"><a class="BylineLink-gEnFiw hcRjeq byline__name-link">'
              'Ann Lee</a></div></body></html>')
    tree = LexborHTMLParser(styled)
    golds = [s for _, s in derive_selectors(tree, tree.css_first("a"))]
    assert golds and not any("hcRjeq" in g or "gEnFiw" in g for g in golds)
    assert any("byline__name-link" in g for g in golds)
