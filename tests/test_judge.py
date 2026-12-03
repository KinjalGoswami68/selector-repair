from drift.judge import check, check_template, extract

OLD_PAGE = '<div class="product"><span class="price">₹499</span></div>'
NEW_PAGE = '<div class="item"><span class="cost-x9f2">₹549</span><span class="price-old">₹499</span></div>'


def test_loud_old_selector_matches_nothing():
    # After the redesign, span.price no longer exists.
    assert extract("span.price", NEW_PAGE) == []
    assert check("span.price", NEW_PAGE, "₹549") is False


def test_silent_old_selector_returns_wrong_value():
    # "div span" still matches, but the FIRST match is not what we want on a page where order changed.
    page = '<div><span>Free delivery</span><span>₹549</span></div>'
    assert check("div span", page, "₹549", unique=False) is False
    assert check("div span:nth-child(2)", page, "₹549") is True


def test_repaired_selector_passes():
    assert check("span.cost-x9f2", NEW_PAGE, "₹549") is True


def test_current_value_differs_from_last_known():
    # The judge uses the TRUE current value; searching for the old value finds the wrong element.
    assert check("span.price-old", NEW_PAGE, "₹499") is True   # matches old text...
    assert check("span.price-old", NEW_PAGE, "₹549") is False  # ...but that is not the current price


def test_invalid_selectors_return_false_and_never_raise():
    for bad in ["span[", "", "   ", ">>>", "p:nth-child(", "::bogus", None, 123]:
        assert check(bad, NEW_PAGE, "₹549") is False


def test_non_unique_match_fails_when_unique_required():
    page = "<ul><li class='p'>10</li><li class='p'>10</li></ul>"
    assert check("li.p", page, "10", unique=True) is False
    assert check("li.p", page, "10", unique=False) is True


def test_hindi_text():
    page = '<h1 class="shirshak">  नमस्ते   दुनिया </h1>'
    assert check("h1.shirshak", page, "नमस्ते दुनिया") is True
    assert check("h1.shirshak", page, "नमस्ते") is False


def test_whitespace_differences_are_ignored():
    page = "<p id='t'>\n   Blue\tCotton   Shirt\n</p>"
    assert check("#t", page, "Blue Cotton Shirt") is True
    assert check("#t", page, "  Blue  Cotton\nShirt ") is True


def test_nested_text_is_included():
    page = "<div id='n'>Rs <b>1,299</b></div>"
    assert check("#n", page, "Rs 1,299") is True


def test_check_template_fraction():
    pages = [
        ("<span class='t'>A</span>", "A"),
        ("<span class='t'>B</span>", "B"),
        ("<span class='u'>C</span>", "C"),   # selector misses here
        ("<span class='t'>D</span>", "X"),   # wrong value here
    ]
    assert check_template("span.t", pages) == 0.5
    assert check_template("span.t", []) == 0.0
    assert check_template("span[", pages) == 0.0


def test_check_gold_requires_unique_match_on_snippet_and_full_page():
    full = "<div><span class='p'>₹549</span></div><aside><span class='p'>₹549</span></aside>"
    snippet = "<div><span class='p'>₹549</span></div>"  # pruning dropped the <aside>
    from drift.judge import check_gold
    assert check("span.p", snippet, "₹549") is True          # looks fine in the snippet...
    assert check_gold("span.p", snippet, full, "₹549") is False  # ...but is not unique on the real page
    assert check_gold("div span.p", snippet, full, "₹549") is True
    assert check_gold("div span.p", snippet, full, "₹999") is False
