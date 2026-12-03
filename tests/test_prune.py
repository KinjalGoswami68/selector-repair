import pytest

from drift.judge import check
from drift.prune import prune

B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="


def big_page(n_filler: int = 400) -> str:
    filler = "".join(f"<li class='f'>filler item number {i} with some words</li>" for i in range(n_filler))
    return (
        "<html><head><style>.a{color:red}</style><script>var x=1;</script></head><body>"
        f"<nav><ul>{filler}</ul></nav>"
        "<main><div class='card'><h1>Shirt</h1><span class='price-z1'>₹549</span></div></main>"
        f"<footer><ul>{filler}</ul></footer>"
        "</body></html>"
    )


def test_removes_junk():
    page = (
        "<body><script>alert(1)</script><style>p{}</style><noscript>enable js</noscript>"
        "<svg><path d='M0 0'/></svg><!-- secret comment -->"
        f"<img src='data:image/png;base64,{B64}'><p id='k'>keep me</p></body>"
    )
    out = prune(page)
    for junk in ["alert(1)", "p{}", "enable js", "<svg", "<path", "secret comment", B64]:
        assert junk not in out
    assert check("#k", out, "keep me")


def test_small_page_untouched_apart_from_cleaning():
    out = prune("<div><p class='x'>hello</p></div>", keep_selector="p.x")
    assert check("p.x", out, "hello")


def test_prune_keeps_target_and_respects_budget():
    page = big_page()
    assert len(page) > 30000
    out = prune(page, keep_selector="span.price-z1", budget_chars=3000)
    assert len(out) <= 3000
    assert check("span.price-z1", out, "₹549")
    assert check("main div.card h1", out, "Shirt")  # ancestors and close siblings survive


def test_prune_keeps_target_even_if_target_alone_exceeds_budget():
    huge = "word " * 5000
    page = f"<body><div>{'<p>x</p>' * 500}</div><article id='a'>{huge}</article></body>"
    out = prune(page, keep_selector="#a", budget_chars=1000)
    assert check("#a", out, huge)


def test_prune_hindi_target():
    page = big_page().replace("₹549", "मूल्य ₹549")
    out = prune(page, keep_selector="span.price-z1", budget_chars=2500)
    assert check("span.price-z1", out, "मूल्य ₹549")


def test_prune_missing_or_invalid_keep_selector_raises():
    with pytest.raises(ValueError):
        prune(big_page(), keep_selector="span.does-not-exist")
    with pytest.raises(ValueError):
        prune(big_page(), keep_selector="span[")


def test_prune_without_selector_respects_budget():
    out = prune(big_page(), budget_chars=2000)
    assert 0 < len(out) <= 2000


def test_prune_context_is_balanced_and_within_budget_for_many_budgets():
    page = big_page()
    for budget in (300, 600, 1000, 2000, 3000, 5000, 8000):
        out = prune(page, keep_selector="span.price-z1", budget_chars=budget)
        assert len(out) <= budget, budget
        assert check("span.price-z1", out, "₹549"), budget
        assert '<li class="f"></li>' not in out  # no empty, misleading shells
        if budget >= 1000:
            assert "<nav>" in out and "<footer>" in out  # context kept on both sides
