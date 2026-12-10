"""M5 Wayback pieces, offline: a fake HTTP session stands in for the network."""

import json
import re
from pathlib import Path

import pytest
from selectolax.lexbor import LexborHTMLParser

from drift.wayback import CacheFull, Wayback, decode_html, locate, parse_number, structured_values

ROOT = Path(__file__).resolve().parent.parent

PAGE = """<html><head><title>Paneer Tikka - Site</title>
<script type="application/ld+json">{"@context":"https://schema.org","@graph":[{"@type":"WebSite","name":"Site"},
{"@type":"Recipe","name":"Paneer Tikka","author":{"@type":"Person","name":"Asha Rao"},
"aggregateRating":{"@type":"AggregateRating","ratingValue":"4.5"}}]}</script>
<meta property="og:title" content="OG title"></head><body>
<h1 class="t">Paneer Tikka</h1><p>by <a class="au">Asha Rao</a></p>
<div class="r"><span>Rating: 4.50</span></div><div class="price">Price: <b>₹1,299.00</b></div>
<span itemprop="sku">SKU-9</span></body></html>"""


def test_structured_values_jsonld_microdata():
    sd = structured_values(PAGE)
    assert sd["name"] == ("Paneer Tikka", "json-ld")          # Recipe node, not the WebSite node
    assert sd["author"] == ("Asha Rao", "json-ld")
    assert sd["ratingValue"] == ("4.5", "json-ld")
    assert sd["sku"] == ("SKU-9", "microdata")


def test_opengraph_only_when_no_name():
    sd = structured_values('<html><head><meta property="og:title" content="Only OG"></head><body></body></html>')
    assert sd["name"] == ("Only OG", "opengraph")


def test_locate_unique_innermost_and_numeric_tolerance():
    tree = LexborHTMLParser(PAGE)
    assert locate(tree, "name", "Paneer Tikka").tag == "h1"      # <title> is ignored
    assert locate(tree, "ratingValue", "4.5").text() == "Rating: 4.50"
    assert locate(tree, "price", "1299").tag == "b"              # innermost wins over the div
    dup = LexborHTMLParser("<body><p>Same</p><div>Same</div></body>")
    assert locate(dup, "name", "Same") is None                   # not unique -> skipped


def test_parse_number_and_decode():
    assert parse_number("1,299.00") == 1299.0 and parse_number("1.299,00") == 1299.0 and parse_number("12,5") == 12.5
    assert decode_html("नमस्ते".encode("utf-8"), "text/html; charset=utf-8") == "नमस्ते"
    assert decode_html(b'<meta charset="windows-1252">caf\xe9') .endswith("café")


class FakeResponse:
    def __init__(self, status, body=b"", headers=None):
        self.status_code, self.content, self.headers = status, body, headers or {}


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls, self.headers = list(responses), [], {}

    def get(self, url, timeout, allow_redirects):
        assert allow_redirects is False                  # every hop must go through our limiter and cache
        self.calls.append(url)
        return self.responses.pop(0)


def _client(tmp_path, responses, **kw):
    wb = Wayback(tmp_path / "cache", min_interval=0.0, **kw)
    wb.session = FakeSession(responses)
    return wb


def test_backoff_on_429_then_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("drift.wayback.time.sleep", lambda s: None)
    wb = _client(tmp_path, [FakeResponse(429, headers={"Retry-After": "1"}), FakeResponse(200, b"<html>ok</html>")])
    assert wb.get("https://x/a")[0] == 200 and wb.requests == 2 and wb.backoffs == 1
    again = _client(tmp_path, [])                         # new client, same cache dir: resume without network
    assert again.get("https://x/a") == (200, {}, b"<html>ok</html>") and again.requests == 0


def test_redirects_followed_by_hand(tmp_path):
    wb = _client(tmp_path, [FakeResponse(302, headers={"Location": "/b"}), FakeResponse(200, b"B")])
    status, _, body, final = wb.get_follow("https://x/a")
    assert (status, body, final) == (200, b"B", "https://x/b") and wb.requests == 2


def test_cache_limit_stops(tmp_path):
    wb = _client(tmp_path, [FakeResponse(200, b"x" * 5000)], max_cache_bytes=10)
    wb.get("https://x/1")
    with pytest.raises(CacheFull):
        wb.get("https://x/2")


def test_domain_list_rules():
    cfg = json.loads((ROOT / "configs" / "wayback_domains.json").read_text(encoding="utf-8"))
    doms = cfg["domains"]
    swde_sites = {s for v in json.loads((ROOT / "data" / "splits.json").read_text())["splits"].values() for s in v}
    for d in doms:
        assert d["role"] in ("real_test", "modern_train")
        re.compile(d["detail_regex"])
        labels = set(re.split(r"[.]", d["domain"]))
        assert not labels & swde_sites, d["domain"]               # no SWDE site
    non_en = [d for d in doms if d["lang"] != "en"]
    assert len(non_en) >= 12 and len({d["lang"] for d in non_en}) >= 6 and "hi" in {d["lang"] for d in non_en}
    assert len({d["domain"] for d in doms}) == len(doms)          # one role per domain


def test_cdx_failure_is_not_empty(tmp_path, monkeypatch):
    """A 504 from the CDX server must come back as None (failure), never as [] (no captures)."""
    monkeypatch.setattr("drift.wayback.time.sleep", lambda s: None)
    wb = _client(tmp_path, [FakeResponse(504)] * 6, max_retries=6)
    assert wb.cdx(url="x.com/") is None
    ok = _client(tmp_path, [FakeResponse(200, b"[]\n")])
    assert ok.cdx(url="y.com/") == []


# ---- owner rules B and C (7 Dec 2026)
from drift.wayback import find_target  # noqa: E402


def test_number_in_related_carousel_is_skipped():
    html = ('<body><h1>Pasta</h1><div id="gz-related-swiper"><div><ul><li>Easy</li><li>4.5</li></ul></div></div>'
            '</body>')
    assert find_target(LexborHTMLParser(html), "ratingValue", "4.5") == (None, "in_repeated_block")


def test_number_in_repeated_cards_or_footer_is_skipped():
    cards = "".join(f'<div class="item"><b>{v}</b></div>' for v in ("3.9", "4.5", "4.1"))
    assert find_target(LexborHTMLParser(f"<body><main>{cards}</main></body>"), "ratingValue", "4.5")[1] == "in_repeated_block"
    foot = '<body><main><p>Hi</p></main><footer><span>Rated 4.5</span></footer></body>'
    assert find_target(LexborHTMLParser(foot), "ratingValue", "4.5")[1] == "in_nav_header_footer_aside"


def test_number_with_itemprop_wins_even_if_repeated_elsewhere():
    html = ('<body><div class="related"><span>4.5</span></div><div><span itemprop="ratingValue">4.5</span>'
            '</div></body>')
    node, rule = find_target(LexborHTMLParser(html), "ratingValue", "4.5")
    assert rule == "itemprop" and node.attributes["itemprop"] == "ratingValue"


def test_number_unique_in_main_content_is_kept():
    html = '<body><main><div class="rating"><strong>4.50</strong></div></main></body>'
    node, rule = find_target(LexborHTMLParser(html), "ratingValue", "4.5")
    assert rule == "unique" and node.tag == "strong"


def test_name_rule_h1():
    html = ('<body><nav><a>Paneer Tikka</a></nav><h1><span>Paneer Tikka</span></h1>'
            '<p class="crumb">Paneer Tikka</p></body>')
    node, rule = find_target(LexborHTMLParser(html), "name", "Paneer Tikka")
    assert rule == "h1" and node.tag == "span"
    two = "<body><h1>Same</h1><h1>Same</h1></body>"
    assert find_target(LexborHTMLParser(two), "name", "Same") == (None, "not_unique_h1_count_2plus")
    assert find_target(LexborHTMLParser("<body><p>A b</p><div>A b</div></body>"), "author", "A b") == (None, "not_unique")


def test_offline_mode_never_requests(tmp_path):
    wb = _client(tmp_path, [FakeResponse(200, b"<html>x</html>")])
    wb.get("https://x/cached")
    off = Wayback(tmp_path / "cache", min_interval=0.0, offline=True)
    off.session = FakeSession([])                       # any request would pop from an empty list
    assert off.get("https://x/cached")[0] == 200
    assert off.get("https://x/missing") == (-3, {}, b"") and off.requests == 0 and off.offline_misses == 1


def test_probe_uses_one_try(tmp_path, monkeypatch):
    monkeypatch.setattr("drift.wayback.time.sleep", lambda s: None)
    wb = _client(tmp_path, [FakeResponse(504)] * 6)
    assert wb.cdx(url="z.com/", retries=1) is None and wb.requests == 1


def test_header_inside_article_allowed_only_when_asked():
    """Owner, 10 Dec 2026: a rating in the recipe's own <header> (inside <article>) is allowed for TRAIN rows."""
    html = ("<body><header><nav>Home</nav></header><main><article><header><h1>Soup</h1>"
            "<div><p>4.5</p></div></header><p>Text</p></article></main></body>")
    assert find_target(LexborHTMLParser(html), "ratingValue", "4.5") == (None, "in_nav_header_footer_aside")
    node, rule = find_target(LexborHTMLParser(html), "ratingValue", "4.5", header_in_article_ok=True)
    assert rule == "unique_article_header" and node.text() == "4.5"
    top = "<body><header><div><p>4.5</p></div></header><main><article><p>Text</p></article></main></body>"
    assert find_target(LexborHTMLParser(top), "ratingValue", "4.5", header_in_article_ok=True)[1] == \
        "in_nav_header_footer_aside"
    nav = "<body><main><article><header><nav><p>4.5</p></nav></header></article></main></body>"
    assert find_target(LexborHTMLParser(nav), "ratingValue", "4.5", header_in_article_ok=True)[1] == \
        "in_nav_header_footer_aside"
