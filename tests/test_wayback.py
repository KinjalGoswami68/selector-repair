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
