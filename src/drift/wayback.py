"""Wayback Machine client and the label finder for real redesign pairs (M5).

Client rules (owner): at most 1 request per second in total (CDX and page fetches together), back off
on 429 / 503, cache EVERY response gzip-compressed under data/raw/wayback (so a run can stop and resume
without refetching), stop when the cache passes a size limit, certificates always verified (truststore).
Redirects are followed by hand so that every hop goes through the rate limit and the cache.

Labels without hand-labelling: structured data in the page (JSON-LD, microdata, Open Graph) gives a
field's value; it is used ONLY to find the target element, which must be the unique innermost element
whose text matches (numbers compared with tolerance for price / rating). The row's value is that
element's own text.
"""

from __future__ import annotations

import gzip
import hashlib
import html as html_lib
import json
import re
import time
from pathlib import Path
from urllib.parse import urlencode, urljoin

from selectolax.lexbor import LexborHTMLParser

from .judge import normalise
from .net import use_system_certificates

USER_AGENT = "selector-repair-research/0.1 (dataset building; respects 1 req/s)"
SNAPSHOT = "https://web.archive.org/web/{ts}id_/{url}"      # id_ = original bytes, no Wayback toolbar
CDX = "https://web.archive.org/cdx/search/cdx"


class CacheFull(Exception):
    """The cache passed its size limit; the owner must be asked before going on."""


class Wayback:
    def __init__(self, cache_dir: str | Path, min_interval: float = 1.0, max_cache_bytes: float = 500e6,
                 max_retries: int = 6):
        import requests
        use_system_certificates()
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval, self.max_cache_bytes, self.max_retries = min_interval, max_cache_bytes, max_retries
        self.cache_bytes = sum(p.stat().st_size for p in self.cache_dir.rglob("*.gz"))
        self.requests = 0          # real network requests made by this object
        self.cache_hits = 0
        self.backoffs = 0
        self._last = 0.0

    # ---- one HTTP GET, cached
    def _path(self, url: str) -> Path:
        key = hashlib.sha1(url.encode("utf-8")).hexdigest()
        return self.cache_dir / key[:2] / f"{key}.gz"

    def get(self, url: str) -> tuple[int, dict, bytes]:
        """(status, selected headers, body). From the cache if present, else one rate-limited request."""
        path = self._path(url)
        if path.exists():
            self.cache_hits += 1
            with gzip.open(path, "rb") as f:
                meta = json.loads(f.readline())
                return meta["status"], meta["headers"], f.read()
        if self.cache_bytes > self.max_cache_bytes:
            raise CacheFull(f"cache is {self.cache_bytes / 1e6:.0f} MB")
        delay = 5.0
        for attempt in range(self.max_retries):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.requests += 1
            try:
                r = self.session.get(url, timeout=90, allow_redirects=False)
            except Exception:                     # connection reset, timeout: back off and retry
                self.backoffs += 1
                time.sleep(delay)
                delay = min(delay * 2, 300)
                continue
            if r.status_code in (429, 503, 504):
                self.backoffs += 1
                retry_after = r.headers.get("Retry-After", "")
                time.sleep(float(retry_after) if retry_after.isdigit() else delay)
                delay = min(delay * 2, 300)
                continue
            keep = {k: r.headers[k] for k in ("Content-Type", "Location") if k in r.headers}
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            with gzip.open(tmp, "wb") as f:
                f.write((json.dumps({"url": url, "status": r.status_code, "headers": keep}) + "\n").encode("utf-8"))
                f.write(r.content)
            tmp.replace(path)                     # whole file or nothing: safe to stop at any moment
            self.cache_bytes += path.stat().st_size
            return r.status_code, keep, r.content
        return -1, {}, b""                        # gave up after retries (not cached, so a rerun tries again)

    def get_follow(self, url: str, max_hops: int = 5) -> tuple[int, dict, bytes, str]:
        """GET, following redirects by hand (each hop rate-limited and cached). Returns final url too."""
        for _ in range(max_hops):
            status, headers, body = self.get(url)
            if status in (301, 302, 303, 307, 308) and headers.get("Location"):
                url = urljoin(url, headers["Location"])
                continue
            return status, headers, body, url
        return -2, {}, b"", url

    # ---- CDX listing
    def cdx(self, **params) -> list[dict] | None:
        """Rows of the CDX API as dicts, or None if the CDX server failed (e.g. 504 on a heavy query).
        None and [] are different on purpose: a failure must never be counted as "no captures".
        Example params: url, matchType, from, to, filter, collapse, limit, fl."""
        params = {"output": "json", **params}
        status, _, body = self.get(CDX + "?" + urlencode(params, doseq=True))
        if status != 200:
            return None
        if not body.strip():
            return []
        data = json.loads(body)
        if not data:
            return []
        head = data[0]
        return [dict(zip(head, row)) for row in data[1:]]

    def snapshot(self, timestamp: str, url: str) -> tuple[int, str, str]:
        """(status, decoded html, final url) of the archived page without the Wayback toolbar."""
        status, headers, body, final = self.get_follow(SNAPSHOT.format(ts=timestamp, url=url))
        return status, decode_html(body, headers.get("Content-Type", "")), final


# ------------------------------------------------------------------ decoding

_META_CHARSET = re.compile(rb"""<meta[^>]+charset=["']?([\w-]+)""", re.I)


def decode_html(body: bytes, content_type: str = "") -> str:
    """Bytes -> text: charset from the header, else from <meta>, else UTF-8, else cp1252."""
    names = []
    m = re.search(r"charset=([\w-]+)", content_type or "", re.I)
    if m:
        names.append(m.group(1))
    m = _META_CHARSET.search(body[:4096])
    if m:
        names.append(m.group(1).decode("ascii", "ignore"))
    names += ["utf-8", "cp1252"]
    for name in names:
        try:
            return body.decode(name)
        except (LookupError, UnicodeDecodeError):
            continue
    return body.decode("utf-8", errors="replace")


# ------------------------------------------------------------------ structured data -> field values

FIELDS = ("name", "headline", "author", "price", "brand", "sku", "isbn", "ratingValue")
NUMERIC = {"price", "ratingValue"}
MAIN_TYPES = {"product", "book", "movie", "recipe", "newsarticle", "article", "blogposting", "reportagenewsarticle",
              "creativework", "tvseries", "videogame", "review", "jobposting", "individualproduct"}


def _first(x):
    if isinstance(x, list):
        return _first(x[0]) if x else None
    return x


def _name_of(x):
    x = _first(x)
    if isinstance(x, dict):
        return x.get("name")
    return x


def _jsonld_nodes(tree) -> list[dict]:
    nodes = []

    def walk(x):
        if isinstance(x, list):
            for y in x:
                walk(y)
        elif isinstance(x, dict):
            nodes.append(x)
            for key in ("@graph", "mainEntity", "itemReviewed"):
                if key in x:
                    walk(x[key])

    for s in tree.css('script[type="application/ld+json"]'):
        try:
            walk(json.loads(s.text(deep=True) or "null", strict=False))
        except (ValueError, RecursionError):
            continue
    return nodes


def _types(node) -> set[str]:
    t = node.get("@type", [])
    return {str(x).lower() for x in (t if isinstance(t, list) else [t])}


def structured_values(html: str) -> dict[str, tuple[str, str]]:
    """field -> (value, source) from JSON-LD first, then microdata, then Open Graph. Values are
    HTML-unescaped and whitespace-normalised. Only short scalar values are kept."""
    tree = LexborHTMLParser(html)
    out: dict[str, tuple[str, str]] = {}

    def put(fieldname, value, source):
        if fieldname in out or value is None or isinstance(value, (dict, list)):
            return
        v = normalise(html_lib.unescape(str(value)))
        if v and len(v) <= 200:
            out[fieldname] = (v, source)

    for node in _jsonld_nodes(tree):
        if not (_types(node) & MAIN_TYPES):
            continue
        put("headline", node.get("headline"), "json-ld")
        put("name", node.get("name") or node.get("title"), "json-ld")
        put("author", _name_of(node.get("author")), "json-ld")
        put("brand", _name_of(node.get("brand")), "json-ld")
        put("sku", node.get("sku"), "json-ld")
        put("isbn", node.get("isbn"), "json-ld")
        offers = _first(node.get("offers"))
        if isinstance(offers, dict):
            put("price", offers.get("price") or offers.get("lowPrice"), "json-ld")
        rating = node.get("aggregateRating")
        if isinstance(rating, dict):
            put("ratingValue", rating.get("ratingValue"), "json-ld")

    for f in FIELDS:
        if f in out:
            continue
        el = tree.css_first(f'[itemprop="{f}"]')
        if el is not None:
            put(f, el.attributes.get("content") or el.text(deep=True), "microdata")

    if "name" not in out and "headline" not in out:
        og = tree.css_first('meta[property="og:title"]')
        if og is not None:
            put("name", og.attributes.get("content"), "opengraph")
    for prop in ("product:price:amount", "og:price:amount"):
        el = tree.css_first(f'meta[property="{prop}"]')
        if el is not None:
            put("price", el.attributes.get("content"), "opengraph")
    return out


# ------------------------------------------------------------------ finding the target element

_NUM = re.compile(r"\d[\d.,\s]*\d|\d")
_SKIP = {"script", "style", "noscript", "title", "head", "meta", "template", "svg"}


def parse_number(text: str) -> float | None:
    """'1,299.00' -> 1299.0, '1.299,00' -> 1299.0, '12,5' -> 12.5. None if not a number."""
    t = re.sub(r"\s", "", text)
    if not t:
        return None
    if "," in t and "." in t:
        t = t.replace(",", "") if t.rfind(".") > t.rfind(",") else t.replace(".", "").replace(",", ".")
    elif "," in t:
        head, _, tail = t.rpartition(",")
        t = t.replace(",", ".") if len(tail) != 3 else t.replace(",", "")
    try:
        return float(t)
    except ValueError:
        return None


def _matches(fieldname: str, text: str, value: str) -> bool:
    if fieldname in NUMERIC:
        want = parse_number(value)
        nums = _NUM.findall(text)
        if want is None or len(nums) != 1 or len(text) > 40:
            return False
        got = parse_number(nums[0])
        return got is not None and abs(got - want) <= max(0.005, abs(want) * 1e-6)
    return text == normalise(value)


def locate(tree: LexborHTMLParser, fieldname: str, value: str):
    """The unique INNERMOST element in <body> whose text matches value, or None (0 or 2+ matches)."""
    body = tree.body
    if body is None:
        return None
    found = []
    for node in body.traverse():
        if node.tag.startswith("-") or node.tag in _SKIP:
            continue
        text = normalise(node.text(deep=True))
        if not text or not _matches(fieldname, text, value):
            continue
        kids = [c for c in node.iter() if not c.tag.startswith("-") and c.tag not in _SKIP]
        if any(_matches(fieldname, normalise(c.text(deep=True)), value) for c in kids):
            continue                          # an inner element matches too: that one is the innermost
        found.append(node)
    return found[0] if len(found) == 1 else None
