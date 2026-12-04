"""Pick where to look on a redesigned page, using ONLY what a real user would know at inference time.

Anti-leakage rule (the project notes): the snippet window must never be chosen using the true target.
pick_anchor therefore takes exactly four inputs: the new page, the field name, the old selector and
the last known value. It never receives the true value, the gold selector or the target element.
tests/test_anchor.py fails if that signature changes or if the builder passes it anything else.

Each element with short text gets a score from four clues:
  similarity  : how close its text is to the last known value
  shape       : same kind of value (price, date, phone, number, url, measure, short/long text)
  tokens      : words shared with the field name and the old selector, in its own or its parents'
                class/id/attributes, or in a nearby label ("Price:")
  relaxed     : it is matched by a loosened version of the old selector (fewer parts, no nth-child)
The weights are OUR GUESS, chosen by reasoning, not tuned on the test split.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import NamedTuple

from selectolax.lexbor import LexborHTMLParser

from .judge import normalise
from .prune import clean_tree

WEIGHTS = {"similarity": 3.0, "shape": 1.0, "tokens": 1.5, "relaxed": 2.0}
MAX_TEXT = 300          # longer texts are blocks, not field values
MAX_HITS = 25           # a relaxed selector matching more than this is too vague to count fully

_MONTHS = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
SHAPES = [
    ("price", re.compile(r"[$£€¥₹]\s?\d|\d[\d,.]*\s?(usd|eur|gbp|inr)\b", re.I)),
    ("phone", re.compile(r"\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}")),
    ("date", re.compile(rf"\b{_MONTHS}\s+\d{{1,2}}|\b\d{{1,2}}\s+{_MONTHS}|\b\d{{1,4}}[/-]\d{{1,2}}[/-]\d{{2,4}}\b|"
                        rf"\b{_MONTHS}\s+\d{{4}}", re.I)),
    ("url", re.compile(r"https?://|www\.|\.(com|edu|org|net|gov)\b", re.I)),
    ("measure", re.compile(r"\d+\s?('|ft|feet|in\b|\"|lbs?|kg|cm|mpg|hp|cyl|l\b)", re.I)),
    ("number", re.compile(r"^[\d\s.,%#-]+$")),
]


def shape(text: str) -> str:
    for name, rx in SHAPES:
        if rx.search(text):
            return name
    return "text_short" if len(text.split()) <= 6 else "text_long"


def tokens(text: str) -> set[str]:
    """Lower-case word pieces: 'productPrice_v2' -> {'product', 'price', 'v2'}."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text or "")
    return {t for t in re.split(r"[^A-Za-z0-9]+", text.lower()) if len(t) >= 2}


def _attr_tokens(node) -> set[str]:
    out = set()
    for k, v in node.attributes.items():
        if k in ("class", "id", "itemprop", "name", "property", "title", "for", "rel") and v:
            out |= tokens(v)
    return out


def relaxed_selectors(old_selector: str) -> list[tuple[str, float]]:
    """Looser versions of the old selector, each with a strength (1.0 = the selector itself)."""
    out = [(old_selector, 1.0)]
    no_nth = re.sub(r":nth-(child|of-type)\(\d+\)", "", old_selector)
    out.append((no_nth, 0.9))
    parts = [p for p in re.split(r"\s*[>+~]\s*|\s+", no_nth.strip()) if p]
    if parts:
        last = parts[-1]
        out.append((last, 0.8))
        bare = re.sub(r"^[a-z][a-z0-9]*", "", last)
        if bare:
            out.append((bare, 0.7))
        for piece in re.findall(r"\.[A-Za-z_][\w-]*|#[A-Za-z_][\w-]*|\[[^\]]+\]", last):
            out.append((piece, 0.6))
        tag = re.match(r"^[a-z][a-z0-9]*", last)
        if len(parts) > 1 and tag:
            out.append((f"{parts[0]} {tag.group(0)}", 0.5))
    for i, (sel, s) in enumerate(list(out)):
        for piece in re.findall(r"\.[A-Za-z_][\w-]*", sel):
            # the name a redesign often keeps part of: '.price' -> any class containing 'price'
            word = piece[1:]
            if len(word) >= 4:
                out.append((f'[class*="{word}"]', 0.45))
    seen, uniq = set(), []
    for sel, s in out:
        if sel and sel not in seen:
            seen.add(sel)
            uniq.append((sel, s))
    return uniq


class Anchors(NamedTuple):
    tree: LexborHTMLParser      # the CLEANED parse of the page; nodes below live in it
    nodes: list                 # best first
    scores: list[float]


def pick_anchor(html: str, field: str, old_selector: str, last_known_value: str, k: int = 3) -> Anchors:
    """Return the k most likely places for the field on the new page (no nesting between them)."""
    tree = clean_tree(html)
    body = tree.body or tree.root
    lkv = normalise(last_known_value)
    lkv_low, lkv_shape = lkv.lower(), shape(lkv)
    query = tokens(field) | tokens(old_selector)
    query -= {"div", "span", "td", "tr", "li", "ul", "table", "body", "nth", "child", "of", "type", "class"}

    hits: dict[int, float] = {}
    for sel, strength in relaxed_selectors(old_selector):
        try:
            matched = tree.css(sel)
        except Exception:
            continue
        if not matched:
            continue
        s = strength if len(matched) <= MAX_HITS else strength * 0.3
        for m in matched[:200]:
            for n in [m] + [d for d in m.traverse() if not d.tag.startswith("-")][:50]:
                hits[n.mem_id] = max(hits.get(n.mem_id, 0.0), s if n == m else s * 0.8)

    scored = []
    for node in body.traverse():
        if node.tag.startswith("-") or node.tag in ("html", "body", "head", "title"):
            continue
        text = normalise(node.text(deep=True))
        if not text or len(text) > MAX_TEXT:
            continue
        kids = [c for c in node.iter() if not c.tag.startswith("-")]
        if any(normalise(c.text(deep=True)) == text for c in kids):
            continue                      # an inner element has the same text: score that one instead
        low = text.lower()
        if low == lkv_low:
            sim = 1.0
        elif lkv_low and min(len(low), len(lkv_low)) * 4 >= max(len(low), len(lkv_low)):
            sim = SequenceMatcher(None, low, lkv_low).ratio()
        else:
            sim = 0.0
        shp = 1.0 if shape(text) == lkv_shape else 0.0
        own = _attr_tokens(node)
        near = set()
        parent = node.parent
        for depth in range(3):
            if parent is None or parent.tag.startswith("-"):
                break
            near |= _attr_tokens(parent)
            parent = parent.parent
        label = node.prev
        while label is not None and (label.tag == "-text" and not normalise(label.text()) or label.tag == "-comment"):
            label = label.prev
        label_toks = tokens(label.text(deep=True)) if label is not None and len(label.text(deep=True)) < 60 else set()
        tok = 0.0
        if query:
            tok = (len(query & own) + 0.5 * len(query & near) + 0.7 * len(query & label_toks)) / len(query)
            tok = min(tok, 1.0)
        score = (WEIGHTS["similarity"] * sim + WEIGHTS["shape"] * shp + WEIGHTS["tokens"] * tok
                 + WEIGHTS["relaxed"] * hits.get(node.mem_id, 0.0))
        scored.append((score, node))

    scored.sort(key=lambda p: -p[0])     # sort is stable: ties keep document order, so runs repeat
    picked, picked_scores = [], []
    for score, node in scored:
        chain_ids = set()
        n = node
        while n is not None:
            chain_ids.add(n.mem_id)
            n = n.parent
        if any(p.mem_id in chain_ids for p in picked):
            continue                       # inside an anchor already picked
        if any(node.mem_id in {a.mem_id for a in p.traverse()} for p in picked):
            continue                       # contains an anchor already picked
        picked.append(node)
        picked_scores.append(round(score, 3))
        if len(picked) == k:
            break
    return Anchors(tree, picked, picked_scores)
