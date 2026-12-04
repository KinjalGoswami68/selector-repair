"""The judge: decides whether a CSS selector extracts the expected value from a page.

Every dataset row must pass this before it is saved, so it is deliberately strict
and deliberately simple.
"""

from __future__ import annotations

import re
from typing import Iterable

from selectolax.lexbor import LexborHTMLParser

_WS = re.compile(r"\s+")


def normalise(text: str | None) -> str:
    """Collapse every run of whitespace (spaces, tabs, newlines, non-breaking spaces) to one space."""
    if text is None:
        return ""
    return _WS.sub(" ", text.replace(" ", " ")).strip()


def select(selector: str, html: str) -> list | None:
    """Return the matching nodes, or None if the selector is invalid. Never raises."""
    if not isinstance(selector, str) or not selector.strip():
        return None
    try:
        return LexborHTMLParser(html).css(selector)
    except Exception:  # selectolax raises SelectolaxError on unparseable selectors
        return None


def extract(selector: str, html: str) -> list[str] | None:
    """Normalised text of every node the selector matches, or None if the selector is invalid."""
    nodes = select(selector, html)
    if nodes is None:
        return None
    return [normalise(n.text(deep=True)) for n in nodes]


def extract_parsed(selector: str, tree: LexborHTMLParser) -> list[str] | None:
    """Like extract, but on an already-parsed page (parsing is the slow part)."""
    if not isinstance(selector, str) or not selector.strip():
        return None
    try:
        nodes = tree.css(selector)
    except Exception:
        return None
    return [normalise(n.text(deep=True)) for n in nodes]


def check_parsed(selector: str, tree: LexborHTMLParser, expected: str, unique: bool = True) -> bool:
    """Same rule as check, on an already-parsed page."""
    values = extract_parsed(selector, tree)
    if not values:
        return False
    if unique and len(values) != 1:
        return False
    return values[0] == normalise(expected)


def check(selector: str, html: str, expected: str, unique: bool = True) -> bool:
    """True if the selector extracts `expected` from `html`.

    unique=True : the selector must match exactly one element, and its text must equal expected.
    unique=False: the FIRST matching element's text must equal expected (what most scrapers do).
    Comparison is on whitespace-normalised text. An invalid selector returns False.
    """
    values = extract(selector, html)
    if not values:
        return False
    if unique and len(values) != 1:
        return False
    return values[0] == normalise(expected)


def check_gold(selector: str, snippet: str, full_html: str, expected: str) -> bool:
    """The rule for GOLD selectors (dataset answers): a unique, correct match on BOTH the pruned
    snippet the model sees AND the full page. Pruning removes elements, so a selector can look
    unique in the snippet while matching several elements on the real page. Those rows are dropped.
    """
    return check(selector, snippet, expected, unique=True) and check(selector, full_html, expected, unique=True)


def check_template(selector: str, pages: Iterable[tuple[str, str]], unique: bool = True) -> float:
    """Fraction of (html, expected) pages on which `check` passes. 0.0 for an empty list."""
    pages = list(pages)
    if not pages:
        return 0.0
    passed = sum(check(selector, html, expected, unique=unique) for html, expected in pages)
    return passed / len(pages)
