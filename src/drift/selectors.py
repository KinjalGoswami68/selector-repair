"""Write CSS selectors for one element, in the styles a human scraper would use.

Styles, in the order we prefer them for GOLD answers:
  id        : uses an id, the element's own or a nearby ancestor's      (#price, #main span.amount)
  attribute : uses a meaningful attribute                               (span[itemprop="price"])
  class     : uses class names                                          (span.price, .box .price)
  path      : child steps from the nearest ancestor with an id or a DISTINCTIVE class (one on the
              whole page), e.g. #main > div > span; nth-child() only in a second variant.
              A path from <body> is kept as a last resort.
Gold answers use shortest_first(): the shortest verified selector wins.

Every selector returned is VERIFIED: unique and correct (judge rule) on the page it was derived from.
Hashed-looking names (css-1x9f2k, CSS-module price__9gLfjPSjp, styled-components eErqIx) are skipped,
because they change on every deploy. Owner (7 Dec 2026): GOLD selectors never use them; OLD selectors may
(real scrapers do), so old-selector code wraps its calls in `with allow_hashed():`.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar

from selectolax.lexbor import LexborHTMLParser

from .judge import check_parsed, normalise

STYLES = ("id", "attribute", "class", "path")
MARKER = "data-drift-target"     # the change engine's private mark on the target; never used in selectors

_IDENT = re.compile(r"^-?[A-Za-z_][A-Za-z0-9_-]*$")
_HASHED = re.compile(r"^(css|sc|jsx|emotion|_)[-_]?[a-z0-9]{4,}$|^[a-z]{0,3}[0-9][a-z0-9]{4,}$", re.IGNORECASE)
# Attributes a scraper would not key on: layout, events, links, our own marker.
_SKIP_ATTRS = {"id", "class", "style", "href", "src", "alt", "width", "height", "align", "valign", "bgcolor",
               "border", "cellpadding", "cellspacing", "colspan", "rowspan", "nowrap", "color", "face", "size",
               "onclick", "onload", "onmouseover", "onmouseout", "target", "content", "value", "action",
               "method", "background", "hspace", "vspace", "frameborder", "scrolling", "tabindex", "shape",
               "coords", "language", "charset", "type"}
_BLOCKED_TAGS = {"html", "head", "body"}


def plain(token: str) -> bool:
    """A name we can write directly in CSS (no escaping needed)."""
    return bool(_IDENT.match(token))


_VOWELS = set("aeiouyAEIOUY")
_CAMEL = re.compile(r"[A-Z]{2,}(?=[A-Z][a-z]|$)|[A-Z]?[a-z]+|[A-Z]+")


def _random_part(part: str) -> bool:
    """One piece of a name (split on - and _) that looks machine-made."""
    if len(part) < 5:
        return False
    has_digit, has_alpha = any(c.isdigit() for c in part), any(c.isalpha() for c in part)
    if has_digit and has_alpha:
        if re.fullmatch(r"\d+[a-z]{1,3}", part):       # number + unit: 300px, 12em
            return False
        mixed = any(c.isupper() for c in part) and any(c.islower() for c in part)
        if part[0].isdigit() or (mixed and len(re.findall(r"\d+", part)) >= 2):
            return True                                 # 9gLfjPSjp, 3AcuN, TAw0W35QK, 1ekj3i
        after = re.split(r"\d+", part, maxsplit=1)[1]   # word + number (+ word): ctl00, H1Css, pTop3x,
        return bool(re.search(r"[a-z][A-Z]", after))    # mediapage4column1 ok; W3ignvsP flagged
    if not has_alpha or part.islower() or part.isupper() or len(part) > 8:
        return False
    # short mixed-case letters. Styled-components hashes: ONE lowercase letter followed by pieces that
    # are not words (eErqIx -> Erq Ix, fFSkLA, fMOBgj), or a capitalised piece of 4+ letters with no
    # vowel (fgPsvs -> Psvs). Readable and kept: ePhoto, zSubNav, vhMpg, pcCont, shsNamD, userId.
    pieces = _CAMEL.findall(part)

    def wordlike(p: str) -> bool:
        return len(p) >= 3 and bool(set(p) & _VOWELS)

    if len(pieces[0]) == 1 and pieces[0].islower() and not all(wordlike(p) for p in pieces[1:]):
        return True
    return any(p[0].isupper() and not p.isupper() and len(p) >= 4 and not (set(p) & _VOWELS) for p in pieces)


def looks_hashed(token: str, kind: str = "class", styled: bool = False) -> bool:
    """True for machine-made names that change on every deploy: css-1x9f2k, a8f3k2 (old rule), and
    CSS-module / styled-components names such as price__9gLfjPSjp, eErqIx, text_TAw0W35QK_,
    ArticleDetail_ArticleDetail__name__3AcuN, name_RiltKdop13. Readable names (mntl-bylines__item) are kept.
    kind: "class", "id" or "value" (attribute value). The CSS-module suffix rule is for classes only,
    because ASP.NET ids (ctl00_Head1, UCMovieSummaryHdr1_Pipe1Label) have the same shape.
    styled: the page uses styled-components (see page_is_styled); then any 5-8 letter mixed-case piece
    is a hash (hcRjeq, gxXSuQ, BaseText-ewhhUZ), since such pages generate them by the dozen."""
    if _HASHED.match(token):
        return True
    parts = [p for p in re.split(r"[-_]+", token) if p]
    if kind == "class":
        # CSS modules: name, "_", then a 5-12 char suffix with upper, lower AND digit (name_RiltKdop13)
        for p in re.split(r"_+", token)[1:]:
            if 5 <= len(p) <= 12 and re.search(r"[A-Z]", p) and re.search(r"[a-z]", p) and re.search(r"\d", p):
                return True
        if styled and any(re.fullmatch(r"[A-Za-z]{5,8}", p) and not p.islower() and not p.isupper()
                          and not re.fullmatch(r"[A-Z][a-z]+", p) for p in parts):
            return True
    return any(_random_part(p) for p in parts)


_STYLED_CLASS = re.compile(r'class="(?:[^"]*[\s-])?sc-[A-Za-z0-9]')


def page_is_styled(html_or_tree) -> bool:
    """Does the page use styled-components (a class like sc-abc12 or BaseWrap-sc-gjQpdd)?"""
    if isinstance(html_or_tree, str):
        return bool(_STYLED_CLASS.search(html_or_tree))
    # on a parsed tree: only look at elements whose class contains "sc-" (fast; no re-serialising)
    return any(_STYLED_CLASS.search(f'class="{n.attributes.get("class") or ""}"')
               for n in html_or_tree.css('[class*="sc-"]'))


_ALLOW_HASHED: ContextVar[bool] = ContextVar("allow_hashed", default=False)
_STYLED: ContextVar[bool] = ContextVar("styled_page", default=False)


@contextmanager
def allow_hashed():
    """Inside this block hashed names may be used (for OLD selectors only, never for gold)."""
    token = _ALLOW_HASHED.set(True)
    try:
        yield
    finally:
        _ALLOW_HASHED.reset(token)


def selector_has_hashed(selector: str, styled: bool = False) -> bool:
    """Does a selector use a hashed class, id or attribute value? (gold check: must be False).
    styled=True is the strictest audit (flags every short mixed-case class piece)."""
    bare = re.sub(r'"[^"]*"', '""', selector)
    classes_ = re.findall(r"\.(-?[A-Za-z_][\w-]*)", bare)
    ids = re.findall(r"#(-?[A-Za-z_][\w-]*)", bare)
    values = re.findall(r'="([^"]*)"', selector)
    return (any(looks_hashed(n, "class", styled) for n in classes_) or any(looks_hashed(n, "id") for n in ids)
            or any(looks_hashed(v, "value") for v in values))


def _hashed_ok(token: str, kind: str = "class") -> bool:
    return _ALLOW_HASHED.get() or not looks_hashed(token, kind, _STYLED.get())


def _good(token: str | None, kind: str = "class") -> bool:
    return bool(token) and plain(token) and _hashed_ok(token, kind)


def classes(node) -> list[str]:
    raw = node.attributes.get("class") or ""
    return [c for c in raw.split() if _good(c, "class")]


def node_id(node) -> str | None:
    i = node.attributes.get("id")
    return i if _good(i, "id") else None


def attrs(node) -> list[tuple[str, str]]:
    """Meaningful (name, value) pairs, e.g. ("itemprop", "price")."""
    out = []
    for k, v in node.attributes.items():
        if k in _SKIP_ATTRS or k.startswith("on") or k.startswith("data-drift") or v is None:
            continue
        if not re.match(r"^[a-z][a-z0-9_:-]*$", k):
            continue
        v = v.strip()
        if 0 < len(v) <= 60 and '"' not in v and "\\" not in v and "\n" not in v and _hashed_ok(v, "value"):
            out.append((k, v))
    return out


def ancestors(node, limit: int = 50) -> list:
    """Parents from nearest to farthest, stopping before the document node."""
    out = []
    while node.parent is not None and not node.parent.tag.startswith("-") and len(out) < limit:
        node = node.parent
        out.append(node)
    return out


def element_children(node) -> list:
    return [c for c in node.iter() if not c.tag.startswith("-")]


def _nth(node) -> str:
    """':nth-child(k)' if the parent has other children with the same tag, else ''."""
    parent = node.parent
    if parent is None:
        return ""
    kids = element_children(parent)
    if sum(k.tag == node.tag for k in kids) <= 1:
        return ""
    return f":nth-child({next(i for i, k in enumerate(kids, 1) if k == node)})"


def _anchor_of(node, tree) -> str | None:
    """'#id' if the node has a usable id, else '.cls' for a class found on exactly one element of the
    page (a DISTINCTIVE class), else None. Such a node is a stable starting point for a path."""
    i = node_id(node)
    if i:
        return f"#{i}"
    if tree is not None:
        for c in classes(node):
            if len(tree.css(f".{c}")) == 1:
                return f".{c}"
    return None


def _paths(target, tree, max_anchors: int = 2) -> list[str]:
    """Child-step paths ('>') from the nearest anchored ancestors (id or distinctive class), each
    without and with nth-child, then a last-resort path from <body>."""
    out: list[str] = []

    def add(anchor: str, plain: list[str], nth: list[str]) -> None:
        for steps in (plain, nth):
            p = " > ".join([anchor] + steps[::-1])
            if p not in out:
                out.append(p)

    chain = [target] + ancestors(target)
    plain, nth, found = [], [], 0
    for node in chain:
        if node.tag in ("body", "html"):
            break
        if node is not target:
            anchor = _anchor_of(node, tree)
            if anchor:
                add(anchor, plain, nth)
                found += 1
                if found >= max_anchors:
                    break
        plain.append(node.tag)
        nth.append(node.tag + _nth(node))
    below_body = [n for n in chain if n.tag not in ("body", "html")]
    add("body", [n.tag for n in below_body], [n.tag + _nth(n) for n in below_body])
    return out


def candidates(target, tree=None) -> list[tuple[str, str]]:
    """Unverified (style, selector) candidates for target, most preferred first within each style.
    tree (the page) is needed to recognise distinctive classes for path anchors."""
    tag = target.tag
    out: list[tuple[str, str]] = []
    own_id, own_cls, own_attrs = node_id(target), classes(target), attrs(target)
    anc = ancestors(target)[:6]

    if own_id:
        out += [("id", f"#{own_id}"), ("id", f"{tag}#{own_id}")]
    for a in anc:
        aid = node_id(a)
        if aid:
            for c in own_cls[:2]:
                out.append(("id", f"#{aid} {tag}.{c}"))
                out.append(("id", f"#{aid} .{c}"))
            out.append(("id", f"#{aid} {tag}"))
            break

    for k, v in own_attrs:
        out += [("attribute", f'{tag}[{k}="{v}"]'), ("attribute", f'[{k}="{v}"]')]
    for a in anc[:3]:
        for k, v in attrs(a):
            out.append(("attribute", f'[{k}="{v}"] {tag}'))

    for c in own_cls:
        out += [("class", f".{c}"), ("class", f"{tag}.{c}")]
    if len(own_cls) >= 2:
        out.append(("class", f"{tag}.{own_cls[0]}.{own_cls[1]}"))
    for a in anc[:4]:
        for ac in classes(a)[:2]:
            for c in own_cls[:2]:
                out.append(("class", f".{ac} .{c}"))
                out.append(("class", f"{a.tag}.{ac} {tag}.{c}"))
            out.append(("class", f".{ac} {tag}"))
            out.append(("class", f".{ac} > {tag}"))

    for p in _paths(target, tree):
        out.append(("path", p))
    seen, unique = set(), []
    for style, sel in out:
        if sel not in seen and tag not in _BLOCKED_TAGS:
            seen.add(sel)
            unique.append((style, sel))
    return unique


def derive_selectors(tree: LexborHTMLParser, target, expected: str | None = None) -> list[tuple[str, str]]:
    """Verified (style, selector) pairs for `target` on `tree`, ordered by STYLES preference.

    expected defaults to the target's own normalised text. Each returned selector matches exactly
    one element on the page and that element's text equals expected.
    """
    expected = normalise(target.text(deep=True)) if expected is None else expected
    token = _STYLED.set(page_is_styled(tree))     # styled-components pages: stricter hashed rule
    try:
        cands = candidates(target, tree)
    finally:
        _STYLED.reset(token)
    found = [(s, sel) for s, sel in cands if check_parsed(sel, tree, expected, unique=True)]
    order = {s: i for i, s in enumerate(STYLES)}
    return sorted(found, key=lambda p: order[p[0]])   # stable: keeps the within-style order


def shortest_first(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Gold ordering (owner, M4): shortest selector first; ties broken by style preference."""
    order = {s: i for i, s in enumerate(STYLES)}
    return sorted(pairs, key=lambda p: (len(p[1]), order[p[0]], p[1]))


def selector_tokens(selector: str) -> dict[str, list]:
    """The names a selector depends on: {"tags", "classes", "ids", "attrs": [(name, value|None)]}."""
    return {
        "classes": re.findall(r"\.(-?[A-Za-z_][A-Za-z0-9_-]*)", selector),
        "ids": re.findall(r"#(-?[A-Za-z_][A-Za-z0-9_-]*)", selector),
        "attrs": [(m[0], m[1] or None) for m in re.findall(r'\[([a-z][a-z0-9_:-]*)(?:="([^"]*)")?\]', selector)],
        "tags": re.findall(r'(?:^|[\s>+~])([a-z][a-z0-9]*)', selector),
    }
