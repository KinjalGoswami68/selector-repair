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
Hashed-looking names (e.g. css-1x9f2k) are skipped, because they change on every deploy.
"""

from __future__ import annotations

import re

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


def looks_hashed(token: str) -> bool:
    """True for machine-made names like css-1x9f2k or a8f3k2 (unstable across deploys)."""
    return bool(_HASHED.match(token))


def _good(token: str | None) -> bool:
    return bool(token) and plain(token) and not looks_hashed(token)


def classes(node) -> list[str]:
    raw = node.attributes.get("class") or ""
    return [c for c in raw.split() if _good(c)]


def node_id(node) -> str | None:
    i = node.attributes.get("id")
    return i if _good(i) else None


def attrs(node) -> list[tuple[str, str]]:
    """Meaningful (name, value) pairs, e.g. ("itemprop", "price")."""
    out = []
    for k, v in node.attributes.items():
        if k in _SKIP_ATTRS or k.startswith("on") or k.startswith("data-drift") or v is None:
            continue
        if not re.match(r"^[a-z][a-z0-9_:-]*$", k):
            continue
        v = v.strip()
        if 0 < len(v) <= 60 and '"' not in v and "\\" not in v and "\n" not in v and not looks_hashed(v):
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
    found = [(s, sel) for s, sel in candidates(target, tree) if check_parsed(sel, tree, expected, unique=True)]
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
