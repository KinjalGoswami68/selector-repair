"""Shrink a web page so it fits in a small model's input, without losing the target element.

Two stages:
  1. clean  - delete things that never carry field values (scripts, styles, svg, comments, base64 blobs).
  2. window - if still over budget, keep the target element, its ancestors, and as many of the
              nearest neighbours at each level as fit.
"""

from __future__ import annotations

import html as html_lib
import re

from selectolax.lexbor import LexborHTMLParser

DROP_TAGS = ("script", "style", "svg", "noscript")

# data:image/png;base64,iVBORw0... (in src=, href=, or url(...) inside style=)
_BASE64 = re.compile(r"data:[\w.+/-]*;base64,[A-Za-z0-9+/=\r\n]+", re.IGNORECASE)
_WS = re.compile(r"\s+")


def _clean(tree: LexborHTMLParser) -> None:
    """Remove unwanted tags and comments from the tree, in place."""
    for node in tree.css(",".join(DROP_TAGS)):
        node.decompose()
    comments = [n for n in tree.root.traverse(include_text=True) if n.tag == "-comment"]
    for node in comments:
        node.decompose()


def _open_tag(node) -> str:
    """Rebuild an element's opening tag, e.g. <div class="a" hidden>."""
    parts = [node.tag]
    for key, value in node.attributes.items():
        if value is None:
            parts.append(key)
        else:
            parts.append(f'{key}="{html_lib.escape(value, quote=True)}"')
    return "<" + " ".join(parts) + ">"


def _finish(markup: str) -> str:
    """Drop base64 payloads and squeeze whitespace. Done on text, after the tree work."""
    markup = _BASE64.sub("data:,", markup)
    return _WS.sub(" ", markup).strip()


def _partial(node, room: int, from_end: bool) -> str:
    """Return as much of `node` as fits in `room` chars, keeping valid nesting.

    from_end=True keeps the node's LAST children (used for siblings left of the target, so the kept
    part is the part nearest the target); from_end=False keeps its FIRST children.
    Returns "" if not even the empty tag fits. Oversized text is dropped, never cut, because a cut
    value would be a fake value.
    """
    full = _finish(node.html or "")
    if len(full) <= room:
        return full
    if node.tag.startswith("-"):
        return ""
    open_t, close_t = _open_tag(node), f"</{node.tag}>"
    room -= len(open_t) + len(close_t)
    if room <= 0:
        return ""
    kids = list(node.iter(include_text=True))
    if from_end:
        kids.reverse()
    pieces = []
    for kid in kids:
        piece = _partial(kid, room, from_end)
        if not piece:
            break
        pieces.append(piece)
        room -= len(piece)
        if len(piece) < len(_finish(kid.html or "")):
            break  # this child was cut short, so the budget is used up
    if not pieces:
        return ""  # an empty shell like <li class="x"></li> would mislead the model
    if from_end:
        pieces.reverse()
    return open_t + "".join(pieces) + close_t


def _window(target, budget: int) -> str:
    """Keep target + all ancestors; at each level add the nearest siblings outward while they fit.

    Siblings are added alternately left and right so context stays balanced. When a whole sibling
    no longer fits, leftover room is spent on a partial copy of it (the part nearest the target).
    """
    ancestors = []
    node = target
    while node.parent is not None and not node.parent.tag.startswith("-"):
        node = node.parent
        ancestors.append(node)
    # Reserve room for every ancestor's opening and closing tag up front, so the total never overflows.
    reserved = sum(len(_open_tag(a)) + len(a.tag) + 3 for a in ancestors)

    out = _finish(target.html)
    node = target
    for parent in ancestors:
        open_t, close_t = _open_tag(parent), f"</{parent.tag}>"
        kids = list(parent.iter(include_text=True))
        i = next(k for k, kid in enumerate(kids) if kid == node)
        room = budget - len(out) - reserved
        left, right = [], []
        lo, hi = i - 1, i + 1
        left_cut = right_cut = False
        while lo >= 0 and not left_cut or hi < len(kids) and not right_cut:
            if lo >= 0 and not left_cut:
                piece = _finish(kids[lo].html or "")
                if len(piece) <= room:
                    left.append(piece)
                    room -= len(piece)
                    lo -= 1
                else:
                    left_cut = True
            if hi < len(kids) and not right_cut:
                piece = _finish(kids[hi].html or "")
                if len(piece) <= room:
                    right.append(piece)
                    room -= len(piece)
                    hi += 1
                else:
                    right_cut = True
        if left_cut:
            part = _partial(kids[lo], room // 2 if right_cut else room, from_end=True)
            left.append(part)
            room -= len(part)
        if right_cut:
            part = _partial(kids[hi], room, from_end=False)
            right.append(part)
        out = open_t + "".join(reversed(left)) + out + "".join(right) + close_t
        reserved -= len(open_t) + len(close_t)
        node = parent
    return out


def _default_target(tree: LexborHTMLParser, budget: int):
    """With no selector, start from the top of <body> and descend until a node fits the budget."""
    node = tree.body.child if tree.body is not None else None
    while node is not None and node.tag.startswith("-"):
        node = node.next
    if node is None:
        return tree.body
    while len(node.html) > budget:
        child = node.child
        while child is not None and child.tag.startswith("-"):
            child = child.next
        if child is None:
            break
        node = child
    return node


def prune(html: str, keep_selector: str | None = None, budget_chars: int = 6000) -> str:
    """Return a cleaned, budget-limited version of `html`.

    keep_selector is FOR TESTS ONLY. Choosing the window from the true target leaks the answer,
    because at inference time nobody knows where the target is. Dataset rows must use the M3
    anchor picker instead (see the project notes, "Design rule for M3").

    If keep_selector is given, its FIRST match is guaranteed to be in the output, whole, even if
    that element alone is bigger than the budget (then the output is just it plus its ancestors).
    Raises ValueError if keep_selector is invalid or matches nothing, because silently losing the
    target would produce a broken dataset row.
    """
    tree = LexborHTMLParser(html)
    _clean(tree)

    target = None
    if keep_selector is not None:
        try:
            target = tree.css_first(keep_selector)
        except Exception as exc:
            raise ValueError(f"invalid keep_selector: {keep_selector!r}") from exc
        if target is None:
            raise ValueError(f"keep_selector matches nothing after cleaning: {keep_selector!r}")

    cleaned = _finish(tree.html)
    if len(cleaned) <= budget_chars:
        return cleaned
    if target is None:
        target = _default_target(tree, budget_chars)
    return _window(target, budget_chars)
