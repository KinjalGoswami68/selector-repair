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


def _clean(tree: LexborHTMLParser, keep_positions: bool = False) -> None:
    """Remove unwanted tags and comments from the tree, in place.

    keep_positions=True empties script/style/svg/noscript instead of deleting them (and drops their
    attributes), leaving e.g. <script></script>. They are elements, so deleting them would change what
    :nth-child() means in the snippet compared with the full page. Comments are not elements.
    """
    for node in tree.css(",".join(DROP_TAGS)):
        if keep_positions:
            node.inner_html = ""
            for key in list(node.attributes):
                del node.attrs[key]
        else:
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


def clean_tree(html: str) -> LexborHTMLParser:
    """Parse and clean (stage 1 only). The anchor picker and window_many work on this tree."""
    tree = LexborHTMLParser(html)
    _clean(tree, keep_positions=True)
    return tree


def _chain(node) -> list:
    """node and its ancestors up to <html>, nearest first."""
    out = [node]
    while node.parent is not None and not node.parent.tag.startswith("-"):
        node = node.parent
        out.append(node)
    return out


VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}


def _placeholder(node) -> str:
    """An empty stand-in for an omitted element, e.g. <div></div>. It keeps the positions of the
    elements after it right, so :nth-child() means the same in the snippet as on the full page."""
    return f"<{node.tag}>" if node.tag in VOID else f"<{node.tag}></{node.tag}>"


def window_many(tree: LexborHTMLParser, anchors: list, budget_chars: int = 6000) -> tuple[str, set[int] | None]:
    """Cut a cleaned tree down to budget around SEVERAL anchor elements (best first).

    Returns (snippet, kept). kept = mem_ids of the elements copied WHOLE into the snippet, or None
    when the whole cleaned page fit (then everything is in). A node is inside the snippet if it or
    one of its ancestors is in kept.

    The first anchor is always kept whole, like keep_selector; later anchors only if they fit.
    Then, level by level (siblings of the anchors, then of their parents, ...), whole neighbouring
    siblings are added in turn for each anchor, nearest first, while they fit.
    Element siblings that are dropped but come BEFORE a kept node are written as empty placeholders
    of the same tag, because :nth-child() counts the elements before a node. Their cost is counted.
    """
    cleaned = _finish(tree.html)
    if len(cleaned) <= budget_chars:
        return cleaned, None
    if not anchors:
        return _window(_default_target(tree, budget_chars), budget_chars), set()

    whole: dict[int, object] = {}
    path: dict[int, object] = {}
    holders: dict[int, object] = {}       # omitted earlier siblings shown as placeholders
    size = 0

    def tag_cost(n) -> int:
        return len(_open_tag(n)) + len(n.tag) + 3

    def is_el(n) -> bool:
        return not n.tag.startswith("-")

    def inside_whole(n) -> bool:
        return any(a.mem_id in whole for a in _chain(n))

    def earlier_elements(n) -> list:
        out, sib = [], n.prev
        while sib is not None:
            if is_el(sib):
                out.append(sib)
            sib = sib.prev
        return out

    chains = []
    for rank, a in enumerate(anchors):
        if inside_whole(a) or a.mem_id in path:     # nested in, or holding, an anchor already kept
            continue
        ch = _chain(a)
        new_path = [x for x in ch[1:] if x.mem_id not in path]
        cost = len(_finish(a.html)) + sum(tag_cost(x) for x in new_path)
        freed = [x for x in [a] + new_path if x.mem_id in holders]
        cost -= sum(len(_placeholder(x)) for x in freed)
        new_holders = {}
        for x in [a] + new_path:
            for sib in earlier_elements(x):
                if sib.mem_id not in whole and sib.mem_id not in path and sib.mem_id not in holders                         and sib.mem_id != a.mem_id and all(sib.mem_id != y.mem_id for y in new_path):
                    new_holders[sib.mem_id] = sib
        cost += sum(len(_placeholder(x)) for x in new_holders.values())
        if rank > 0 and size + cost > budget_chars:
            continue
        whole[a.mem_id] = a
        for x in new_path:
            path[x.mem_id] = x
        for x in freed:
            del holders[x.mem_id]
        holders.update(new_holders)
        size += cost
        chains.append(ch)

    def sibling_order(node):
        """Siblings of node, alternating left/right, nearest first."""
        kids = list(node.parent.iter(include_text=True))
        i = next(k for k, kid in enumerate(kids) if kid == node)
        lo, hi = i - 1, i + 1
        while lo >= 0 or hi < len(kids):
            if lo >= 0:
                yield kids[lo]
                lo -= 1
            if hi < len(kids):
                yield kids[hi]
                hi += 1

    depth = max(len(c) for c in chains)
    for level in range(depth):
        gens = [sibling_order(c[level]) for c in chains if level < len(c) - 1]
        stopped = [False] * len(gens)
        while not all(stopped):
            for g, gen in enumerate(gens):
                if stopped[g]:
                    continue
                for sib in gen:
                    if sib.mem_id in whole or sib.mem_id in path:
                        continue
                    piece = len(_finish(sib.html or ""))
                    if sib.mem_id in holders:
                        piece -= len(_placeholder(sib))
                    if size + piece <= budget_chars:
                        whole[sib.mem_id] = sib
                        holders.pop(sib.mem_id, None)
                        size += piece
                    else:
                        stopped[g] = True   # nearest one no longer fits: stop this anchor at this level
                    break
                else:
                    stopped[g] = True

    def render(n) -> str:
        if n.mem_id in whole:
            return _finish(n.html or "")
        if n.mem_id in path:
            inner = []
            for k in n.iter(include_text=True):
                if k.mem_id in whole or k.mem_id in path:
                    inner.append(render(k))
                elif k.mem_id in holders:
                    inner.append(_placeholder(k))
            return _open_tag(n) + "".join(inner) + f"</{n.tag}>"
        return ""

    top = chains[0][-1]
    return render(top), set(whole)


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
