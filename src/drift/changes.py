"""The change engine: simulate a site redesign on one SWDE page, deterministically.

A RECIPE is a JSON-able dict, fully concrete (no randomness left in it):
    {"case": "loud", "break": {op...}, "noise": [{op...}, ...], "value_change": {...} | None, "site_seed": n}
The site-level part (case, break, noise) is chosen ONCE per (site, field) by make_site_recipe, so every
page of that site gets the same redesign, like a real template change. The row-level part (value_change,
decoy text) is filled in per page by make_row_recipe from the row seed. apply_recipe(html, value, recipe)
then rebuilds the redesigned page exactly; that is the rebuild rule in the project notes.

The target element is tracked with a private attribute (MARKER) while editing and removed before the
page is used anywhere. Ops address elements relative to the target ("ancestor at depth 2"), which is
what makes one recipe meaningful on every page of a template.
"""

from __future__ import annotations

import copy
import hashlib
import html as html_lib
import random

from selectolax.lexbor import LexborHTMLParser

from .judge import extract_parsed, normalise
from .selectors import MARKER, ancestors, derive_selectors, element_children, selector_tokens

NO_WRAP = {"td", "th", "tr", "tbody", "thead", "tfoot", "li", "dt", "dd", "option", "caption", "col",
           "colgroup", "html", "head", "body", "title", "meta", "link", "optgroup", "legend"}
NO_WRAP_PARENT = {"table", "tbody", "thead", "tfoot", "tr", "ul", "ol", "dl", "select", "head", "html"}
INLINE = {"span", "a", "b", "i", "em", "strong", "font", "small", "big", "label", "abbr", "cite", "u",
          "sup", "sub", "img", "br", "input", "button", "code", "nobr", "acronym", "q", "s", "strike", "tt"}
INLINE_ONLY_PARENTS = INLINE | {"p", "h1", "h2", "h3", "h4", "h5", "h6", "pre"}
SWAP = {"span": ["strong", "em", "b", "label"], "b": ["strong", "span"], "strong": ["b", "span"],
        "em": ["i", "span"], "i": ["em", "span"], "font": ["span"], "label": ["span"], "a": ["span"],
        "div": ["section", "article", "aside"], "p": ["div"], "td": ["th"], "th": ["td"],
        "h1": ["h2"], "h2": ["h3", "h1"], "h3": ["h4", "h2"], "h4": ["h3", "h5"], "h5": ["h4"], "h6": ["h5"],
        "dd": ["dt"], "dt": ["dd"], "li": ["dd"], "small": ["span"], "cite": ["span"]}
HUMAN_RENAMES = ("{}-v2", "c-{}", "{}Value", "product-{}", "{}_new", "js-{}", "{}-text", "item-{}")


class NotApplicable(Exception):
    """This op cannot be applied to this page (e.g. no such ancestor). Carries a short reason code."""


# ---------------------------------------------------------------- helpers

def stable_seed(*parts) -> int:
    """A seed from strings, identical on every machine and run (Python's hash() is randomised)."""
    return int(hashlib.sha1("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:12], 16)


def hashed_name(seed: int, original: str) -> str:
    """A machine-looking class/id name, e.g. css-k3f9a2. looks_hashed() recognises this shape."""
    h = hashlib.sha1(f"{seed}:{original}".encode()).hexdigest()
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    n = int(h[:12], 16)
    body = ""
    for _ in range(6):
        n, r = divmod(n, 36)
        body += digits[r]
    if not any(ch.isdigit() for ch in body):
        body = body[:5] + str(int(h[12], 16) % 10)
    return ("css-", "sc-", "_")[int(h[-1], 16) % 3] + body


def new_name(rng: random.Random, seed: int, original: str, weights: dict) -> str:
    if _pick(rng, weights["rename_style"]) == "hash":
        return hashed_name(seed, original)
    return rng.choice(HUMAN_RENAMES).format(original)


def _pick(rng: random.Random, weights: dict) -> str:
    keys = sorted(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys])[0]


def find_target(tree: LexborHTMLParser):
    marks = tree.css(f"[{MARKER}]")
    return marks[0] if len(marks) == 1 else None


def _target(tree):
    t = find_target(tree)
    if t is None:
        raise NotApplicable("marker_lost")
    return t


def nth_ancestor(node, depth: int):
    """depth 0 = node itself, 1 = parent, ... Never returns html/head/body."""
    chain = [node] + ancestors(node)
    if depth >= len(chain) or chain[depth].tag in ("html", "head", "body"):
        raise NotApplicable("no_such_ancestor")
    return chain[depth]


def _contains_marker(node) -> bool:
    return MARKER in node.attributes or node.css_first(f"[{MARKER}]") is not None


def make_element(tag: str, cls: str | None = None):
    """A new, empty element (selectolax has no create-element call, so we parse a tiny page)."""
    if tag in ("td", "th"):
        snippet = f"<table><tr><{tag}></{tag}></tr></table>"
    elif tag in ("dd", "dt"):
        snippet = f"<dl><{tag}></{tag}></dl>"
    else:
        snippet = f"<{tag}></{tag}>"
    el = LexborHTMLParser(snippet).css_first(tag)
    if cls:
        el.attrs["class"] = cls
    return el


def set_text(node, text: str) -> None:
    node.inner_html = html_lib.escape(text, quote=False)


def _wrap(node, cls: str) -> None:
    parent = node.parent
    if node.tag in NO_WRAP or parent is None or parent.tag in NO_WRAP_PARENT:
        raise NotApplicable("cannot_wrap_here")
    inline = node.tag in INLINE
    if parent.tag in INLINE_ONLY_PARENTS and not inline:
        raise NotApplicable("cannot_wrap_here")
    node.insert_before(make_element("span" if inline else "div", cls))
    wrapper = node.prev
    wrapper.insert_child(node)        # selectolax inserts a COPY ...
    node.decompose()                  # ... so remove the original


def _sibling(node, direction: str):
    sib = node.prev if direction == "prev" else node.next
    while sib is not None and sib.tag.startswith("-"):
        sib = sib.prev if direction == "prev" else sib.next
    return sib


def _replace_class(node, old: str, new: str | None) -> None:
    toks = (node.attributes.get("class") or "").split()
    toks = [new if t == old else t for t in toks if new or t != old]
    if toks:
        node.attrs["class"] = " ".join(toks)
    elif "class" in node.attributes:
        del node.attrs["class"]


# ---------------------------------------------------------------- ops

def op_rename_class(tree, op, ctx):
    nodes = tree.css(f".{op['from']}")
    if not nodes:
        raise NotApplicable("class_not_on_page")
    for n in nodes:
        _replace_class(n, op["from"], op["to"])


def op_rename_id(tree, op, ctx):
    nodes = tree.css(f'[id="{op["from"]}"]')
    if not nodes:
        raise NotApplicable("id_not_on_page")
    for n in nodes:
        n.attrs["id"] = op["to"]


def op_rename_attr_value(tree, op, ctx):
    nodes = tree.css(f'[{op["attr"]}="{op["from"]}"]')
    if not nodes:
        raise NotApplicable("attr_not_on_page")
    for n in nodes:
        n.attrs[op["attr"]] = op["to"]


def op_remove_attr(tree, op, ctx):
    sel = f'[{op["attr"]}="{op["value"]}"]' if op.get("value") is not None else f'[{op["attr"]}]'
    nodes = tree.css(sel)
    if not nodes:
        raise NotApplicable("attr_not_on_page")
    for n in nodes:
        del n.attrs[op["attr"]]


def op_swap_tag(tree, op, ctx):
    node = nth_ancestor(_target(tree), op["depth"])
    if op["to"] not in SWAP.get(node.tag, []):
        raise NotApplicable("tag_not_swappable")
    new = make_element(op["to"])
    for k, v in node.attributes.items():
        new.attrs[k] = v if v is not None else ""
    node.insert_before(new)
    placed = node.prev
    for child in list(node.iter(include_text=True)):
        placed.insert_child(child)
    node.decompose()


def op_insert_wrapper(tree, op, ctx):
    _wrap(nth_ancestor(_target(tree), op["depth"]), op["class"])


def op_insert_decoy(tree, op, ctx):
    """Copy the target's block (ancestor at op['depth']) in front of it, with different text and no ids.
    The copy keeps the classes and attributes, so a class/attribute selector now hits the copy first."""
    node = nth_ancestor(_target(tree), op["depth"])
    if node.parent is None or node.parent.tag in ("html", "head"):
        raise NotApplicable("no_such_ancestor")
    node.insert_before(node)
    decoy = node.prev
    inner = decoy if MARKER in decoy.attributes else decoy.css_first(f"[{MARKER}]")
    set_text(inner, op["text"])
    del inner.attrs[MARKER]
    for n in [decoy] + decoy.css("[id]"):
        if "id" in n.attributes:
            del n.attrs["id"]
    if op.get("wrapper_class"):
        try:
            _wrap(decoy, op["wrapper_class"])
        except NotApplicable:
            pass       # e.g. a table row cannot be wrapped; the bare copy is still a decoy


def op_move_token(tree, op, ctx):
    """Move the class / id / attribute the old selector relies on from the target to a neighbour."""
    target = _target(tree)
    own = normalise(target.text(deep=True))
    neighbour = None
    for depth in range(4):
        try:
            anc = nth_ancestor(target, depth)
        except NotApplicable:
            break
        sib = _sibling(anc, op["to"])
        while sib is not None:
            text = normalise(sib.text(deep=True))
            if text and text != own and not _contains_marker(sib):
                neighbour = sib
                break
            sib = _sibling(sib, op["to"])
        if neighbour is not None:
            break
    if neighbour is None:
        raise NotApplicable("no_neighbour")
    kind, name = op["kind"], op["name"]
    if kind == "class":
        if name not in (target.attributes.get("class") or "").split():
            raise NotApplicable("class_not_on_target")
        _replace_class(target, name, op["replacement"])
        neighbour.attrs["class"] = ((neighbour.attributes.get("class") or "") + " " + name).strip()
    elif kind == "id":
        if target.attributes.get("id") != name:
            raise NotApplicable("id_not_on_target")
        target.attrs["id"] = op["replacement"]
        neighbour.attrs["id"] = name
    else:
        if target.attributes.get(name) != op["value"]:
            raise NotApplicable("attr_not_on_target")
        del target.attrs[name]
        neighbour.attrs[name] = op["value"]


def op_swap_siblings(tree, op, ctx):
    node = nth_ancestor(_target(tree), op["depth"])
    sib = _sibling(node, op["with"])
    if sib is None:
        raise NotApplicable("no_sibling")
    if op["with"] == "prev":
        sib.insert_before(node)
    else:
        sib.insert_after(node)
    node.decompose()


def _scrub(tree, value: str) -> None:
    """Remove every other SMALL element that still shows the value (e.g. a repeated price).
    Big elements holding it (a paragraph, a script) are left alone; the Gate then rejects the row,
    because the owner's rule says a gone value must appear nowhere on the page."""
    value = normalise(value)
    while True:
        holders = []
        for node in tree.root.traverse():
            if node.tag.startswith("-"):
                continue
            text = normalise(node.text(deep=True))
            if value in text and not any(value in normalise(c.text(deep=True)) for c in element_children(node)):
                holders.append((node, text))
        small = [n for n, text in holders if len(text) <= len(value) + 60 and n.tag not in ("html", "body", "head")]
        if not small:
            return
        for n in small:
            n.decompose()


def op_remove_field(tree, op, ctx):
    """gone: delete the target element itself."""
    _target(tree).decompose()
    _scrub(tree, ctx["value"])


def op_remove_section(tree, op, ctx):
    """gone: delete a block around the target (ancestor at depth 1-3), e.g. the row with its label."""
    node = nth_ancestor(_target(tree), op["depth"])
    if len(normalise(node.text(deep=True))) > 600:
        raise NotApplicable("section_too_big")
    node.decompose()
    _scrub(tree, ctx["value"])


def op_empty_field(tree, op, ctx):
    """gone: the element stays but its value is removed, so the old selector may match an EMPTY element."""
    target = _target(tree)
    target.inner_html = ""
    del target.attrs[MARKER]
    _scrub(tree, ctx["value"])


def op_insert_sibling(tree, op, ctx):
    """silent, works on path selectors: copy a neighbouring element (with its real, different text) in
    front of the target's block at op['depth'], so an nth-child() step now lands on the copy."""
    node = nth_ancestor(_target(tree), op["depth"])
    nb = _sibling(node, op["copy"])
    if nb is None or nb.tag != node.tag or _contains_marker(nb) or not normalise(nb.text(deep=True)):
        raise NotApplicable("no_same_tag_neighbour")
    node.insert_before(nb)


def op_hash_classes(tree, op, ctx):
    # Match class tokens directly instead of building a CSS selector: modern pages have classes that are
    # not valid CSS identifiers (md:flex, 1col, w-1/2), which made tree.css() raise. Same result otherwise.
    for old, new in sorted(op["map"].items()):
        for n in tree.css("[class]"):
            if old in (n.attributes.get("class") or "").split():
                _replace_class(n, old, new)


def op_reorder_blocks(tree, op, ctx):
    """Inside the ancestor at op['depth'], move every child block that does NOT hold the target to the
    end, in reverse order."""
    anc = nth_ancestor(_target(tree), op["depth"])
    others = [k for k in element_children(anc) if not _contains_marker(k)]
    if len(others) < 2:
        raise NotApplicable("too_few_blocks")
    for k in reversed(others):
        anc.insert_child(k)
    for k in others:
        k.decompose()


# ---------------------------------------------------------------- "modernise" (owner, 10 Dec 2026)
# Visualize found only 10 attribute-style golds in train_export_v1. Modern React builds hash every class name
# (CSS modules) and mark elements with data-testid / data-* attributes, so the only stable selector is an
# attribute one. All names and values below are OUR GUESS of what such pages look like, not from a survey.

_B62 = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
TESTID_PATTERNS = ("{f}", "{f}-value", "product-{f}", "item-{f}", "{f}-text", "detail-{f}")
NEIGHBOUR_TESTIDS = ("{f}-label", "label", "meta", "subtitle", "badge", "{f}-icon")
SECTION_ATTRS = (("data-component", ("Card", "Details", "Summary", "InfoPanel", "Header", "Content")),
                 ("data-section", ("main", "details", "summary", "info", "overview", "body")),
                 ("data-qa", ("detail-block", "info-row", "main-panel", "summary-box")))


def css_module_name(token: str, seed: int) -> str:
    """CSS-modules style name: token + "__" + an 8-char suffix with upper, lower AND a digit (price__aB3dE9fG).
    drift.selectors.looks_hashed flags it, so a gold can never use it. Deterministic in (seed, token)."""
    n = int(hashlib.sha1(f"{seed}:mod:{token}".encode()).hexdigest()[:15], 16)
    body = ""
    for _ in range(8):
        n, r = divmod(n, 62)
        body += _B62[r]
    body = "A" + body[1:3] + "7" + body[4:6] + "q" + body[7:]      # guarantee upper, digit and lower
    return f"{token}__{body}"


def kebab(field: str) -> str:
    return field.replace("_", "-").lower()


def make_modernise_op(rng: random.Random, field: str, old_selector: str, tree, target, site_seed: int) -> dict:
    """The recipe entry for one modernisation (all choices drawn here, so apply is deterministic)."""
    f = kebab(field)
    testid = rng.choice(TESTID_PATTERNS).format(f=f)
    neighbour = rng.choice([t for t in NEIGHBOUR_TESTIDS if t.format(f=f) != testid]).format(f=f)
    marks = []
    for depth in sorted(rng.sample([1, 2, 3, 4], rng.randint(1, 3))):
        attr, values = rng.choice(SECTION_ATTRS)
        marks.append({"depth": depth, "attr": attr, "value": rng.choice(values)})
    return {"op": "modernise", "seed": stable_seed(site_seed, "modernise"), "testid": testid,
            "neighbour_testid": neighbour, "neighbour": rng.choice(["prev", "next"]), "marks": marks}


def op_modernise(tree, op, ctx):
    """Every class token -> css_module_name; the target gets data-testid; ancestors (by depth) get data-*
    attributes; one neighbour of the target gets a DIFFERENT data-testid (a distractor). Ids are kept, as CSS
    modules do. On gone pages (target removed) only the class hashing and nothing target-relative happens."""
    for n in tree.css("[class]"):
        toks = (n.attributes.get("class") or "").split()
        if toks:
            n.attrs["class"] = " ".join(css_module_name(t, op["seed"]) for t in toks)
    t = find_target(tree)
    if t is None:
        return
    for n in tree.css(f'[data-testid="{op["testid"]}"]'):          # keep our testid unique on the page
        del n.attrs["data-testid"]
    t.attrs["data-testid"] = op["testid"]
    for m in op["marks"]:
        try:
            node = nth_ancestor(t, m["depth"])
        except NotApplicable:
            continue
        node.attrs[m["attr"]] = m["value"]          # depth >= 1, so never the target itself
    nb = _sibling(t, op["neighbour"])
    if nb is not None and not _contains_marker(nb):
        nb.attrs["data-testid"] = op["neighbour_testid"]


OPS = {
    "rename_class": op_rename_class, "rename_id": op_rename_id, "rename_attr_value": op_rename_attr_value,
    "remove_attr": op_remove_attr, "swap_tag": op_swap_tag, "insert_wrapper": op_insert_wrapper,
    "insert_decoy": op_insert_decoy, "move_token": op_move_token, "swap_siblings": op_swap_siblings,
    "remove_field": op_remove_field, "remove_section": op_remove_section, "empty_field": op_empty_field,
    "insert_sibling": op_insert_sibling, "hash_classes": op_hash_classes, "add_wrapper": op_insert_wrapper,
    "reorder_blocks": op_reorder_blocks, "modernise": op_modernise,
}


# ---------------------------------------------------------------- applying a recipe

def locate_target(tree: LexborHTMLParser, value: str):
    """The INNERMOST element whose text equals value, if there is exactly one (the M2 'official' rule)."""
    want = normalise(value)
    found = []
    for node in tree.root.traverse():
        if node.tag.startswith("-"):
            continue
        if normalise(node.text(deep=True)) == want and not any(
            normalise(c.text(deep=True)) == want for c in element_children(node)
        ):
            found.append(node)
    return found[0] if len(found) == 1 else None


def _index_path(node) -> list[int]:
    path = []
    while node.parent is not None:
        kids = list(node.parent.iter(include_text=True))
        path.append(next(i for i, k in enumerate(kids) if k == node))
        node = node.parent
    return path[::-1]


def _follow(tree, path: list[int]):
    node = tree.root
    while node.parent is not None:      # climb to the document node
        node = node.parent
    for i in path:
        kids = list(node.iter(include_text=True))
        if i >= len(kids):
            return None
        node = kids[i]
    return node


class Redesign:
    """Result of apply_recipe: the final page, its parse, and the target in it (None if removed)."""

    def __init__(self, html: str, tree: LexborHTMLParser, target, true_value: str | None):
        self.html, self.tree, self.target, self.true_value = html, tree, target, true_value


def apply_recipe(original_html: str, value: str, recipe: dict) -> Redesign:
    """Rebuild the redesigned page from the original page, the field's value on it, and a row recipe.

    Raises NotApplicable(reason) if the page does not support the recipe.
    The returned html has no MARKER. It is re-parsed twice so the result is exactly what any later
    parse of the same string sees (the HTML parser may move badly nested elements).
    """
    tree = LexborHTMLParser(original_html)
    target = locate_target(tree, value)
    if target is None:
        raise NotApplicable("target_not_unique_on_original")
    target.attrs[MARKER] = "1"
    ctx = {"value": value}
    if recipe.get("value_change"):
        set_text(target, recipe["value_change"]["text"])
    for op in [recipe["break"]] + list(recipe.get("noise", [])):
        OPS[op["op"]](tree, op, ctx)

    reparsed = LexborHTMLParser(tree.html)
    marks = reparsed.css(f"[{MARKER}]")
    if recipe["case"] == "gone":
        if marks:
            raise NotApplicable("gone_target_still_there")
        final = reparsed.html
        return Redesign(final, LexborHTMLParser(final), None, None)
    if len(marks) != 1:
        raise NotApplicable("marker_lost")
    mark = marks[0]
    true_value = normalise(mark.text(deep=True))
    del mark.attrs[MARKER]
    path = _index_path(mark)
    final = reparsed.html
    final_tree = LexborHTMLParser(final)
    target = _follow(final_tree, path)
    if target is None or target.tag.startswith("-") or normalise(target.text(deep=True)) != true_value:
        raise NotApplicable("reparse_moved_target")
    return Redesign(final, final_tree, target, true_value)


def observed_case(old_selector: str, page: Redesign) -> tuple[str, str | None]:
    """What the old selector does on the new page, judged the way a scraper runs it (first match).
    Returns (case, returned_value): loud / silent / unbroken, or gone when the target was removed."""
    values = extract_parsed(old_selector, page.tree) or []
    returned = values[0] if values else None
    if page.target is None:
        return "gone", returned
    if not values:
        return "loud", None
    if values[0] == normalise(page.true_value):
        return "unbroken", returned
    return "silent", returned


# ---------------------------------------------------------------- choosing recipes

def nth_depths(old_selector: str) -> list[int]:
    """For a pure child-step path ('a > b:nth-child(2) > c'), the target depths whose step uses
    nth-child (0 = the last step). These are the levels where moving a sibling changes the match."""
    if any(c in old_selector for c in (" + ", " ~ ")):
        return []
    steps = [x.strip() for x in old_selector.split(">")]
    if any(" " in x for x in steps):
        return []
    return [d for d, step in enumerate(reversed(steps)) if ":nth-child(" in step]


def _break_op(rng, case, old_selector, tree, target, site_seed, weights) -> dict:
    toks = selector_tokens(old_selector)
    op = _pick(rng, weights["break_ops"][case])
    if op == "rename_class":
        if not toks["classes"]:
            raise NotApplicable("selector_has_no_class")
        c = rng.choice(sorted(set(toks["classes"])))
        return {"op": op, "from": c, "to": new_name(rng, site_seed, c, weights)}
    if op == "rename_id":
        if not toks["ids"]:
            raise NotApplicable("selector_has_no_id")
        i = rng.choice(sorted(set(toks["ids"])))
        return {"op": op, "from": i, "to": new_name(rng, site_seed, i, weights)}
    if op in ("rename_attr_value", "remove_attr"):
        pairs = [(a, v) for a, v in toks["attrs"] if v is not None]
        if not pairs:
            raise NotApplicable("selector_has_no_attr")
        a, v = rng.choice(sorted(pairs))
        if op == "remove_attr":
            return {"op": op, "attr": a, "value": v}
        return {"op": op, "attr": a, "from": v, "to": new_name(rng, site_seed, v, weights)}
    if op == "swap_tag":
        depth = rng.choice([0, 0, 0, 1, 2])
        node = nth_ancestor(target, depth)
        if node.tag not in SWAP:
            raise NotApplicable("tag_not_swappable")
        return {"op": op, "depth": depth, "to": rng.choice(SWAP[node.tag])}
    if op == "insert_wrapper":
        return {"op": op, "depth": rng.choice([0, 0, 1, 2, 3]), "class": new_name(rng, site_seed, "wrap", weights)}
    if op == "insert_decoy":
        return {"op": op, "depth": rng.choice([0, 0, 1, 1, 2, 3]),
                "wrapper_class": rng.choice([None, new_name(rng, site_seed, "promo", weights)]),
                "text": None, "donor_page": None}
    if op == "move_token":
        choices = [("class", c, None) for c in sorted(set(toks["classes"]))]
        choices += [("id", i, None) for i in sorted(set(toks["ids"]))]
        choices += [("attr", a, v) for a, v in sorted(toks["attrs"]) if v is not None]
        if not choices:
            raise NotApplicable("selector_has_no_token")
        kind, name, value = rng.choice(choices)
        return {"op": op, "kind": kind, "name": name, "value": value, "to": rng.choice(["prev", "next"]),
                "replacement": new_name(rng, site_seed, name, weights) if kind != "attr" else None}
    if op in ("swap_siblings", "insert_sibling"):
        depths = nth_depths(old_selector) or [0, 1, 1, 2, 3]
        side = rng.choice(["prev", "next"])
        if op == "swap_siblings":
            return {"op": op, "depth": rng.choice(depths), "with": side}
        return {"op": op, "depth": rng.choice(depths), "copy": side}
    if op == "remove_field":
        return {"op": op}
    if op == "remove_section":
        return {"op": op, "depth": rng.choice([1, 1, 2, 3])}
    if op == "empty_field":
        return {"op": op}
    raise ValueError(op)


def _noise_ops(rng, old_selector, tree, site_seed, weights) -> list[dict]:
    n = int(_pick(rng, weights["noise_count"]))
    used = set(selector_tokens(old_selector)["classes"])
    page_classes = sorted({c for node in tree.css("[class]") for c in (node.attributes.get("class") or "").split()
                           if c not in used and c.replace("-", "").replace("_", "").isalnum()})
    ops = []
    left = dict(weights["noise_ops"])
    for _ in range(min(n, len(left))):
        kind = _pick(rng, left)
        del left[kind]                    # each kind of noise at most once per recipe
        if kind == "hash_classes" and page_classes:
            picked = rng.sample(page_classes, min(len(page_classes), rng.randint(3, 8)))
            ops.append({"op": kind, "map": {c: hashed_name(site_seed, c) for c in sorted(picked)}})
        elif kind == "add_wrapper":
            ops.append({"op": kind, "depth": rng.randint(1, 4), "class": new_name(rng, site_seed, "wrap", weights)})
        elif kind == "reorder_blocks":
            ops.append({"op": kind, "depth": rng.randint(2, 5)})
    return ops


def make_row_recipe(site_recipe: dict, row_seed: int, value: str, donors: list[tuple[str, str]],
                    weights: dict) -> dict:
    """Fill the per-page parts of a site recipe. donors = [(page_id, value)] of the same field on OTHER
    pages of the same site, in a fixed order. Value change and decoy text come from them."""
    rng = random.Random(row_seed)
    recipe = copy.deepcopy(site_recipe)
    recipe["value_change"] = None
    pool = [(p, v) for p, v in donors if normalise(v) != normalise(value)]
    if recipe["case"] != "gone" and pool and rng.random() < weights["value_change_prob"]:
        p, v = rng.choice(pool)
        recipe["value_change"] = {"donor_page": p, "text": v}
    if recipe["break"]["op"] == "insert_decoy":
        new_text = recipe["value_change"]["text"] if recipe["value_change"] else value
        decoys = [(p, v) for p, v in pool if normalise(v) != normalise(new_text)]
        if not decoys:
            raise NotApplicable("no_decoy_text")
        p, v = rng.choice(decoys)
        recipe["break"]["text"], recipe["break"]["donor_page"] = v, p
    return recipe


def _works(recipe: dict, old_selector: str, html: str, value: str, donors: list, seed: int, weights: dict) -> bool:
    """Does the recipe give a usable page of the intended case here? (Gone: value nowhere in the text.)"""
    try:
        trial = make_row_recipe(recipe, seed, value, donors, {**weights, "value_change_prob": 0})
        page = apply_recipe(html, value, trial)
    except NotApplicable:
        return False
    seen, returned = observed_case(old_selector, page)
    if seen != recipe["case"]:
        return False
    if seen == "silent" and not returned:
        return False             # matching an EMPTY element is not a usable silent case (Gate rejects it)
    if seen == "gone":
        return normalise(value) not in normalise(page.tree.root.text(deep=True))
    return bool(derive_selectors(page.tree, page.target, page.true_value))


def make_site_recipe(case: str, old_selector: str, refs: list[tuple[str, str, list]], site_seed: int,
                     weights: dict, min_share: float = 0.6, extra_noise=None) -> dict | None:
    """Try seeded random recipes until one produces `case` on the first reference page AND on at least
    min_share of all reference pages. refs = [(html, value, donors)], first one is the main reference.
    Checking several pages avoids recipes that only fit one page of the template.
    Returns None if no attempt works (counted by the builder as no_recipe_for_<case>)."""
    rng = random.Random(site_seed)
    ref_html, ref_value, _ = refs[0]
    # Draw the ORDER of break ops by weight once, then give each op its share of attempts before the next.
    # (Drawing a fresh op per attempt let the op that almost always works, insert_decoy, crowd out the rest.)
    left, order = dict(weights["break_ops"][case]), []
    while left:
        order.append(_pick(rng, left))
        del left[order[-1]]
    per_op = max(1, weights["recipe_attempts"] // len(order))
    for op_name in order:
        only = {**weights, "break_ops": {**weights["break_ops"], case: {op_name: 1.0}}}
        for _ in range(per_op):
            tree = LexborHTMLParser(ref_html)
            target = locate_target(tree, ref_value)
            if target is None:
                return None
            try:
                recipe = {"case": case, "site_seed": site_seed,
                          "break": _break_op(rng, case, old_selector, tree, target, site_seed, only),
                          "noise": _noise_ops(rng, old_selector, tree, site_seed, weights)}
                if extra_noise is not None:     # e.g. modernise; still <= 3 noise changes in total
                    recipe["noise"] = recipe["noise"][:2] + [extra_noise(rng, old_selector, tree, target, site_seed)]
            except NotApplicable:
                continue
            if not _works(recipe, old_selector, *refs[0], site_seed, weights):
                continue
            ok = 1 + sum(_works(recipe, old_selector, *r, site_seed, weights) for r in refs[1:])
            if ok >= min_share * len(refs):
                return recipe
    return None
