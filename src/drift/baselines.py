"""M6 baselines that run on the laptop (no model). Each takes ONLY the visible inputs (drift.prompt.visible):
field, old selector, what it returns now, last known value, snippet. They never see true_value or gold
(tests/test_baselines.py checks this).

keep_old    : answer the old selector unchanged (sanity check; should score near 0).
text_search : find the innermost snippet element whose text equals or is most similar to the last known
              value (difflib ratio); among near-best candidates prefer the one nearest the anchor picker's
              anchors; answer the shortest unique (non-hashed) selector for it. Below the similarity threshold
              -> "gone". The threshold is tuned on VAL only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from difflib import SequenceMatcher

from .anchor import pick_anchor
from .judge import normalise
from .selectors import derive_selectors, shortest_first

_SKIP = {"script", "style", "noscript", "svg", "head", "title", "meta", "template"}
NEAR_BEST = 0.05          # candidates within this ratio of the best count as ties -> nearest anchor wins


def answer(status: str, selector: str | None = None) -> str:
    return json.dumps({"status": status, "selector": selector}, ensure_ascii=False)


def keep_old(inp: dict) -> str:
    return answer("repaired", inp["old_selector"])


@dataclass
class Found:
    ratio: float              # best similarity found (0 if no candidate)
    selector: str | None      # shortest unique selector for the chosen element (None if none)


def _depth_chain(node) -> list[int]:
    chain = []
    while node is not None:
        chain.append(node.mem_id)
        node = node.parent
    return chain[::-1]


def _distance(a_chain: list[int], b_chain: list[int]) -> int:
    common = 0
    for x, y in zip(a_chain, b_chain):
        if x != y:
            break
        common += 1
    return (len(a_chain) - common) + (len(b_chain) - common)


def text_search_find(inp: dict) -> Found:
    """The threshold-independent part: best candidate and its selector."""
    target = normalise(inp["last_known_value"] or "")
    if not target:
        return Found(0.0, None)
    anchors = pick_anchor(inp["html_snippet"], inp["field"], inp["old_selector"], inp["last_known_value"])
    tree = anchors.tree
    if tree.body is None:
        return Found(0.0, None)
    max_len = 3 * len(target) + 40
    cands = []
    low = target.lower()
    for node in tree.body.traverse():
        if node.tag.startswith("-") or node.tag in _SKIP:
            continue
        text = normalise(node.text(deep=True))
        if not text or len(text) > max_len:
            continue
        kids = [c for c in node.iter() if not c.tag.startswith("-")]
        if any(normalise(c.text(deep=True)) == text for c in kids):
            continue                                  # a child has the same text: that one is innermost
        ratio = 1.0 if text == target else SequenceMatcher(None, text.lower(), low).ratio()
        cands.append((ratio, node))
    if not cands:
        return Found(0.0, None)
    best = max(r for r, _ in cands)
    near = [n for r, n in cands if r >= best - NEAR_BEST]
    if anchors.nodes and len(near) > 1:
        a_chains = [_depth_chain(a) for a in anchors.nodes]
        near.sort(key=lambda n: min(_distance(_depth_chain(n), ac) for ac in a_chains))
    chosen = near[0]
    sels = shortest_first(derive_selectors(tree, chosen))
    return Found(best, sels[0][1] if sels else None)


def text_search(inp: dict, threshold: float) -> str:
    f = text_search_find(inp)
    if f.ratio < threshold or not f.selector:
        return answer("gone")
    return answer("repaired", f.selector)
