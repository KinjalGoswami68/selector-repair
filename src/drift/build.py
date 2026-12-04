"""Build verified dataset rows from SWDE pages: old selector -> redesign -> anchor + snippet -> gold -> Gate.

One GROUP = one (vertical, site, field). Per group:
  1. pages where the field has one value that is a unique innermost element;
  2. the OLD selector: one per group (a real scraper has one selector per field per site), chosen with
     a seeded, style-weighted pick among selectors that are unique and correct on >= min_coverage of
     those pages. Rows only use pages where it works;
  3. one site-level recipe for the group's case type (drift.changes);
  4. per page: row recipe -> redesigned page -> case check -> anchor + snippet -> gold -> Gate.
Every skipped page is counted under a short reason code, so the yield is visible.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from selectolax.lexbor import LexborHTMLParser

from .anchor import pick_anchor
from .changes import (NotApplicable, _follow, _index_path, _pick, apply_recipe, locate_target, make_row_recipe,
                      make_site_recipe, observed_case, stable_seed)
from .judge import check, check_parsed, normalise
from .prune import _clean, window_many
from .schema import Gate, Row
from .selectors import MARKER, derive_selectors
from .swde import load_groundtruth, read_page

REF_PAGES = 6    # a site recipe must work on most of this many pages before it is used


@dataclass
class BuildLog:
    attempted: int = 0                                   # pages tried as rows
    reasons: Counter = field(default_factory=Counter)    # pre-Gate skips by reason
    groups: Counter = field(default_factory=Counter)     # group outcomes
    recall: dict = field(default_factory=dict)           # split -> [target in snippet, non-gone rows that reached the snippet]
    old_styles_available: Counter = field(default_factory=Counter)

    def note_recall(self, split: str, inside: bool) -> None:
        r = self.recall.setdefault(split, [0, 0])
        r[0] += inside
        r[1] += 1


def load_site(vertical: str, site: str, info: dict, max_pages: int = 150) -> tuple[dict, dict]:
    """(pages {page_id: html}, groundtruth {field: {page_id: [values]}}) for the first max_pages pages."""
    gt, _ = load_groundtruth(vertical, site, info)
    pages = {}
    for path in sorted(info["pages_dir"].glob("*.htm"))[:max_pages]:
        pages[path.stem] = read_page(path)[1]
    return pages, gt


def target_in_snippet(page_html: str, page_tree: LexborHTMLParser, target, anchors_tree, kept) -> bool:
    """Is the true target inside the snippet? Done AFTER the anchor picker has finished; it only
    reads the picker's output (the kept set), never feeds anything back into it."""
    if kept is None:
        return True
    marked = LexborHTMLParser(page_html)
    node = _follow(marked, _index_path(target))
    node.attrs[MARKER] = "1"
    _clean(marked, keep_positions=True)     # same cleaning as clean_tree
    found = marked.css_first(f"[{MARKER}]")
    if found is None:
        return False                  # target sat inside something cleaning removes (e.g. noscript)
    same = _follow(anchors_tree, _index_path(found))
    while same is not None:
        if same.mem_id in kept:
            return True
        same = same.parent
    return False


def choose_old_selector(trees: dict, values: dict, ref_id: str, ref_target, rng: random.Random,
                        weights: dict, log: BuildLog) -> tuple[str, str, list[str]] | None:
    """Returns (style, selector, page_ids where it is unique and correct) or None."""
    cands = derive_selectors(trees[ref_id], ref_target, values[ref_id])
    need = weights["old_selector_min_coverage"] * len(trees)
    by_style: dict[str, tuple[str, list[str]]] = {}
    for style, sel in cands:
        ok = [p for p in sorted(trees) if check_parsed(sel, trees[p], values[p], unique=True)]
        if len(ok) >= need and (style not in by_style or len(ok) > len(by_style[style][1])):
            by_style[style] = (sel, ok)
    for s in by_style:
        log.old_styles_available[s] += 1
    if not by_style:
        return None
    style = _pick(rng, {s: w for s, w in weights["old_selector_style"].items() if s in by_style})
    sel, ok = by_style[style]
    return style, sel, ok


def build_group(vertical: str, site: str, fld: str, split: str, pages: dict, gt: dict, case_order: list[str],
                weights: dict, gate: Gate, log: BuildLog, cap: int, budget: int, global_seed: int,
                limit: int | None = None) -> tuple[list[Row], str | None]:
    """Build up to `cap` rows for one group. case_order = case types to try, best first.
    Returns (rows, case used or None)."""
    values = {p: normalise(v[0]) for p, v in sorted(gt[fld].items()) if len(v) == 1 and p in pages}
    trees, targets = {}, {}
    for p in sorted(values):
        trees[p] = LexborHTMLParser(pages[p])
    ref_id = ref_target = None
    for p in sorted(values):
        t = locate_target(trees[p], values[p])
        if t is not None:
            ref_id, ref_target = p, t
            break
    if ref_id is None:
        log.groups["no_unique_target_on_any_page"] += 1
        return [], None
    group_seed = stable_seed(global_seed, vertical, site, fld)
    picked = choose_old_selector(trees, values, ref_id, ref_target, random.Random(group_seed), weights, log)
    if picked is None:
        log.groups["no_old_selector_with_coverage"] += 1
        return [], None
    old_style, old_sel, ok_pages = picked
    if ref_id not in ok_pages:
        ref_id = ok_pages[0]
    donors_all = [(p, values[p]) for p in ok_pages]

    recipe = case = None
    ref_ids = [ref_id] + [p for p in ok_pages if p != ref_id][:REF_PAGES - 1]
    refs = [(pages[p], values[p], [d for d in donors_all if d[0] != p]) for p in ref_ids]
    for c in case_order:
        site_seed = stable_seed(global_seed, vertical, site, fld, c)
        recipe = make_site_recipe(c, old_sel, refs, site_seed, weights)
        if recipe is not None:
            case = c
            break
        log.groups[f"no_recipe_for_{c}"] += 1
    if recipe is None:
        return [], None
    log.groups["built"] += 1

    order = list(ok_pages)
    random.Random(group_seed).shuffle(order)
    rows: list[Row] = []
    for pid in order:
        if len(rows) >= cap or (limit is not None and len(rows) >= limit):
            break
        log.attempted += 1
        value = values[pid]
        row_seed = stable_seed(global_seed, vertical, site, fld, pid)
        try:
            row_recipe = make_row_recipe(recipe, row_seed, value, [d for d in donors_all if d[0] != pid], weights)
            page = apply_recipe(pages[pid], value, row_recipe)
        except NotApplicable as exc:
            log.reasons[str(exc.args[0])] += 1
            continue
        seen, returned = observed_case(old_sel, page)
        if seen != case:
            log.reasons[f"case_is_{seen}_not_{case}"] += 1
            continue

        anchors = pick_anchor(page.html, fld, old_sel, value)
        snippet, kept = window_many(anchors.tree, anchors.nodes, budget)

        gold = gold_style = None
        inside = None
        if case != "gone":
            inside = target_in_snippet(page.html, page.tree, page.target, anchors.tree, kept)
            log.note_recall(split, inside)
            if not inside and split != "test":
                log.reasons["target_not_in_snippet_excluded"] += 1
                continue
            golds = derive_selectors(page.tree, page.target, page.true_value)
            if not golds:
                log.reasons["no_unique_selector_on_new_page"] += 1
                continue
            good = [g for g in golds if check(g[1], snippet, page.true_value, unique=True)] if inside else golds
            gold_style, gold = (good or golds)[0]   # if none fits the snippet, the Gate rejects and counts it

        change_types = [row_recipe["break"]["op"]] + [op["op"] for op in row_recipe["noise"]]
        if row_recipe.get("value_change"):
            change_types.append("value_change")
        row = Row(
            id=f"swde-{vertical}-{site}-{fld}-{pid}", source="swde-synthetic", site=site, lang="en", field=fld,
            old_selector=old_sel, case_type=case, returned_value=returned if case != "loud" else None,
            last_known_value=value, true_value=page.true_value, html_snippet=snippet,
            gold_status="gone" if case == "gone" else "repaired", gold_selector=gold,
            change_types=change_types, split=split, vertical=vertical, page_id=pid, recipe=row_recipe,
            seed=row_seed, old_selector_style=old_style, gold_style=gold_style, target_in_snippet=inside,
        )
        if gate.admit(row, page.html):
            rows.append(row)
    return rows, case


def rebuild_page(root: str | Path, row: Row) -> str:
    """Rebuild the redesigned full page of a SWDE row from (site, page_id, recipe). Used by tests and
    for publishing a rebuild script instead of pages."""
    from .swde import find_sites
    info = find_sites(root)[(row.vertical, row.site)]
    pages, gt = load_site(row.vertical, row.site, info)
    return apply_recipe(pages[row.page_id], normalise(gt[row.field][row.page_id][0]), row.recipe).html
