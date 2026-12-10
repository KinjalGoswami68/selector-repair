"""Build verified dataset rows from SWDE pages, in EPISODES, with the M4 sibling check.

GROUP   = one (vertical, site, field).
EPISODE = one old selector + one site-level recipe for a group, giving at most 3 rows (different pages).
          A group can have up to 4 episodes, each with its own seed, old selector and recipe.

Per episode:
  1. pick the old selector (prefer class / attribute / id; path only when nothing else works);
  2. make one recipe for the case type (drift.changes);
  3. up to 3 ROW pages: redesign -> case check -> anchor + snippet;
  4. up to 10 SIBLING pages (other pages of the site) get the same recipe;
  5. gold = the SHORTEST candidate (<= 120 chars) that extracts each sibling's own value on >= 80% of
     >= 5 siblings, and passes the gold rule on the row's snippet and page. One gold per episode
     where possible. Gone episodes instead check the value is absent on >= 80% of siblings;
  6. every row goes through the Gate.
Every skip has a reason code, so the yield is visible.
"""

from __future__ import annotations

import copy
import random
import statistics
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from selectolax.lexbor import LexborHTMLParser

from .anchor import pick_anchor
from .changes import (NotApplicable, Redesign, _follow, _index_path, _pick, apply_recipe, locate_target,
                      make_row_recipe, make_site_recipe, observed_case, stable_seed)
from .judge import check, check_parsed, normalise
from .prune import _clean, window_many
from .schema import GOLD_MAX_CHARS, Gate, Row
from .selectors import MARKER, allow_hashed, derive_selectors, selector_has_hashed, shortest_first
from .swde import load_groundtruth, read_page

REF_PAGES = 6    # a site recipe must work on most of this many pages before it is used


@dataclass
class BuildLog:
    attempted: int = 0                                   # pages tried as rows
    reasons: Counter = field(default_factory=Counter)    # page-level skips before the Gate
    groups: Counter = field(default_factory=Counter)     # group outcomes
    episodes: Counter = field(default_factory=Counter)   # episode outcomes
    recall: dict = field(default_factory=dict)           # split -> [target in snippet, non-gone rows that reached the snippet]
    sibling_pass: list = field(default_factory=list)     # per accepted episode
    recall_detail: list = field(default_factory=list)    # (split, old style, case, inside), for diagnosis only

    def note_recall(self, split: str, inside: bool, style: str = "", case: str = "") -> None:
        r = self.recall.setdefault(split, [0, 0])
        r[0] += inside
        r[1] += 1
        self.recall_detail.append((split, style, case, bool(inside)))


def load_site(vertical: str, site: str, info: dict, max_pages: int = 150) -> tuple[dict, dict]:
    """(pages {page_id: html}, groundtruth {field: {page_id: [values]}}) for the first max_pages pages."""
    gt, _ = load_groundtruth(vertical, site, info)
    pages = {}
    for path in sorted(info["pages_dir"].glob("*.htm"))[:max_pages]:
        pages[path.stem] = read_page(path)[1]
    return pages, gt


def single_values(gt: dict, fld: str, pages: dict) -> dict[str, str]:
    return {p: normalise(v[0]) for p, v in sorted(gt[fld].items()) if len(v) == 1 and p in pages}


def target_in_snippet(page_html: str, target, anchors_tree, kept) -> bool:
    """Is the true target inside the snippet? Run AFTER the anchor picker has finished; it only reads
    the picker's output (the kept set) and never feeds anything back into it."""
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


# ------------------------------------------------------------------ groups and old selectors

@dataclass
class OldOption:
    style: str
    selector: str
    ok_pages: list[str]        # pages where it is unique and correct on the ORIGINAL page


@dataclass
class Group:
    vertical: str
    site: str
    field: str
    split: str
    pages: dict
    values: dict
    options: list[OldOption]


def prepare_group(vertical: str, site: str, fld: str, split: str, pages: dict, gt: dict, weights: dict,
                  log: BuildLog, old_hashed_ok: bool = False) -> Group | None:
    """All old-selector options for a group: candidates from the first page with a unique target,
    kept if unique and correct on >= old_selector_min_coverage of the single-value pages."""
    values = single_values(gt, fld, pages)
    trees = {p: LexborHTMLParser(pages[p]) for p in values}
    ref = ref_target = None
    for p in values:
        t = locate_target(trees[p], values[p])
        if t is not None:
            ref, ref_target = p, t
            break
    if ref is None:
        log.groups["no_unique_target_on_any_page"] += 1
        return None
    need = weights["old_selector_min_coverage"] * len(trees)
    options = []
    if old_hashed_ok:          # owner rule A: OLD selectors may use hashed names (used for Wayback pages)
        with allow_hashed():
            derived = derive_selectors(trees[ref], ref_target, values[ref])
    else:
        derived = derive_selectors(trees[ref], ref_target, values[ref])
    for style, sel in derived:
        ok = [p for p in trees if check_parsed(sel, trees[p], values[p], unique=True)]
        if len(ok) >= need:
            options.append(OldOption(style, sel, ok))
    if not options:
        log.groups["no_old_selector_with_coverage"] += 1
        return None
    return Group(vertical, site, fld, split, pages, values, options)


def choose_old(group: Group, used: list[OldOption], rng: random.Random, weights: dict,
               path_allowed: bool) -> OldOption | None:
    """Prefer class / attribute / id whenever one exists; prefer a style (then a selector) this group
    has not used yet. Path only if no other style exists AND the batch's path quota has room."""
    used_sels = {o.selector for o in used}
    used_styles = {o.style for o in used}
    fresh = [o for o in group.options if o.selector not in used_sels]
    nonpath = [o for o in fresh if o.style != "path"]
    if nonpath:
        styles = sorted({o.style for o in nonpath})
        styles = [s for s in styles if s not in used_styles] or styles
        style = _pick(rng, {s: max(weights["old_selector_style"].get(s, 0.0), 1e-6) for s in styles})
        pool = [o for o in nonpath if o.style == style]
    elif path_allowed:
        pool = [o for o in fresh if o.style == "path"]
    else:
        return None
    if not pool:
        return None
    return sorted(pool, key=lambda o: (-len(o.ok_pages), len(o.selector), o.selector))[0]


# ------------------------------------------------------------------ siblings

def sibling_recipe(row_recipe: dict, index: int, sibling_ids: list[str], values: dict) -> dict:
    """The recipe applied to sibling number `index`: the episode's site-level recipe with no value
    change. A decoy gets the value of the next sibling (cyclic), skipping any equal to this page's
    own value. Depends only on (row recipe, sibling ids, values), so scoring can rebuild it exactly."""
    r = copy.deepcopy(row_recipe)
    r["value_change"] = None
    if r["break"]["op"] == "insert_decoy":
        own = normalise(values[sibling_ids[index]])
        for step in range(1, len(sibling_ids)):
            other = sibling_ids[(index + step) % len(sibling_ids)]
            if normalise(values[other]) != own:
                r["break"]["text"], r["break"]["donor_page"] = values[other], other
                break
        else:
            raise NotApplicable("no_decoy_text")
    return r


def rebuild_siblings(pages: dict, values: dict, row_recipe: dict, sibling_ids: list[str]) -> list[Redesign]:
    return [apply_recipe(pages[p], values[p], sibling_recipe(row_recipe, i, sibling_ids, values))
            for i, p in enumerate(sibling_ids)]


def pick_siblings(pages, values, row_recipe, old_sel, case, pool: list[str], cfg: dict) -> list[str]:
    """Up to cfg['max'] pages from pool on which the recipe gives the same case (tries at most 2x max).
    A decoy's text depends on the final list, so the list is re-checked once it is fixed."""
    chosen: list[str] = []
    for pid in pool[: cfg["max"] * 2]:
        if len(chosen) >= cfg["max"]:
            break
        if len(chosen) == 0 and row_recipe["break"]["op"] == "insert_decoy":
            chosen.append(pid)        # a decoy needs a second sibling for its text; checked below
            continue
        trial = chosen + [pid]
        try:
            page = apply_recipe(pages[pid], values[pid], sibling_recipe(row_recipe, len(trial) - 1, trial, values))
        except NotApplicable:
            continue
        if observed_case(old_sel, page)[0] == case:
            chosen.append(pid)
    while chosen:
        ok = []
        for i, p in enumerate(chosen):
            try:
                pg = apply_recipe(pages[p], values[p], sibling_recipe(row_recipe, i, chosen, values))
                ok.append(observed_case(old_sel, pg)[0] == case)
            except NotApplicable:
                ok.append(False)
        if all(ok):
            break
        chosen = [p for p, good in zip(chosen, ok) if good]
    return chosen


def gold_sibling_fraction(selector: str, siblings: list[Redesign]) -> float:
    """Share of siblings where the selector extracts that page's OWN true value (gold rule: unique)."""
    return sum(check_parsed(selector, s.tree, s.true_value, unique=True) for s in siblings) / len(siblings)


# ------------------------------------------------------------------ one episode

@dataclass
class _Cand:
    pid: str
    value: str
    seed: int
    recipe: dict
    page: Redesign
    returned: str | None
    snippet: str
    inside: bool | None


def build_episode(group: Group, k: int, option: OldOption, case_order: list[str], allowed_ops: dict,
                  weights: dict, gate: Gate, log: BuildLog, budget: int, global_seed: int,
                  used_pages: set, max_rows: int, source: str = "swde-synthetic", id_prefix: str = "swde",
                  lang: str = "en", extra: dict | None = None, extra_noise=None,
                  gold_styles: set | None = None) -> tuple[list[Row], str | None]:
    """One episode -> rows. source / id_prefix / lang / extra (page id -> extra Row fields) let the same
    engine run on cached Wayback pages (source "wayback_synth"); the defaults are the SWDE build.
    extra_noise: a callable added to every recipe's noise (e.g. the modernise op, owner 10 Dec 2026);
    gold_styles: if given, golds of repaired rows must have one of these styles (modernise: {"attribute"}).
    weights["sibling"]["min"] = 0 keeps rows that have fewer siblings (sibling_n records how many)."""
    v, s, fld, split = group.vertical, group.site, group.field, group.split
    pages, values, sel = group.pages, group.values, option.selector
    ep_seed = stable_seed(global_seed, v, s, fld, "episode", k)
    order = list(option.ok_pages)
    random.Random(ep_seed).shuffle(order)
    row_pool = [p for p in order if p not in used_pages]
    donors_all = [(p, values[p]) for p in option.ok_pages]
    sib_cfg = weights["sibling"]

    refs = [(pages[p], values[p], [d for d in donors_all if d[0] != p]) for p in row_pool[:REF_PAGES]]
    if not refs:
        log.episodes["no_free_pages"] += 1
        return [], None
    recipe = case = None
    for c in case_order:
        if not allowed_ops.get(c):
            continue
        w = {**weights, "break_ops": {**weights["break_ops"], c: allowed_ops[c]}}
        recipe = make_site_recipe(c, sel, refs, stable_seed(ep_seed, c), w, extra_noise=extra_noise)
        if recipe is not None:
            case = c
            break
    if recipe is None:
        log.episodes["no_recipe"] += 1
        return [], None

    cands: list[_Cand] = []
    for pid in row_pool:
        if len(cands) >= max_rows:
            break
        log.attempted += 1
        value = values[pid]
        row_seed = stable_seed(ep_seed, pid)
        try:
            row_recipe = make_row_recipe(recipe, row_seed, value, [d for d in donors_all if d[0] != pid], weights)
            page = apply_recipe(pages[pid], value, row_recipe)
        except NotApplicable as exc:
            log.reasons[str(exc.args[0])] += 1
            continue
        seen, returned = observed_case(sel, page)
        if seen != case:
            log.reasons[f"case_is_{seen}_not_{case}"] += 1
            continue
        anchors = pick_anchor(page.html, fld, sel, value)
        snippet, kept = window_many(anchors.tree, anchors.nodes, budget)
        inside = None
        if case != "gone":
            inside = target_in_snippet(page.html, page.target, anchors.tree, kept)
            log.note_recall(split, inside, option.style, case)
            if not inside and split != "test":
                log.reasons["target_not_in_snippet_excluded"] += 1
                continue
        cands.append(_Cand(pid, value, row_seed, row_recipe, page, returned, snippet, inside))
    if not cands:
        log.episodes["no_row_pages"] += 1
        return [], None

    # ---- M4: siblings
    taken = {c.pid for c in cands}
    sib_ids = pick_siblings(pages, values, cands[0].recipe, sel, case, [p for p in order if p not in taken], sib_cfg)
    if len(sib_ids) < sib_cfg["min"]:
        log.episodes["too_few_siblings"] += 1
        return [], None
    siblings = rebuild_siblings(pages, values, cands[0].recipe, sib_ids) if sib_ids else []

    golds: dict[str, tuple[str | None, str | None]] = {}
    fracs: dict[str, float] = {}
    if case == "gone":
        absent = [values[p] not in normalise(sg.tree.root.text(deep=True)) for p, sg in zip(sib_ids, siblings)]
        frac = sum(absent) / len(absent) if absent else None
        if frac is not None and frac < sib_cfg["min_pass"]:
            log.episodes["siblings_still_show_gone_value"] += 1
            return [], None
        golds = {c.pid: (None, None) for c in cands}
    else:
        pool: dict[str, str] = {}
        for c in cands:
            for style, g in derive_selectors(c.page.tree, c.page.target, c.page.true_value):
                pool.setdefault(g, style)
        ranked = shortest_first([(st, g) for g, st in pool.items()])
        short = [(st, g) for st, g in ranked if len(g) <= GOLD_MAX_CHARS and not selector_has_hashed(g)]
        if gold_styles is not None:
            if short and not [x for x in short if x[0] in gold_styles]:
                log.episodes["no_gold_of_style_" + "_".join(sorted(gold_styles))] += 1
                return [], None
            short = [(st, g) for st, g in short if st in gold_styles]
        if not short:
            log.episodes["no_unhashed_gold_within_120" if ranked else "no_unique_selector_on_new_page"] += 1
            return [], None
        fracs = {g: gold_sibling_fraction(g, siblings) if siblings else None for _, g in short}
        passing = [(st, g) for st, g in short if fracs[g] is None or fracs[g] >= sib_cfg["min_pass"]]
        if not passing:
            log.episodes["no_gold_passes_siblings"] += 1
            return [], None

        def fits(c: _Cand, g: str) -> bool:
            if not check_parsed(g, c.page.tree, c.page.true_value, unique=True):
                return False
            return c.inside is False or check(g, c.snippet, c.page.true_value, unique=True)

        episode_gold = next(((st, g) for st, g in passing if all(fits(c, g) for c in cands)), None)
        for c in cands:
            if episode_gold is not None:
                golds[c.pid] = episode_gold
            else:   # no single gold fits every row: each row takes its own shortest passing gold
                golds[c.pid] = next(((st, g) for st, g in passing if fits(c, g)), passing[0])
        frac = statistics.mean(fracs[golds[c.pid][1]] for c in cands) if siblings else None

    rows = []
    for c in cands:
        gold_style, gold = golds[c.pid]
        change_types = [c.recipe["break"]["op"]] + [op["op"] for op in c.recipe["noise"]]
        if c.recipe.get("value_change"):
            change_types.append("value_change")
        row = Row(
            id=f"{id_prefix}-{v}-{s}-{fld}-e{k}-{c.pid}", source=source, site=s, lang=lang, field=fld,
            old_selector=sel, case_type=case, returned_value=c.returned if case != "loud" else None,
            last_known_value=c.value, true_value=c.page.true_value, html_snippet=c.snippet,
            gold_status="gone" if case == "gone" else "repaired", gold_selector=gold,
            change_types=change_types, split=split, vertical=v, page_id=c.pid, recipe=c.recipe, seed=c.seed,
            old_selector_style=option.style, gold_style=gold_style, target_in_snippet=c.inside,
            episode=f"{v}/{s}/{fld}/e{k}", sibling_ids=sib_ids, sibling_n=len(sib_ids),
            sibling_pass=(round(fracs[gold], 4) if gold and fracs[gold] is not None
                          else round(frac, 4) if frac is not None else None),
            **((extra or {}).get(c.pid, {})),
        )
        if gate.admit(row, c.page.html):
            rows.append(row)
            used_pages.add(c.pid)
    if rows:
        log.episodes["built"] += 1
        if frac is not None:
            log.sibling_pass.append(frac)
    else:
        log.episodes["all_rows_rejected_by_gate"] += 1
    return rows, case


# ------------------------------------------------------------------ rebuilding and scoring

@lru_cache(maxsize=8)
def _site_data_cached(root: str, vertical: str, site: str, fld: str) -> tuple[dict, dict]:
    from .swde import find_sites
    pages, gt = load_site(vertical, site, find_sites(root)[(vertical, site)])
    return pages, single_values(gt, fld, pages)


def _site_data(root: str | Path, row: Row) -> tuple[dict, dict]:
    """(pages, single values) of the row's site and field; cached because scoring calls it per row.
    Pages are strings and never modified, so sharing them is safe."""
    return _site_data_cached(str(root), row.vertical, row.site, row.field)


def rebuild_page(root: str | Path, row: Row) -> str:
    """Rebuild the redesigned full page of a SWDE row from (site, page_id, recipe)."""
    pages, values = _site_data(root, row)
    return apply_recipe(pages[row.page_id], values[row.page_id], row.recipe).html


def score_prediction(root: str | Path, row: Row, prediction: dict) -> dict:
    """Score ANY prediction {"status": ..., "selector": ...} against a row by the scoring rule in
    the project notes (FIRST match on the full page). Rebuilds the row's page and its siblings from the stored
    recipe and sibling ids; no pages are stored.

    Returns {"page_pass", "page_unique", "sibling_pass", "sibling_n"}. A "gone" prediction passes only
    on gone rows; a selector on a gone row fails. For gone rows sibling_pass is None.
    """
    pages, values = _site_data(root, row)
    if row.case_type == "gone" or prediction.get("status") == "gone":
        ok = row.case_type == "gone" and prediction.get("status") == "gone"
        return {"page_pass": ok, "page_unique": ok, "sibling_pass": None, "sibling_n": row.sibling_n}
    sel = prediction.get("selector") or ""
    page = apply_recipe(pages[row.page_id], values[row.page_id], row.recipe)
    siblings = rebuild_siblings(pages, values, row.recipe, row.sibling_ids)
    first = [check_parsed(sel, s.tree, s.true_value, unique=False) for s in siblings]
    return {
        "page_pass": check_parsed(sel, page.tree, page.true_value, unique=False),
        "page_unique": check_parsed(sel, page.tree, page.true_value, unique=True),
        "sibling_pass": round(sum(first) / len(first), 4) if first else None,
        "sibling_n": len(first),
    }
