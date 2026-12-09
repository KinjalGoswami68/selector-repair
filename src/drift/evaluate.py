"""M6 evaluation: parse raw model text, score it with the scoring rule, aggregate the metrics.

Scoring rule (the project notes): FIRST match on the FULL redesigned page; page_unique is reported separately.
  SWDE rows    -> drift.build.score_prediction (rebuilds the page and its siblings from the stored recipe).
  Wayback rows -> the cached NEW snapshot (data/raw/wayback, read offline); real rows have no siblings.
A "gone" prediction is right only on gone rows; a selector on a gone row is a FALSE REPAIR.
Unparseable output counts as a failure (status "invalid").
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from selectolax.lexbor import LexborHTMLParser

from .build import score_prediction
from .judge import check_parsed
from .schema import Row

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)


def parse_output(text: str | None) -> tuple[dict | None, str]:
    """Raw model text -> ({"status", "selector"}, "ok") or (None, reason). Code fences are allowed; the first
    JSON object in the text is used. A repaired answer needs a non-empty string selector."""
    if not text or not text.strip():
        return None, "empty"
    t = text.strip()
    m = _FENCE.search(t)
    if m:
        t = m.group(1).strip()
    start = t.find("{")
    if start < 0:
        return None, "no_json_object"
    try:
        obj, _ = json.JSONDecoder().raw_decode(t[start:])
    except ValueError:
        return None, "bad_json"
    if not isinstance(obj, dict):
        return None, "not_an_object"
    status = obj.get("status")
    if status == "gone":
        return {"status": "gone", "selector": None}, "ok"
    if status == "repaired":
        sel = obj.get("selector")
        if isinstance(sel, str) and sel.strip():
            return {"status": "repaired", "selector": sel.strip()}, "ok"
        return None, "repaired_without_selector"
    return None, "bad_status"


class Scorer:
    """Scores predictions; keeps parsed Wayback pages in memory (one parse per row)."""

    def __init__(self, swde_root: str | Path, wayback_cache: str | Path):
        from .wayback import Wayback
        self.swde_root = swde_root
        self.wb = Wayback(wayback_cache, offline=True)
        self._trees: dict[str, LexborHTMLParser] = {}

    def page_tree(self, row: Row) -> LexborHTMLParser:
        if row.id not in self._trees:
            status, html, _ = self.wb.snapshot(row.new_timestamp, row.url)
            if status != 200 or not html:
                raise RuntimeError(f"page of {row.id} is not in the Wayback cache")
            self._trees[row.id] = LexborHTMLParser(html)
        return self._trees[row.id]

    def score(self, row: Row, pred: dict | None) -> dict:
        if pred is None:
            return {"page_pass": False, "page_unique": False, "sibling_pass": None, "sibling_n": row.sibling_n}
        if row.source.startswith("swde"):
            return score_prediction(self.swde_root, row, pred)
        if row.case_type == "gone" or pred["status"] == "gone":
            ok = row.case_type == "gone" and pred["status"] == "gone"
            return {"page_pass": ok, "page_unique": ok, "sibling_pass": None, "sibling_n": None}
        tree = self.page_tree(row)
        return {"page_pass": check_parsed(pred["selector"], tree, row.true_value, unique=False),
                "page_unique": check_parsed(pred["selector"], tree, row.true_value, unique=True),
                "sibling_pass": None, "sibling_n": None}


def value_changed(row: Row) -> str:
    if row.case_type == "gone":
        return "gone_row"
    return "yes" if row.true_value != row.last_known_value else "no"


def _rate(xs: list[bool]) -> dict:
    return {"n": len(xs), "pass": sum(xs), "acc": round(sum(xs) / len(xs), 4) if xs else None}


def aggregate(results: list[dict]) -> dict:
    """results: one dict per row with keys id, case_type, source, lang, field, value_changed, status (parse
    result: repaired / gone / invalid / missing), page_pass, page_unique, sibling_pass."""
    out: dict = {"overall": _rate([r["page_pass"] for r in results])}
    for key in ("case_type", "source", "lang", "field", "value_changed"):
        groups = defaultdict(list)
        for r in results:
            groups[r[key]].append(r["page_pass"])
        out[f"by_{key}"] = {k: _rate(v) for k, v in sorted(groups.items())}
    n = len(results)
    out["unique_match_rate"] = round(sum(r["page_unique"] for r in results) / n, 4) if n else None
    out["invalid_output_rate"] = round(sum(r["status"] in ("invalid", "missing") for r in results) / n, 4) if n else None
    gone = [r for r in results if r["case_type"] == "gone"]
    out["gone_rows"] = len(gone)
    out["false_repair_rate_on_gone"] = (round(sum(r["status"] == "repaired" for r in gone) / len(gone), 4)
                                        if gone else None)
    swde = [r for r in results if r["source"].startswith("swde") and r["case_type"] != "gone"]
    if swde:   # mean sibling pass over non-gone SWDE rows; no / wrong-kind answer counts as 0
        out["swde_sibling_pass_mean"] = round(statistics.mean(r["sibling_pass"] or 0.0 for r in swde), 4)
    out["status_counts"] = dict(sorted(Counter(r["status"] for r in results).items()))
    return out


def to_markdown(name: str, test_name: str, agg: dict) -> str:
    def table(title: str, d: dict) -> list[str]:
        lines = [f"\n**{title}**\n", "| group | n | pass | accuracy |", "|---|---|---|---|"]
        lines += [f"| {k} | {v['n']} | {v['pass']} | {v['acc']} |" for k, v in d.items()]
        return lines
    o = agg["overall"]
    md = [f"## {name} on {test_name}\n",
          f"- overall accuracy: **{o['acc']}** ({o['pass']}/{o['n']})",
          f"- unique-match rate: {agg['unique_match_rate']}",
          f"- invalid-output rate: {agg['invalid_output_rate']}",
          f"- false-repair rate on gone rows: {agg['false_repair_rate_on_gone']} (gone rows: {agg['gone_rows']})"]
    if "swde_sibling_pass_mean" in agg:
        md.append(f"- SWDE sibling pass (mean over non-gone rows, failures = 0): {agg['swde_sibling_pass_mean']}")
    md.append(f"- output status counts: {agg['status_counts']}")
    for key, title in (("by_case_type", "By case type"), ("by_source", "By source"), ("by_lang", "By language"),
                       ("by_field", "By field"), ("by_value_changed", "By value changed")):
        md += table(title, agg[key])
    return "\n".join(md) + "\n"
