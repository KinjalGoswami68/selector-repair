"""Adapt-then-gate: re-check every row that comes back from Adaption's Adaptive Data before it may train.

Owner rule (9 Dec 2026): Adaptive Data output never goes to training without passing this gate.

For each returned row:
  1. match it to OUR export row: by id; if the id is missing/unknown, by the inputs written in the prompt
     (field, old selector, last known value) - first from the template's labelled lines, else by finding
     those strings in the text BEFORE the HTML; ties are broken only by an identical snippet, else rejected;
  2. the returned prompt must still contain the field, the old selector and the last known value;
  3. pull the HTML snippet out of the returned prompt (from "<html" to the last "</html>");
  4. parse the returned completion (drift.evaluate.parse_output);
  5. gone rows pass only if the completion says gone; a "gone" completion on a repairable row fails;
  6. rebuild the FULL page from what the row stores (SWDE: site, page_id, recipe, seed; Wayback: the cached
     new snapshot; wayback_synth: the cached snapshot + the stored recipe) and run check_gold on the returned
     selector against OUR stored true value (unique on the returned snippet AND the full page), then the full
     drift.schema.validate on the rebuilt Row (strict gone check included);
  7. a CHANGED gold must not use hashed-looking names (owner rule A, drift.selectors.selector_has_hashed);
  8. owner, 9 Dec 2026: a CHANGED gold on an SWDE or wayback_synth row must also pass the sibling check
     (the M4 rule: unique match of each sibling's own value on >= SIBLING_MIN_PASS of the row's siblings,
     rebuilt from the stored sibling_ids and recipe). Rows with no stored siblings (real Wayback rows, and
     synth rows built with fewer siblings) have nothing to check.
Rejections are counted by reason code.

Mode "ours" (owner, 10 Dec 2026: train on OUR golds, never Adaption's): `gate_ours` takes Adaption's returned
PROMPT and keeps OUR completion. The prompt must still hold the three inputs, its snippet must be byte-identical
to ours (else snippet_changed), and our gold must pass the full gate on it (check_gold on that snippet and the
rebuilt page, then validate). gate_row (mode "theirs") stays for scoring Adaption's own answers.
"""

from __future__ import annotations

import csv
import io
import json
import re
import tarfile
from dataclasses import replace
from pathlib import Path
from typing import Callable

from .evaluate import parse_output
from .judge import check_gold, check_parsed
from .schema import Row, validate
from .selectors import page_is_styled, selector_has_hashed

PROMPT_COLS = ("enhanced_prompt", "adapted_prompt", "prompt", "instruction")
COMPLETION_COLS = ("enhanced_completion", "adapted_completion", "completion", "response")
ID_COLS = ("id", "row_id")
SIBLING_MIN_PASS = 0.8                 # = configs/change_weights.json sibling.min_pass (a test checks this)
SIBLING_SOURCES = ("swde-synthetic", "wayback_synth")
_LABELS = {"field": r"^Field:\s*(.+?)\s*$", "old_selector": r"^Old selector:\s*(.+?)\s*$",
           "last_known": r"^Last known value[^:]*:\s*(.+?)\s*$"}


# ------------------------------------------------------------------ reading downloaded files

def _rows_from_bytes(name: str, data: bytes) -> list[dict]:
    low = name.lower()
    if low.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:                     # not installed in this project yet
            raise SystemExit("reading .parquet needs pyarrow (pip install pyarrow), or download as jsonl/csv") from exc
        return pq.read_table(io.BytesIO(data)).to_pylist()
    text = data.decode("utf-8-sig")
    if low.endswith(".jsonl"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if low.endswith(".json"):
        obj = json.loads(text)
        if isinstance(obj, dict):
            for key in ("data", "rows", "records"):
                if isinstance(obj.get(key), list):
                    return obj[key]
            raise SystemExit(f"{name}: JSON object without a data/rows/records list")
        return obj
    if low.endswith(".csv"):
        csv.field_size_limit(1 << 30)
        return list(csv.DictReader(io.StringIO(text)))
    raise SystemExit(f"unsupported file type: {name}")


def read_table(path: str | Path) -> list[dict]:
    """csv / json / jsonl, or a .tar / .tar.gz / .tgz of such files or Parquet shards (read in memory, never
    extracted to disk, so archive paths cannot write anywhere)."""
    path = Path(path)
    low = path.name.lower()
    if low.endswith((".tar", ".tar.gz", ".tgz")):
        rows: list[dict] = []
        with tarfile.open(path) as tf:
            for m in sorted((m for m in tf.getmembers() if m.isfile()), key=lambda m: m.name):
                if m.name.lower().endswith((".parquet", ".jsonl", ".json", ".csv")):
                    rows += _rows_from_bytes(m.name, tf.extractfile(m).read())
        return rows
    return _rows_from_bytes(path.name, path.read_bytes())


def pick_col(columns, wanted: tuple[str, ...], given: str | None) -> str | None:
    if given:
        return given if given in columns else None
    return next((c for c in wanted if c in columns), None)


# ------------------------------------------------------------------ prompt parsing

def extract_snippet(prompt: str) -> str | None:
    start = prompt.find("<html")
    end = prompt.rfind("</html>")
    if start < 0 or end < start:
        return None
    return prompt[start:end + len("</html>")]


def header_text(prompt: str) -> str:
    """The prompt text before the HTML (where field / old selector / last known value are written)."""
    i = prompt.find("<html")
    return prompt if i < 0 else prompt[:i]


def labelled_inputs(prompt: str) -> tuple[str, str, str] | None:
    """(field, old selector, last known value as written) from the template's labelled lines, if all present."""
    head = header_text(prompt)
    got = {}
    for k, pat in _LABELS.items():
        m = re.search(pat, head, re.MULTILINE)
        if not m:
            return None
        got[k] = m.group(1)
    return got["field"], got["old_selector"], got["last_known"]


def _lk_forms(value: str) -> tuple[str, ...]:
    return (json.dumps(value, ensure_ascii=False), value)


def has_inputs(prompt: str, row: Row) -> bool:
    head = header_text(prompt)
    return row.field in head and row.old_selector in head and any(f in head for f in _lk_forms(row.last_known_value))


class Matcher:
    def __init__(self, rows: list[Row]):
        self.by_id = {r.id: r for r in rows}
        self.by_key: dict[tuple, list[Row]] = {}
        for r in rows:
            for lk in _lk_forms(r.last_known_value):
                self.by_key.setdefault((r.field, r.old_selector, lk), []).append(r)
        self.rows = rows

    def match(self, rid, prompt: str) -> tuple[Row | None, str]:
        """-> (row, how) with how in id | labels | search, or (None, reason)."""
        if rid not in (None, "") and str(rid) in self.by_id:
            return self.by_id[str(rid)], "id"
        lab = labelled_inputs(prompt)
        cands = list({id(r): r for r in self.by_key.get(lab, [])}.values()) if lab else []
        how = "labels"
        if not cands:
            cands = [r for r in self.rows if has_inputs(prompt, r)]
            how = "search"
        if not cands:
            return None, "no_match" if rid in (None, "") else "unknown_id_and_no_match"
        if len(cands) > 1:
            snip = extract_snippet(prompt)
            same = [r for r in cands if r.html_snippet == snip]
            if len(same) != 1:
                return None, "ambiguous_match"
            cands = same
        return cands[0], how


# ------------------------------------------------------------------ full pages

class FullPages:
    """Full redesigned page (and the redesigned siblings) for any of our rows, rebuilt from what the row stores."""

    def __init__(self, swde_root: str | Path, wayback_cache: str | Path, synth_labels: list[str | Path] = ()):
        from .wayback import Wayback
        self.swde_root = swde_root
        self.wb = Wayback(wayback_cache, offline=True)
        self.synth_labels = synth_labels
        self._synth_index = None

    def __call__(self, row: Row) -> str | None:
        from .build import rebuild_page
        from .changes import apply_recipe
        if row.source == "swde-synthetic":
            return rebuild_page(self.swde_root, row)
        status, html, _ = self.wb.snapshot(row.new_timestamp, row.url)
        if status != 200 or not html:
            return None
        if row.source == "wayback_synth":
            return apply_recipe(html, row.last_known_value, row.recipe).html
        return html

    def _synth(self) -> dict:
        """(domain, field, page id) -> (url, new_timestamp, value), page ids as scripts/synth_wayback.py makes them."""
        if self._synth_index is None:
            import hashlib
            self._synth_index = {}
            for path in self.synth_labels:
                if not Path(path).exists():          # e.g. wayback_rating_labels.jsonl before it is built
                    continue
                for line in Path(path).read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    lab = json.loads(line)
                    if lab.get("role") != "modern_train":
                        continue
                    pid = hashlib.sha1(f"{lab['url']}|{lab['new_timestamp']}".encode()).hexdigest()[:10]
                    self._synth_index.setdefault((lab["domain"], lab["field"], pid),
                                                 (lab["url"], lab["new_timestamp"], lab["new_text"]))
        return self._synth_index

    def siblings(self, row: Row) -> list | None:
        """The row's siblings with its recipe applied (drift.build.rebuild_siblings), or None if any is missing."""
        from .build import _site_data, normalise, rebuild_siblings
        if not row.sibling_ids:
            return []
        if row.source == "swde-synthetic":
            pages, values = _site_data(self.swde_root, row)
        elif row.source == "wayback_synth":
            pages, values = {}, {}
            for pid in row.sibling_ids:
                hit = self._synth().get((row.site, row.field, pid))
                if hit is None:
                    return None
                status, html, _ = self.wb.snapshot(hit[1], hit[0])
                if status != 200 or not html:
                    return None
                pages[pid], values[pid] = html, normalise(hit[2])
        else:
            return None
        if any(p not in pages or p not in values for p in row.sibling_ids):
            return None
        return rebuild_siblings(pages, values, row.recipe, row.sibling_ids)


def sibling_fraction(selector: str, siblings: list) -> float:
    """Share of siblings where the selector extracts that page's OWN value (unique match, the gold rule)."""
    return sum(check_parsed(selector, s.tree, s.true_value, unique=True) for s in siblings) / len(siblings)


# ------------------------------------------------------------------ the gate

def gate_row(row: Row, prompt: str, completion: str, full_page: Callable[[Row], str | None],
             siblings: Callable[[Row], list | None] | None = None) -> tuple[Row | None, str]:
    """-> (row rebuilt with the returned snippet and answer, "ok") or (None, reason code).
    `siblings(row)` gives the redesigned siblings (FullPages.siblings); needed only for a changed gold."""
    if not has_inputs(prompt, row):
        return None, "prompt_lost_inputs"
    snippet = extract_snippet(prompt)
    if snippet is None:
        return None, "snippet_not_found"
    pred, why = parse_output(completion)
    if pred is None:
        return None, f"bad_completion:{why}"
    if row.case_type == "gone":
        if pred["status"] != "gone":
            return None, "selector_on_gone_row"
        new = replace(row, html_snippet=snippet, gold_status="gone", gold_selector=None)
    else:
        if pred["status"] == "gone":
            return None, "gone_on_repairable_row"
        page = full_page(row)
        if page is None:
            return None, "full_page_unavailable"
        sel = pred["selector"]
        try:
            ok = check_gold(sel, snippet, page, row.true_value)
        except Exception:                               # invalid CSS
            return None, "selector_invalid_css"
        if not ok:
            return None, "check_gold_failed"
        new = replace(row, html_snippet=snippet, gold_status="repaired", gold_selector=sel)
        if sel != row.gold_selector and selector_has_hashed(sel, page_is_styled(page)):
            return None, "gold_uses_hashed_name"            # owner rule A: golds never use hashed names
        if sel != row.gold_selector and row.source in SIBLING_SOURCES and row.sibling_ids:
            sibs = siblings(row) if siblings else None
            if not sibs:
                return None, "siblings_unavailable"
            frac = sibling_fraction(sel, sibs)
            if frac < SIBLING_MIN_PASS:
                return None, "sibling_check_failed"
            new = replace(new, sibling_pass=round(frac, 4))
        errs = validate(new, page)
        if errs:
            return None, "validate:" + ",".join(errs)
        return new, "ok"
    page = full_page(row)
    errs = validate(new, page)
    if errs:
        return None, "validate:" + ",".join(errs)
    return new, "ok"


def gate_ours(row: Row, prompt: str, full_page: Callable[[Row], str | None]) -> tuple[Row | None, str]:
    """Mode "ours": Adaption's returned prompt + OUR completion -> (row, "ok") or (None, reason code)."""
    from .prompt import to_completion
    if not has_inputs(prompt, row):
        return None, "prompt_lost_inputs"
    snippet = extract_snippet(prompt)
    if snippet is None:
        return None, "snippet_not_found"
    if snippet != row.html_snippet:
        return None, "snippet_changed"
    return gate_row(row, prompt, to_completion(row), full_page)
