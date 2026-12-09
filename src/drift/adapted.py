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
     drift.schema.validate on the rebuilt Row (strict gone check included).
Rejections are counted by reason code.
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
from .judge import check_gold
from .schema import Row, validate

PROMPT_COLS = ("enhanced_prompt", "adapted_prompt", "prompt", "instruction")
COMPLETION_COLS = ("enhanced_completion", "adapted_completion", "completion", "response")
ID_COLS = ("id", "row_id")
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
    """Full redesigned page for any of our rows, rebuilt from what the row stores."""

    def __init__(self, swde_root: str | Path, wayback_cache: str | Path):
        from .wayback import Wayback
        self.swde_root = swde_root
        self.wb = Wayback(wayback_cache, offline=True)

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


# ------------------------------------------------------------------ the gate

def gate_row(row: Row, prompt: str, completion: str, full_page: Callable[[Row], str | None]) -> tuple[Row | None, str]:
    """-> (row rebuilt with the returned snippet and answer, "ok") or (None, reason code)."""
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
        errs = validate(new, page)
        if errs:
            return None, "validate:" + ",".join(errs)
        return new, "ok"
    page = full_page(row)
    errs = validate(new, page)
    if errs:
        return None, "validate:" + ",".join(errs)
    return new, "ok"
