"""The dataset row format, JSONL input/output, and validation against the judge.

JSONL = "JSON Lines": a text file with one JSON object per line. Easy to append to and to stream.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Iterable, Iterator

from selectolax.lexbor import LexborHTMLParser

from .judge import check, normalise

CASE_TYPES = ("loud", "silent", "gone")
GOLD_STATUSES = ("repaired", "gone")
SPLITS = ("train", "val", "test")


@dataclass
class Row:
    id: str
    source: str              # "swde-synthetic", "wayback" (real redesign) or "wayback_synth"
    site: str                # website domain; the train/test split is done on this
    lang: str                # language code, e.g. "en", "hi"
    field: str               # e.g. "price", "title"
    old_selector: str        # the selector that worked before the redesign
    case_type: str           # loud | silent | gone
    returned_value: str | None   # what old_selector returns on the new page (None = matches nothing)
    last_known_value: str    # value from BEFORE the redesign; the model sees this
    true_value: str | None   # value on the NEW page; the judge uses this, the model never sees it
    html_snippet: str        # pruned HTML of the redesigned page
    gold_status: str         # repaired | gone
    gold_selector: str | None
    change_types: list[str] = field(default_factory=list)
    split: str = "train"
    # M3: provenance, so every SWDE row can be rebuilt (rebuild rule in the project notes)
    vertical: str | None = None
    page_id: str | None = None
    recipe: dict | None = None           # the full concrete recipe (drift.changes)
    seed: int | None = None              # row seed the recipe's per-page parts came from
    old_selector_style: str | None = None    # id | attribute | class | path
    gold_style: str | None = None
    # False only in TEST rows whose true target fell outside the snippet (scored as a failure for every
    # method). None for gone rows, where there is no target.
    target_in_snippet: bool | None = None
    # M4: episodes and the sibling check
    episode: str | None = None           # rows of one episode share old selector, recipe and (if possible) gold
    sibling_ids: list[str] = field(default_factory=list)   # other pages of the site the recipe was applied to
    sibling_n: int | None = None         # how many siblings were checked
    sibling_pass: float | None = None    # repaired: share where gold extracts that page's value;
                                         # gone: share where the value is absent too
    # M5: real redesigns from the Wayback Machine, so anyone can refetch both snapshots
    url: str | None = None
    old_timestamp: str | None = None     # Wayback timestamp YYYYMMDDhhmmss of the old snapshot
    new_timestamp: str | None = None
    # M5 run 2: how the target was found from structured data (wayback rows): "unique" (the only matching
    # element), "h1" (several matches, exactly one is or is inside the h1), "itemprop" (number with its own
    # itemprop). If old and new pages used different rules: "h1" wins, then "itemprop".
    label_rule: str | None = None


GOLD_MAX_CHARS = 120


def _text_contains(html: str, value: str | None) -> bool:
    return bool(value) and normalise(value) in normalise(LexborHTMLParser(html).text(deep=True))


def validate(row: Row, full_html: str | None = None) -> list[str]:
    """Return a list of short rejection codes. An empty list means the row is valid.

    Codes are fixed strings (not sentences) so the Gate below can count them.
    With full_html (the whole redesigned page), the stricter checks run too:
      repaired rows: the gold selector must pass check_gold (unique + correct on snippet AND full page);
      gone rows:     the values must be absent from the full page as well as the snippet.
    Without full_html only the snippet is checked; that is what write_jsonl can do on its own.
    """
    errors: list[str] = []
    if row.case_type not in CASE_TYPES:
        errors.append("bad_case_type")
    if row.gold_status not in GOLD_STATUSES:
        errors.append("bad_gold_status")
    if row.split not in SPLITS:
        errors.append("bad_split")

    if row.gold_status == "repaired":
        if row.case_type == "gone":
            errors.append("gone_case_but_repaired")
        if not row.gold_selector:
            errors.append("repaired_without_selector")
        elif len(row.gold_selector) > GOLD_MAX_CHARS:
            errors.append("gold_too_long")
        elif not row.true_value:
            errors.append("repaired_without_true_value")
        else:
            if row.target_in_snippet is False:
                if row.split != "test":
                    errors.append("target_missing_outside_test")
            elif not check(row.gold_selector, row.html_snippet, row.true_value, unique=True):
                errors.append("gold_fails_snippet")
            if full_html is not None and not check(row.gold_selector, full_html, row.true_value, unique=True):
                errors.append("gold_fails_full_page")

    if row.gold_status == "gone":
        if row.gold_selector is not None:
            errors.append("gone_with_selector")
        if row.case_type != "gone":
            errors.append("gone_status_but_not_gone_case")
        # Strict on purpose: if either value is still anywhere in the text, the field may not be gone.
        if _text_contains(row.html_snippet, row.true_value):
            errors.append("gone_true_value_in_snippet")
        if _text_contains(row.html_snippet, row.last_known_value):
            errors.append("gone_last_known_in_snippet")
        if full_html is not None and (
            _text_contains(full_html, row.true_value) or _text_contains(full_html, row.last_known_value)
        ):
            errors.append("gone_value_in_full_page")

    if row.case_type == "silent":
        if not row.returned_value:
            errors.append("silent_without_returned_value")
        elif row.true_value and normalise(row.returned_value) == normalise(row.true_value):
            errors.append("silent_but_returns_correct_value")
    if row.case_type == "loud" and row.returned_value is not None:
        errors.append("loud_with_returned_value")
    return errors


def is_valid(row: Row, full_html: str | None = None) -> bool:
    return not validate(row, full_html)


class Gate:
    """The checkpoint every generated row passes through before saving, with yield bookkeeping.

    The full page is REQUIRED here, so rows that pass the Gate satisfy the full gold rule.
    gate.admit(row, full_html) -> True/False; gate.summary() -> counts for reporting yield.
    """

    def __init__(self) -> None:
        self.seen = 0
        self.accepted = 0
        self.rejections: Counter[str] = Counter()  # reason code -> how many rows had it
        self.rejected_rows = 0

    def admit(self, row: Row, full_html: str) -> bool:
        self.seen += 1
        problems = validate(row, full_html)
        if problems:
            self.rejected_rows += 1
            self.rejections.update(problems)  # one row can have several reasons
            return False
        self.accepted += 1
        return True

    def summary(self) -> dict:
        return {
            "seen": self.seen,
            "accepted": self.accepted,
            "rejected_rows": self.rejected_rows,
            "yield": round(self.accepted / self.seen, 4) if self.seen else 0.0,
            "rejections_by_reason": dict(self.rejections.most_common()),
        }


def write_jsonl(rows: Iterable[Row], path: str | Path, append: bool = False) -> int:
    """Write rows to a JSONL file. Refuses to write any invalid row. Returns the number written."""
    rows = list(rows)
    for row in rows:
        problems = validate(row)
        if problems:
            raise ValueError(f"row {row.id} is invalid: {problems}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if append else "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
    return len(rows)


def read_jsonl(path: str | Path) -> Iterator[Row]:
    names = {f.name for f in fields(Row)}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                unknown = set(data) - names
                if unknown:
                    raise ValueError(f"unknown fields in row: {sorted(unknown)}")
                yield Row(**data)
