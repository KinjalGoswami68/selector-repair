"""The dataset row format, JSONL input/output, and validation against the judge.

JSONL = "JSON Lines": a text file with one JSON object per line. Easy to append to and to stream.
"""

from __future__ import annotations

import json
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
    source: str              # "swde-synthetic" or "wayback"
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


def validate(row: Row) -> list[str]:
    """Return a list of problems. An empty list means the row is valid and may be saved."""
    errors: list[str] = []
    if row.case_type not in CASE_TYPES:
        errors.append(f"bad case_type {row.case_type!r}")
    if row.gold_status not in GOLD_STATUSES:
        errors.append(f"bad gold_status {row.gold_status!r}")
    if row.split not in SPLITS:
        errors.append(f"bad split {row.split!r}")

    if row.gold_status == "repaired":
        if not row.gold_selector:
            errors.append("repaired row has no gold_selector")
        elif not row.true_value:
            errors.append("repaired row has no true_value")
        elif not check(row.gold_selector, row.html_snippet, row.true_value, unique=True):
            errors.append("gold_selector fails the judge on html_snippet")
        if row.case_type == "gone":
            errors.append("case_type gone but gold_status repaired")

    if row.gold_status == "gone":
        if row.gold_selector is not None:
            errors.append("gone row must have gold_selector = None")
        if row.case_type != "gone":
            errors.append("gold_status gone but case_type is not gone")
        # The field must really be gone: neither the old nor the true value may appear in the page text.
        page_text = normalise(LexborHTMLParser(row.html_snippet).text(deep=True))
        for label, value in (("true_value", row.true_value), ("last_known_value", row.last_known_value)):
            if value and normalise(value) in page_text:
                errors.append(f"gone row but {label} still appears in html_snippet")

    if row.case_type == "silent":
        if not row.returned_value:
            errors.append("silent row must have a non-empty returned_value")
        elif row.true_value and normalise(row.returned_value) == normalise(row.true_value):
            errors.append("silent row returns the correct value, so it is not broken")
    if row.case_type == "loud" and row.returned_value is not None:
        errors.append("loud row must have returned_value = None")
    return errors


def is_valid(row: Row) -> bool:
    return not validate(row)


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
