"""Loader for SWDE (Structured Web Data Extraction, Hao et al., SIGIR 2011).

Layout on disk (checked against the woailaosang/swde GitHub mirror on 3 Dec 2026):
    <root>/<vertical>/<vertical>-<site>(<page count>)/0000.htm
    <root>/groundtruth/<vertical>/<vertical>-<site>-<field>.txt
The loader finds these by NAME PATTERN anywhere under <root>, so an extra wrapper folder from
unpacking does not break it.

SWDE quirks handled here:
  - Files start with a UTF-8 BOM (3 invisible bytes EF BB BF).
  - Each page starts with an added header line, <base href="original URL"/>, before the real HTML.
  - Ground-truth files: line 1 = vertical TAB site TAB field, line 2 = statistics,
    then one line per page: page_id TAB count TAB value1 TAB value2 ...  ("<NULL>" = no value).
"""

from __future__ import annotations

import html as html_lib
import os
import re
from pathlib import Path
from typing import Iterator, NamedTuple

from selectolax.lexbor import LexborHTMLParser

from .judge import normalise

PAGE_DIR_RE = re.compile(r"^(?P<vertical>[a-z]+)-(?P<site>[a-z0-9]+)\((?P<count>\d+)\)$")
GT_FILE_RE = re.compile(r"^(?P<vertical>[a-z]+)-(?P<site>[a-z0-9]+)-(?P<field>[a-z0-9_]+)\.txt$")
BASE_HEADER_RE = re.compile(r'^\s*<base\s+href="(?P<url>[^"]*)"\s*/?>', re.IGNORECASE)
BOM = b"\xef\xbb\xbf"
NULL = "<NULL>"


class SwdePage(NamedTuple):
    vertical: str
    site: str
    page_id: str
    html: str
    fields: dict[str, list[str]]   # field name -> ground-truth values ([] if the page has none)


def decode(raw: bytes) -> tuple[str, str]:
    """Bytes -> (text, encoding used). SWDE says UTF-8; if a file breaks that, fall back to cp1252
    (the usual Windows encoding of that era) and say so, so the stats can count such files."""
    if raw.startswith(BOM):
        raw = raw[len(BOM):]
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace"), "cp1252"


def split_header(text: str) -> tuple[str | None, str]:
    """Remove SWDE's added <base href="..."/> first line. Returns (url or None, html)."""
    m = BASE_HEADER_RE.match(text)
    if not m:
        return None, text
    return m.group("url"), text[m.end():].lstrip()


def read_page(path: str | Path) -> tuple[str | None, str, str]:
    """Read one .htm file -> (source url, html without the header, encoding used)."""
    text, encoding = decode(Path(path).read_bytes())
    url, html = split_header(text)
    return url, html, encoding


def read_groundtruth(path: str | Path) -> tuple[str, str, str, dict[str, list[str]]]:
    """Read one ground-truth .txt -> (vertical, site, field, {page_id: [values]})."""
    text, _ = decode(Path(path).read_bytes())
    lines = text.splitlines()
    header = lines[0].split("\t") if lines else []
    if len(header) != 3:
        raise ValueError(f"{path}: first line should be vertical<TAB>site<TAB>field, got {lines[:1]!r}")
    vertical, site, field = (h.strip() for h in header)
    values: dict[str, list[str]] = {}
    for line in lines[2:]:                 # lines[1] is the statistics line
        if not line.strip():
            continue
        parts = line.split("\t")
        page_id = parts[0].strip()
        vals = [v.strip() for v in parts[2:]]
        values[page_id] = [v for v in vals if v and v != NULL]
    return vertical, site, field, values


def find_sites(root: str | Path) -> dict[tuple[str, str], dict]:
    """Map (vertical, site) -> {"pages_dir": Path | None, "groundtruth": {field: Path}}.

    Walks the tree once but does not descend into page folders (they hold ~124k files).
    """
    sites: dict[tuple[str, str], dict] = {}

    def entry(v: str, s: str) -> dict:
        return sites.setdefault((v, s), {"pages_dir": None, "groundtruth": {}})

    for dirpath, dirnames, filenames in os.walk(root):
        keep = []
        for d in dirnames:
            m = PAGE_DIR_RE.match(d)
            if m:
                e = entry(m["vertical"], m["site"])
                if e["pages_dir"] is not None:
                    raise ValueError(f"two page folders for {m['vertical']}-{m['site']}")
                e["pages_dir"] = Path(dirpath, d)
            else:
                keep.append(d)
        dirnames[:] = keep   # do not walk into page folders
        for f in filenames:
            m = GT_FILE_RE.match(f)
            if m:
                gt = entry(m["vertical"], m["site"])["groundtruth"]
                if m["field"] in gt:
                    raise ValueError(f"duplicate ground-truth file for {f}")
                gt[m["field"]] = Path(dirpath, f)
    return sites


def iter_pages(
    root: str | Path,
    verticals: set[str] | None = None,
    sites: set[str] | None = None,
    max_pages_per_site: int | None = None,
) -> Iterator[SwdePage]:
    """Yield SwdePage(vertical, site, page_id, html, {field: [values]}) for every page under root.

    Sites are visited in sorted order, pages in file-name order, so runs are reproducible.
    `sites` filters on the short site name (e.g. "amazon"); `verticals` on e.g. "camera".
    """
    for (vertical, site), info in sorted(find_sites(root).items()):
        if verticals and vertical not in verticals:
            continue
        if sites and site not in sites:
            continue
        if info["pages_dir"] is None:
            continue   # ground truth without pages; swde_stats reports these
        yield from iter_site(vertical, site, info, max_pages_per_site)


def clean_value(value: str) -> str:
    """Decode HTML codes left in SWDE ground truth (e.g. "Tom &amp; Jerry" -> "Tom & Jerry").
    The judge compares against parsed page text, where the parser has already decoded them."""
    return html_lib.unescape(value).strip()


def load_groundtruth(vertical: str, site: str, info: dict) -> tuple[dict[str, dict[str, list[str]]], dict]:
    """Read every ground-truth file of a site, with values decoded by clean_value.

    Returns (gt, decoding) where gt = {field: {page_id: [values]}} and
    decoding = {field: {"values_total": n, "values_decoded": m}}; m counts values that clean_value changed.
    """
    gt, decoding = {}, {}
    for field, path in sorted(info["groundtruth"].items()):
        v, s, f, values = read_groundtruth(path)
        if (v, s, f) != (vertical, site, field):
            raise ValueError(f"{path}: header says {v}/{s}/{f}, file name says {vertical}/{site}/{field}")
        total = changed = 0
        cleaned: dict[str, list[str]] = {}
        for page_id, vals in values.items():
            out = []
            for val in vals:
                c = clean_value(val)
                total += 1
                changed += c != val
                if c:
                    out.append(c)
            cleaned[page_id] = out
        gt[field] = cleaned
        decoding[field] = {"values_total": total, "values_decoded": changed}
    return gt, decoding


def iter_site(vertical: str, site: str, info: dict, max_pages: int | None = None) -> Iterator[SwdePage]:
    """Pages of one site. Values are decoded; multi-value fields are passed through as lists
    (callers decide; swde_stats skips them, per the owner's rule)."""
    gt, _ = load_groundtruth(vertical, site, info)
    pages = sorted(info["pages_dir"].glob("*.htm"))
    if max_pages is not None:
        pages = pages[:max_pages]
    for path in pages:
        page_id = path.stem
        _, html, _ = read_page(path)
        yield SwdePage(vertical, site, page_id, html, {f: vals.get(page_id, []) for f, vals in gt.items()})


# ---------------------------------------------------------------------------------------------
# Yield statistics: how often can a ground-truth value be pinned to exactly one element?
# ---------------------------------------------------------------------------------------------

def text_match_counts(html: str, values: list[str]) -> dict[str, tuple[int, int]]:
    """For each value -> (literal, innermost) number of elements whose normalised text equals it.

    literal  : every element counts, so <div><span>$5</span></div> gives 2 (div and span).
    innermost: only elements with no child element of the same text, so the example gives 1.
    A selector can always aim at the innermost one, so innermost is the realistic measure.
    """
    targets = {normalise(v): [0, 0] for v in values if normalise(v)}
    if targets:
        tree = LexborHTMLParser(html)
        for node in tree.root.traverse():
            if node.tag.startswith("-"):
                continue
            text = normalise(node.text(deep=True))
            if text in targets:
                targets[text][0] += 1
                # If no direct child has the same text, no deeper element can either
                # (a child's text is part of its parent's text).
                if not any(
                    normalise(c.text(deep=True)) == text for c in node.iter() if not c.tag.startswith("-")
                ):
                    targets[text][1] += 1
    return {v: tuple(targets.get(normalise(v), (0, 0))) for v in values}


def site_stats(vertical: str, site: str, info: dict, max_pages: int | None = None) -> dict:
    """Per-site page count, encodings, header presence, and per-field yield. Picklable for multiprocessing.

    For each field:
      pages_with_value     : pages with at least one ground-truth value
      multi_value_skipped  : of those, pages with MORE than one value; skipped (owner's rule)
      pages_used           : pages with exactly one value; the denominator below
      present              : the value is the full text of at least one element
      unique_innermost     : the value is the full text of exactly ONE innermost element  (OFFICIAL yield)
      unique_literal       : the value is the full text of exactly ONE element of any kind (reported alongside)
      values_total / values_decoded : ground-truth values, and how many HTML-code decoding changed
    """
    gt, decoding = load_groundtruth(vertical, site, info)
    pages = sorted(info["pages_dir"].glob("*.htm")) if info["pages_dir"] else []
    if max_pages is not None:
        pages = pages[:max_pages]

    encodings: dict[str, int] = {}
    no_header = 0
    keys = ("pages_with_value", "multi_value_skipped", "pages_used", "present", "unique_innermost", "unique_literal")
    fields = {f: dict.fromkeys(keys, 0) | decoding[f] for f in gt}
    for path in pages:
        url, html, enc = read_page(path)
        encodings[enc] = encodings.get(enc, 0) + 1
        no_header += url is None
        page_values = {f: vals.get(path.stem, []) for f, vals in gt.items()}
        single = {f: vals[0] for f, vals in page_values.items() if len(vals) == 1}
        counts = text_match_counts(html, list(single.values()))
        for f, vals in page_values.items():
            if not vals:
                continue
            c = fields[f]
            c["pages_with_value"] += 1
            if len(vals) > 1:
                c["multi_value_skipped"] += 1
                continue
            literal, innermost = counts[vals[0]]
            c["pages_used"] += 1
            c["present"] += innermost >= 1
            c["unique_innermost"] += innermost == 1
            c["unique_literal"] += literal == 1
    for c in fields.values():
        n = c["pages_used"]
        c["yield_innermost"] = round(c["unique_innermost"] / n, 4) if n else 0.0
        c["yield_literal"] = round(c["unique_literal"] / n, 4) if n else 0.0
    return {
        "vertical": vertical,
        "site": site,
        "pages": len(pages),
        "encodings": encodings,
        "pages_without_header": no_header,
        "missing_pages_dir": info["pages_dir"] is None,
        "fields": fields,
    }
