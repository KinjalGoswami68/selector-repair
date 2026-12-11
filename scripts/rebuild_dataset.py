r"""Dataset release, option (b) (owner, 11 Dec 2026): publish LABELS, never page HTML; anyone rebuilds the rows.

    .venv\Scripts\python scripts\rebuild_dataset.py export            # labels -> data/release/dataset/ (gitignored)
    .venv\Scripts\python scripts\rebuild_dataset.py check --n 20      # rebuild 20 rows per source, compare bytes
    .venv\Scripts\python scripts\rebuild_dataset.py rebuild --labels <dir> --out <dir> [--fetch]

Published per row (labels file): every field our row stores EXCEPT the HTML snippet and the old selector's current
output (both are page content and are re-derived from the page), i.e.: id, split, source, site, lang, url, both
Wayback timestamps (real and wayback_synth rows), SWDE vertical + page id (synthetic rows), recipe, seed, field,
case type, old selector, last known value, true value, gold status, gold selector, and the bookkeeping fields
(change types, styles, episode, sibling ids / counts / pass rate, label rule, target_in_snippet). Plus row_sha256:
the sha256 of the full original row line, so a rebuild can be checked byte for byte.

Rebuild of one row (no model, no randomness):
  1. the full redesigned page: SWDE page + recipe + seed (drift.build.rebuild_page), or the Wayback snapshot
     https://web.archive.org/web/<new_timestamp>id_/<url> (+ the recipe for wayback_synth rows)
     (drift.adapted.FullPages; cache in data/raw/wayback, fetched only with --fetch, max 1 request/second);
  2. returned_value = the old selector's first match on that page (None if it matches nothing);
  3. html_snippet = drift.anchor.pick_anchor (field, old selector, last known value: inference-time clues only)
     + drift.prune.window_many with the 6,000-character budget used for every row;
  4. the row line is json.dumps(row, ensure_ascii=False) exactly as drift.schema.write_jsonl writes it; its sha256
     must equal row_sha256.
Sources needed: the SWDE archive (scripts/fetch_swde.py + extract_swde.py) for swde-synthetic rows, the Wayback
snapshots for wayback and wayback_synth rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from selectolax.lexbor import LexborHTMLParser  # noqa: E402

from drift.anchor import pick_anchor  # noqa: E402
from drift.console import utf8_stdout  # noqa: E402
from drift.judge import extract_parsed  # noqa: E402
from drift.prune import window_many  # noqa: E402
from drift.schema import Row  # noqa: E402

ROWS = ROOT / "data" / "rows"
OUT = ROOT / "data" / "release" / "dataset"
BUDGET = 6000
DERIVED = ("html_snippet", "returned_value")        # page content: never published, rebuilt from the page
# training rows = the rows behind train_export_v2 (the final training set), looked up in their source files
TRAIN_SOURCES = ("swde_v1", "swde_more_v1", "swde_modern_v1", "wayback_pilot_v2", "wayback_run2_collect",
                 "wayback_synth", "wayback_synth_rating_v1")
EVAL_FILES = ("val_real_v1", "val_swde_v1", "test_real_v1", "test_swde_v1")
FIELD_ORDER = [f for f in Row.__dataclass_fields__]


def sha(line: str) -> str:
    return hashlib.sha256(line.encode("utf-8")).hexdigest()


def stored_lines() -> dict[str, dict[str, str]]:
    """{published file name: {row id: original JSON line}} for train (train_export_v2 ids) and the 4 eval sets."""
    want = [json.loads(x)["id"] for x in (ROWS / "train_export_v2.jsonl").read_text(encoding="utf-8").splitlines()
            if x.strip()]
    pool: dict[str, str] = {}
    for name in TRAIN_SOURCES:
        for line in (ROWS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                rid = json.loads(line)["id"]
                if rid in pool and pool[rid] != line:
                    raise SystemExit(f"row id {rid} appears twice with different content")
                pool[rid] = line
    missing = [i for i in want if i not in pool]
    if missing:
        raise SystemExit(f"{len(missing)} training ids not found in the source files, e.g. {missing[:3]}")
    out = {"train": {i: pool[i] for i in want}}
    for name in EVAL_FILES:
        out[name] = {json.loads(x)["id"]: x for x in (ROWS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
                     if x.strip()}
    return out


def to_label(line: str) -> dict:
    d = json.loads(line)
    for k in DERIVED:
        d.pop(k)
    d["row_sha256"] = sha(line)
    return d


def full_pages(fetch: bool = False):
    from drift.adapted import FullPages
    fp = FullPages(ROOT / "data" / "raw" / "swde", ROOT / "data" / "raw" / "wayback")
    if fetch:
        from drift.net import use_system_certificates
        from drift.wayback import Wayback
        use_system_certificates()
        fp.wb = Wayback(ROOT / "data" / "raw" / "wayback", offline=False)
    return fp


def rebuild_line(label: dict, pages) -> tuple[str | None, str]:
    """-> (rebuilt row line or None, reason). Uses only the label and the page."""
    d = {k: v for k, v in label.items() if k != "row_sha256"}
    stub = Row(**{**d, "html_snippet": "", "returned_value": None})
    html = pages(stub)
    if html is None:
        return None, "page_unavailable"
    tree = LexborHTMLParser(html)
    now = extract_parsed(d["old_selector"], tree) or []
    returned = now[0] if now else None
    anchors = pick_anchor(html, d["field"], d["old_selector"], d["last_known_value"])
    snippet, _ = window_many(anchors.tree, anchors.nodes, BUDGET)
    full = {**d, "html_snippet": snippet, "returned_value": returned}
    # same keys and order as the stored line: older rows were written before later schema fields existed
    keys = [k for k in FIELD_ORDER if k in d or k in DERIVED] + [k for k in d if k not in FIELD_ORDER]
    line = json.dumps({k: full[k] for k in keys}, ensure_ascii=False)
    return line, "ok" if sha(line) == label["row_sha256"] else "differs"


def cmd_export() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, rows in stored_lines().items():
        labels = [to_label(line) for line in rows.values()]
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in labels),
                                           encoding="utf-8")
        counts[name] = dict(Counter(x["source"] for x in labels), total=len(labels))
        if any("<" in json.dumps(x.get("recipe") or {}) and "html_snippet" in x for x in labels):
            raise SystemExit("a label still carries HTML")
    print(json.dumps(counts, indent=1))
    return 0


def cmd_check(n: int) -> int:
    """Rebuild the first n rows of each (published file, source) pair from the local cache; compare bytes.
    Covers every source AND every file (train, val, test), so rows built by different scripts are all checked."""
    pages = full_pages()
    picked: dict[str, list[tuple[str, str]]] = {}
    for name, rows in stored_lines().items():
        for rid, line in rows.items():
            key = f"{name}/{json.loads(line)['source']}"
            if len(picked.setdefault(key, [])) < n:
                picked[key].append((name, line))
    bad = 0
    for src, items in sorted(picked.items()):
        res = Counter()
        for name, line in items:
            got, why = rebuild_line(to_label(line), pages)
            res[why] += 1
            if why != "ok":
                bad += 1
                if got is not None and bad <= 3:
                    a, b = json.loads(line), json.loads(got)
                    print(f"  {src} {a['id']} ({name}): differs in", [k for k in a if a[k] != b.get(k)])
        print(f"{src}: {dict(res)} of {len(items)} (files: {sorted(Counter(n for n, _ in items).items())})")
    print("ALL BYTE-IDENTICAL" if bad == 0 else f"{bad} rows did NOT rebuild identically")
    return 0 if bad == 0 else 1


def cmd_rebuild(labels_dir: Path, out_dir: Path, fetch: bool) -> int:
    pages = full_pages(fetch)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = Counter()
    for f in sorted(labels_dir.glob("*.jsonl")):
        lines, res = [], Counter()
        for x in f.read_text(encoding="utf-8").splitlines():
            if not x.strip():
                continue
            got, why = rebuild_line(json.loads(x), pages)
            res[why] += 1
            if got is not None:
                lines.append(got + "\n")
        (out_dir / f.name).write_text("".join(lines), encoding="utf-8")
        print(f"{f.name}: {dict(res)}")
        total.update(res)
    print("total:", dict(total))
    return 0 if set(total) <= {"ok"} else 1


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("export", "check", "rebuild"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--labels", type=Path, default=OUT)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "release" / "rebuilt")
    ap.add_argument("--fetch", action="store_true", help="download missing Wayback snapshots (1 request/second)")
    a = ap.parse_args()
    if a.cmd == "export":
        return cmd_export()
    if a.cmd == "check":
        return cmd_check(a.n)
    return cmd_rebuild(a.labels, a.out, a.fetch)


if __name__ == "__main__":
    raise SystemExit(main())
