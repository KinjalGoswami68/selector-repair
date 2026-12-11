"""Dataset release option (b): labels carry no page content, and rows rebuild byte for byte from the page.
The rebuild test needs the local SWDE extract + Wayback cache (gitignored); it is skipped without them.
The full check (20 rows per file and source) is `scripts/rebuild_dataset.py check --n 20`."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import rebuild_dataset as rd  # noqa: E402


def test_label_strips_page_content_and_keeps_a_hash():
    line = json.dumps({"id": "x", "source": "wayback", "returned_value": "page text", "true_value": "v",
                       "html_snippet": "<div>page</div>", "url": "https://example.com/a"}, ensure_ascii=False)
    lab = rd.to_label(line)
    assert "html_snippet" not in lab and "returned_value" not in lab
    assert lab["true_value"] == "v" and lab["url"] == "https://example.com/a"
    assert lab["row_sha256"] == rd.sha(line)


def test_rebuild_uses_only_label_and_page():
    import inspect
    src = inspect.getsource(rd.rebuild_line)
    assert "pick_anchor(html, d[\"field\"], d[\"old_selector\"], d[\"last_known_value\"])" in src
    assert "true_value" not in src.split("pick_anchor")[1].split("\n")[0]


HAVE_DATA = (ROOT / "data" / "raw" / "swde").exists() and (ROOT / "data" / "raw" / "wayback").exists() \
    and (ROOT / "data" / "rows" / "train_export_v2.jsonl").exists()


@pytest.mark.skipif(not HAVE_DATA, reason="needs the local SWDE extract, Wayback cache and row files")
def test_rows_rebuild_byte_for_byte_small_sample():
    assert rd.cmd_check(2) == 0
