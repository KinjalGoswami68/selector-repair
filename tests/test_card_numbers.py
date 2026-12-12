"""The numbers in the model card and README must equal data/eval/locked_metrics.md (scripts/metrics_table.py).

locked_metrics.md is built from the local eval files (data/eval/ is gitignored), so these tests skip without it.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LOCKED = ROOT / "data" / "eval" / "locked_metrics.md"
DOCS = [ROOT / "release" / "MODEL_CARD.md", ROOT / "README.md"]

pytestmark = pytest.mark.skipif(not LOCKED.exists(), reason="data/eval/locked_metrics.md not built here")

ACC = re.compile(r"\d+/(?:169|327) \(\d+\.\d%\)")


def locked_tables() -> dict[str, dict[str, list[str]]]:
    """{table title: {system: [cells after the system name]}}; title = the last '##' heading or plain line."""
    tables, title = {}, None
    for line in LOCKED.read_text(encoding="utf-8").splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if cells[0] in ("system", "model") or set(cells[0]) <= set("-"):
                continue
            tables.setdefault(title, {})[cells[0]] = cells[1:]
        elif line.strip():
            title = line.lstrip("# ").strip()
    return tables


def glance_rows(doc: Path) -> tuple[str, list[list[str]]]:
    text = doc.read_text(encoding="utf-8")
    block = text[text.index("## Results at a glance"):]
    block = block[:block.index("\n## ", 1)]
    rows = [[c.strip().strip("*") for c in l.strip("|").split("|")] for l in block.splitlines() if l.startswith("|")]
    return block, rows[2:]                      # skip header and separator


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_glance_table_equals_locked_metrics(doc):
    t = locked_tables()
    swde, real, de = t["test_swde_v1"], t["test_real_v1"], t["By language (test_real_v1)"]
    systems = ["qwen35_4b_untuned", "qwen35_4b_untuned_verify", "qwen35_4b_lora_v2_verify"]
    block, rows = glance_rows(doc)
    assert len(rows) == 3
    assert "test_swde_v1 accuracy" in rows[0][0] and rows[0][1:] == [swde[s][0] for s in systems]
    pct = lambda rate: f"{round(float(rate) * 100)}%"       # locked 0.64 -> card 64%
    assert "false-repair" in rows[1][0] and rows[1][1:] == [pct(swde[s][-1]) for s in systems]
    assert "test_real_v1 accuracy" in rows[2][0] and rows[2][1:] == [real[s][0] for s in systems]
    # the two sentences under the table: real redesigns with the same check, and German (column 'de')
    count = lambda cell: cell.split(" ")[0]
    sentence = " ".join(block.split())
    assert f"{count(real[systems[2]][0])} against {count(real[systems[1]][0])}" in sentence
    assert f"German is worse, {count(de[systems[2]][1])} against {count(de[systems[1]][1])}" in sentence


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_every_test_accuracy_in_doc_is_in_locked_metrics(doc):
    locked = LOCKED.read_text(encoding="utf-8")
    found = ACC.findall(doc.read_text(encoding="utf-8"))
    assert found
    assert [a for a in found if a not in locked] == []
