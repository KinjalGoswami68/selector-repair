"""Verify-and-pick: the beam notebook stays identical to the baseline except the listed edits, and verify_pick
applies drift.heal.pick using only the page. No model, no network."""

import inspect
import json
import sys
from pathlib import Path

from selectolax.lexbor import LexborHTMLParser

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from make_kaggle_beam_notebook import EDITS, HEADER, INFO_CELL, TUNED_PASS, beam_cells  # noqa: E402
from make_kaggle_notebook import CELLS as UNTUNED  # noqa: E402
from make_kaggle_tuned_notebook import ADAPTER_CELL, LOAD_ADAPTER  # noqa: E402
from verify_pick import apply_rule  # noqa: E402



def test_beam_notebook_equals_baseline_except_the_edits():
    cells = [list(c) for c in beam_cells()]
    assert cells.pop(3) == ["code", ADAPTER_CELL]
    assert cells.pop(6) == ["code", TUNED_PASS] and TUNED_PASS.startswith(LOAD_ADAPTER)
    assert cells[6] == ["code", INFO_CELL]
    cells[6] = list(UNTUNED[6])
    assert cells[0][1] == HEADER
    cells[0][1] = UNTUNED[0][1]
    for i, old, new in reversed(EDITS):
        assert cells[i][1].count(new) == 1
        cells[i][1] = cells[i][1].replace(new, old)
    assert [tuple(c) for c in cells] == list(UNTUNED)
    text = "\n".join(src for _, src in beam_cells())
    for same in ("MAX_NEW_TOKENS = 128", "do_sample=False", "num_beams=NUM_BEAMS,", "num_return_sequences=NUM_BEAMS,",
                 "NUM_BEAMS = 4", "enable_thinking", "torch.float16", "preds_beam4_{TAG}__{name}.jsonl",
                 "except torch.OutOfMemoryError", "'outputs': [], 'error': 'oom'", "'oom_rows': OOM_ROWS",
                 "expandable_segments:True", "if EVAL_CONFIG.get('with_tuned', True):"):
        assert same in text, same
    # the allocator setting must come before torch is imported
    cell1 = beam_cells()[1][1]
    assert cell1.index("PYTORCH_CUDA_ALLOC_CONF") < cell1.index("import torch")


def ans(sel):
    return json.dumps({"status": "repaired", "selector": sel})


PAGE = "<html><body><p class='a'>x</p><p class='a'>y</p><span class='b'>$5</span></body></html>"


def row(i):
    from types import SimpleNamespace
    return SimpleNamespace(id=f"r{i}")         # apply_rule reads only the id; the page comes from tree_of


def test_apply_rule_picks_and_counts():
    beams = {"r1": [ans(".a"), ans(".b"), ans("p"), ans("span")],      # top matches 2 -> pick index 1
             "r2": [ans(".b"), ans(".a")]}                               # top verifies -> index 0
    seen = []

    def tree_of(r):
        seen.append(r.id)
        return LexborHTMLParser(PAGE)
    picked, top, idx = apply_rule([row(1), row(2), row(3)], beams, tree_of)
    assert [p["pick_index"] for p in picked] == [1, 0, 0] and idx == {1: 1, 0: 2}
    assert picked[0]["output"] == ans(".b") and top[0]["output"] == ans(".a")
    assert picked[2]["output"] == ""                                    # missing beams -> empty reply (invalid)
    assert seen == ["r1", "r2", "r3"]


def test_pick_never_sees_row_values():
    """apply_rule passes pick() only the replies and the page tree."""
    src = inspect.getsource(apply_rule)
    assert "pick(outs, tree_of(row))" in src
    for leak in ("true_value", "gold", "sibling", "last_known"):
        assert leak not in src, leak
