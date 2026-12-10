"""9B eval (run 3): the notebook equals the 4B baseline except the listed edits, needs 2 GPUs, keeps greedy decoding;
the driver stops on 'does not fit'. No model, no network."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from kaggle_eval_9b import failure_reason  # noqa: E402
from make_kaggle_9b_notebook import EDITS, HEADER, INFO_CELL, TUNED_PASS, cells_9b  # noqa: E402
from make_kaggle_notebook import CELLS as UNTUNED  # noqa: E402
from make_kaggle_tuned_notebook import ADAPTER_CELL, LOAD_ADAPTER  # noqa: E402


def test_9b_notebook_equals_baseline_except_the_edits():
    cells = [list(c) for c in cells_9b()]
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


def test_9b_settings():
    text = "\n".join(src for _, src in cells_9b())
    for same in ('MODEL = "Qwen/Qwen3.5-9B"', "MAX_NEW_TOKENS = 128", "BATCH = 4", "do_sample=False",
                 "enable_thinking", "torch.float16", "device_map='auto')", "if N_GPUS < 2:",
                 "TAG = 'qwen35_9b_untuned'", "preds_{TAG}__{name}.jsonl"):
        assert same in text, same
    assert "num_beams" not in text and "Qwen3.5-4B" not in text.replace("4B baseline", "")


def test_failure_reason(tmp_path):
    (tmp_path / "a.log").write_text("ok\nSystemExit: 9B in fp16 (~19.3 GB) needs 2 T4 GPUs, this machine has 1")
    assert failure_reason(tmp_path) == "does_not_fit"
    other = tmp_path / "x"
    other.mkdir()
    (other / "b.log").write_text("HTTPError 503")
    assert failure_reason(other) is None
    (other / "c.log").write_text("torch.OutOfMemoryError: CUDA out of memory")
    assert failure_reason(other) == "does_not_fit"
