import json
import subprocess
import sys
from pathlib import Path

from drift.combine import CUTOFF_GRID, combine, use_fallback

ROOT = Path(__file__).resolve().parent.parent


def rec(status, selector=None, sim=None):
    r = {"output": json.dumps({"status": status, "selector": selector})}
    if sim is not None:
        r["similarity"] = sim
    return r


def test_fallback_rules():
    assert use_fallback(None, 0.8)                                   # no text_search prediction
    assert use_fallback(rec("gone", None, 0.3), 0.8)                 # text_search says gone
    assert use_fallback(rec("repaired", ".a", 0.7), 0.8)             # below the cutoff
    assert not use_fallback(rec("repaired", ".a", 0.8), 0.8)         # at the cutoff: keep
    assert not use_fallback(rec("repaired", ".a", 1.0), 0.8)
    assert use_fallback({"output": "not json", "similarity": 1.0}, 0.8)


def test_combine_picks_sources_and_keeps_order():
    ts = {"a": rec("repaired", ".x", 1.0), "b": rec("repaired", ".y", 0.7), "c": rec("gone", None, 0.2)}
    model = {"a": {"output": "M-a"}, "b": {"output": "M-b"}, "c": {"output": "M-c"}}
    out = combine(ts, model, 0.8, ["c", "a", "b", "d"])
    assert [o["id"] for o in out] == ["c", "a", "b", "d"]
    assert [o["from"] for o in out] == ["model", "text_search", "model", "model"]
    assert out[1]["output"] == ts["a"]["output"]
    assert out[0]["output"] == "M-c" and out[2]["output"] == "M-b"
    assert out[3]["output"] is None                                  # no prediction anywhere -> scored as missing


def test_grid_starts_at_text_search_threshold():
    assert CUTOFF_GRID[0] == 0.65 and CUTOFF_GRID[-1] == 1.0


def test_script_refuses_to_tune_on_test():
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "combine_preds.py"), "--model", "m",
                        "--tune-on", "test_real_v1"], capture_output=True, text=True)
    assert p.returncode != 0 and "val only" in (p.stdout + p.stderr)
