"""System row "text_search then model fallback" (owner, 9 Dec 2026).

For each row: keep text_search's answer when it found a candidate it trusts; otherwise use the model's answer.
The fallback triggers when
  - text_search answered "gone" (including "no candidate" / "no usable selector"), or
  - text_search's similarity (difflib ratio of the best snippet text to the last known value) is below CUTOFF.
The cutoff is tuned on VAL only (scripts/combine_preds.py). Text_search's similarity is stored in its prediction
records as "similarity" (scripts/run_baselines.py), so combining never re-runs text_search.
"""

from __future__ import annotations

import json

# 0.65 = text_search's own tuned threshold, i.e. "fall back only when text_search says gone".
CUTOFF_GRID = [round(0.65 + 0.05 * i, 2) for i in range(8)]       # 0.65 .. 1.00


def ts_status(output: str | None) -> str | None:
    try:
        return json.loads(output or "").get("status")
    except (ValueError, AttributeError):
        return None


def use_fallback(ts_record: dict | None, cutoff: float) -> bool:
    if ts_record is None:
        return True
    if ts_status(ts_record.get("output")) != "repaired":
        return True
    return float(ts_record.get("similarity", 0.0)) < cutoff


def combine(ts: dict[str, dict], model: dict[str, dict], cutoff: float, ids) -> list[dict]:
    """ts / model: {id: prediction record}. Returns one record per id, with "from" = text_search | model.
    A row the model has no prediction for, when the fallback triggers, gets output None (scored as missing)."""
    out = []
    for rid in ids:
        t = ts.get(rid)
        if use_fallback(t, cutoff):
            m = model.get(rid)
            out.append({"id": rid, "output": m.get("output") if m else None, "from": "model",
                        "ts_similarity": t.get("similarity") if t else None})
        else:
            out.append({"id": rid, "output": t["output"], "from": "text_search", "ts_similarity": t.get("similarity")})
    return out
