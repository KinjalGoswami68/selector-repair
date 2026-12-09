import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import run_groq as g  # noqa: E402


def test_wait_seconds_prefers_retry_after_then_text_then_headers():
    assert g.wait_seconds({"retry-after": "740"}, "try again in 1m") == 740
    body = "Rate limit reached ... tokens per day (TPD): Limit 200000 ... Please try again in 12m19.584s. Need more"
    assert abs(g.wait_seconds({}, body) - 739.584) < 1e-6
    assert g.wait_seconds({"x-ratelimit-reset-tokens": "7.5s"}, "") == 7.5
    assert g.wait_seconds({}, "") == 900.0


def test_daily_detection_and_deadline():
    assert g.is_daily("... on tokens per day (TPD): Limit 200000")
    assert not g.is_daily("Rate limit reached on tokens per minute (TPM)")
    assert g.deadline_passed(datetime(2026, 12, 13, 23, 0, 0))
    assert not g.deadline_passed(datetime(2026, 12, 13, 22, 59, 59))


def test_swde_sample_is_seeded_and_order_free():
    rows = [NS(id=f"r{i:03d}") for i in range(327)]
    a = g.swde_sample(rows)
    b = g.swde_sample(list(reversed(rows)))
    assert [r.id for r in a] == [r.id for r in b] and len(a) == 100 and len({r.id for r in a}) == 100
