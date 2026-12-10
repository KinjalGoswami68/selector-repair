"""Watcher helpers: hard deadline on hung calls, retry forever, heartbeat (fake sleep and clock, runs instantly)."""

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from watch_common import Log, call_with_deadline, poll, retry_forever  # noqa: E402


def test_hung_call_is_abandoned():
    with pytest.raises(TimeoutError):
        call_with_deadline(lambda: time.sleep(5), 0.2)
    assert call_with_deadline(lambda: 7, 1) == 7
    with pytest.raises(KeyError):
        call_with_deadline(lambda: {}["x"], 1)


def test_retry_forever_survives_errors_and_hangs(tmp_path):
    say = Log(tmp_path / "w.log")
    calls = iter([ConnectionError("down"), "hang", ConnectionError("down"), "ok"])

    def fn():
        x = next(calls)
        if isinstance(x, Exception):
            raise x
        if x == "hang":
            time.sleep(3)
        return x
    waits = []
    assert retry_forever(fn, say, "status check", deadline=0.2, sleep=waits.append) == "ok"
    assert waits == [60, 60, 60]
    log = (tmp_path / "w.log").read_text()
    assert log.count("status check failed") == 3 and "TimeoutError" in log and "ConnectionError" in log


def test_poll_logs_changes_and_heartbeats_until_done(tmp_path):
    say = Log(tmp_path / "w.log")
    states = iter([{"p": 0}, {"p": 0}, {"p": 0}, {"p": 19}, {"p": 100, "done": True}])
    now = [0.0]

    def sleep(s):
        now[0] += s
    st = poll(lambda: next(states), lambda s: f"progress {s['p']}", lambda s: s.get("done"), say,
              every=1800, heartbeat=3600, sleep=sleep, clock=lambda: now[0])
    assert st["p"] == 100
    lines = (tmp_path / "w.log").read_text().splitlines()
    assert [l.split("] ", 1)[1] for l in lines] == ["progress 0", "still waiting: progress 0", "progress 19",
                                                    "progress 100"]
