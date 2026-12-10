"""Shared helpers for the unattended watchers (watch_adapted.py, watch_train.py).

Lessons from 10 Dec 2026: during an internet outage the Adaptive Data watcher logged two connection errors and then
went silent for 30+ minutes with its process alive (a network call blocked past the client's 60 s timeout; DNS
lookups on Windows are not covered by it). So every network call here runs in a daemon thread with a HARD deadline;
a call that hangs is abandoned, logged, and retried. Network errors are retried every 60 s, forever.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

RETRY_SECONDS = 60
CALL_DEADLINE = 120          # seconds for one status call (downloads pass their own)
HEARTBEAT = 3600             # log "still waiting" at least this often


class Log:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, msg: str) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")
        print(msg, flush=True)


def pid_alive(pid: str) -> bool:
    """Windows-safe liveness check (os.kill(pid, 0) would TERMINATE the process on Windows)."""
    if not pid.isdigit():
        return False
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return pid in out.split()


def take_lock(lock: Path, say: Log) -> bool:
    if lock.exists():
        pid = lock.read_text().strip()
        if pid_alive(pid):
            say(f"another watcher is running (pid {pid}); exiting")
            return False
        say(f"stale lock (pid {pid} not running) removed")
    lock.write_text(str(os.getpid()))
    return True


def call_with_deadline(fn: Callable, seconds: float):
    """Run fn() in a daemon thread; raise TimeoutError if it has not returned within `seconds`."""
    box: dict = {}

    def target():
        try:
            box["value"] = fn()
        except BaseException as exc:            # re-raised in the caller
            box["error"] = exc

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(seconds)
    if t.is_alive():
        raise TimeoutError(f"no answer within {seconds:.0f} s (call abandoned)")
    if "error" in box:
        raise box["error"]
    return box.get("value")


def retry_forever(fn: Callable, say: Log, what: str, deadline: float = CALL_DEADLINE,
                  wait: float = RETRY_SECONDS, sleep=time.sleep):
    """fn() until it returns; any exception or hang is logged and retried after `wait` seconds, forever."""
    while True:
        try:
            return call_with_deadline(fn, deadline)
        except Exception as exc:
            say(f"{what} failed ({type(exc).__name__}: {str(exc)[:200]}); retry in {wait:.0f}s")
            sleep(wait)


def poll(fetch: Callable[[], dict], describe: Callable[[dict], str], done: Callable[[dict], bool], say: Log,
         every: float = 300, heartbeat: float = HEARTBEAT, sleep=time.sleep, clock=time.time) -> dict:
    """Poll fetch() every `every` s (network errors: retry_forever) until done(status); log on change and
    at least once per `heartbeat`. Returns the final status."""
    last, last_said = None, 0.0
    while True:
        st = retry_forever(fetch, say, "status check", sleep=sleep)
        line = describe(st)
        if line != last or clock() - last_said >= heartbeat:
            say(line if line != last else f"still waiting: {line}")
            last, last_said = line, clock()
        if done(st):
            return st
        sleep(every)
