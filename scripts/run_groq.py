r"""M6 baseline: a large open-weight model on the Groq free tier (owner approved, 9 Dec 2026).

    Start or resume (PowerShell):
    Start-Process -FilePath .venv\Scripts\python.exe -ArgumentList scripts\run_groq.py -WindowStyle Hidden

Model openai/gpt-oss-120b (largest open-weight model listed by GET /models on 9 Dec 2026), temperature 0,
reasoning_effort "low", reasoning not returned, max 1,024 completion tokens, the fixed prompt template
(drift.prompt.to_prompt) as one user message. Every response is cached in data/preds/groq/<model>/<id>.json,
so a stopped run resumes.

Limits: the free tier allows 200,000 tokens PER DAY for this model (seen in a 429 on 9 Dec; this limit is not
in the response headers). When the daily limit is hit the runner SLEEPS until it resets (retry-after header,
else the server's "try again in 12m19.5s" text, else the x-ratelimit-reset-* headers, else 15 min) and
continues by itself. Per-minute limits: obeys the headers / retry-after.

Order (owner, 9 Dec 2026): all of test_real_v1, then a SEEDED 100-row sample of test_swde_v1 (SAMPLE_SEED),
saved as data/rows/test_swde_v1_groq_sample100.jsonl. The SWDE number must be reported as a SAMPLE.
Hard stop: DEADLINE (Sun 13 Dec 2026 23:00 local time) whatever the state. At the end (done or deadline) it
writes the predictions and scores them; missing rows count as failures and the log says PARTIAL.
The key is read from .env (GROQ_API_KEY) and never printed.
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from drift.console import utf8_stdout  # noqa: E402
from drift.net import use_system_certificates  # noqa: E402
from drift.prompt import TEMPLATE_VERSION, to_prompt  # noqa: E402
from drift.schema import read_jsonl, write_jsonl  # noqa: E402

MODEL = "openai/gpt-oss-120b"
SETTINGS = {"temperature": 0, "max_completion_tokens": 1024, "reasoning_effort": "low", "include_reasoning": False}
URL = "https://api.groq.com/openai/v1/chat/completions"
CACHE = ROOT / "data" / "preds" / "groq" / MODEL.replace("/", "_")
LOG = ROOT / "data" / "preds" / "groq_run.log"
SAMPLE_SEED = 20261209
SAMPLE_N = 100
SAMPLE_FILE = ROOT / "data" / "rows" / "test_swde_v1_groq_sample100.jsonl"
DEADLINE = datetime(2026, 12, 13, 23, 0, 0)          # local time
DAILY_WORDS = ("per day", "tpd", "rpd")


def say(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")
    print(msg, flush=True)


def seconds(text: str | None) -> float:
    """'1m26.4s' / '12.502s' / '570ms' / '2h3m' -> seconds."""
    if not text:
        return 0.0
    total = 0.0
    for num, unit in re.findall(r"([\d.]+)(ms|h|m|s)", text):
        total += float(num) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total


def wait_seconds(headers: dict, body: str) -> float:
    """How long until a limit resets: retry-after, else 'try again in ...' in the body, else reset headers."""
    ra = headers.get("retry-after")
    if ra:
        try:
            return float(ra)
        except ValueError:
            pass
    m = re.search(r"try again in ([\dhms.]+)", body)
    if m and seconds(m.group(1)) > 0:
        return seconds(m.group(1))
    resets = [seconds(headers.get(k)) for k in ("x-ratelimit-reset-tokens", "x-ratelimit-reset-requests")]
    return max(resets) if any(resets) else 900.0


def is_daily(body: str) -> bool:
    low = body.lower()
    return any(w in low for w in DAILY_WORDS)


def deadline_passed(now: datetime | None = None) -> bool:
    return (now or datetime.now()) >= DEADLINE


def sleep_capped(wait: float) -> bool:
    """Sleep `wait` seconds but never past DEADLINE. False if the deadline came first."""
    left = DEADLINE.timestamp() - time.time()
    time.sleep(max(0.0, min(wait, left)))
    return not deadline_passed()


def swde_sample(rows: list) -> list:
    ordered = sorted(rows, key=lambda r: r.id)
    return sorted(random.Random(SAMPLE_SEED).sample(ordered, SAMPLE_N), key=lambda r: r.id)


def work_sets() -> list[tuple[str, list]]:
    real = list(read_jsonl(ROOT / "data" / "rows" / "test_real_v1.jsonl"))
    sample = swde_sample(list(read_jsonl(ROOT / "data" / "rows" / "test_swde_v1.jsonl")))
    if not SAMPLE_FILE.exists():
        write_jsonl(sample, SAMPLE_FILE)
    return [("test_real_v1", real), (SAMPLE_FILE.stem, sample)]


def read_key() -> str:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("GROQ_API_KEY"):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("GROQ_API_KEY missing in .env")


def ask(session, prompt: str, state: dict):
    """One row -> response, or None (give up for now / deadline). Waits through daily and minute limits."""
    import requests
    failures = 0
    while failures < 8:
        if deadline_passed():
            return None
        need = len(prompt) // 3 + 300                      # rough token estimate for the minute limiter
        if state["remaining"] < need and time.time() < state["reset_at"]:
            sleep_capped(state["reset_at"] - time.time() + 0.5)
        try:
            resp = session.post(URL, json={"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                                           **SETTINGS}, timeout=180)
        except requests.RequestException as exc:
            say(f"network error ({type(exc).__name__}); retry in 30 s")
            failures += 1
            sleep_capped(30)
            continue
        h = resp.headers
        if "x-ratelimit-remaining-tokens" in h:
            state["remaining"] = int(h["x-ratelimit-remaining-tokens"])
            state["reset_at"] = time.time() + seconds(h.get("x-ratelimit-reset-tokens"))
        if resp.status_code == 429:
            wait = wait_seconds(h, resp.text)
            if is_daily(resp.text):
                say(f"DAILY limit reached; sleeping {(wait + 30) / 60:.1f} min (until about "
                    f"{datetime.fromtimestamp(time.time() + wait + 30):%a %H:%M})")
                if not sleep_capped(wait + 30):
                    return None
                continue                                   # a daily wait is not a failure
            sleep_capped(wait + 0.5)
            continue
        if resp.status_code >= 500:
            failures += 1
            sleep_capped(20 * failures)
            continue
        return resp
    return None


def main() -> int:
    utf8_stdout()
    use_system_certificates()
    import requests
    key = read_key()
    CACHE.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {key}"
    state = {"remaining": 8000, "reset_at": 0.0}
    say(f"start: model {MODEL}, settings {SETTINGS}, template v{TEMPLATE_VERSION}, deadline {DEADLINE}")
    sets = work_sets()
    for name, rows in sets:
        todo = [r for r in rows if not (CACHE / f"{r.id}.json").exists()]
        say(f"{name}: {len(rows)} rows, {len(todo)} to do")
        for i, r in enumerate(todo, 1):
            if deadline_passed():
                break
            resp = ask(session, to_prompt(r), state)
            if resp is None:
                if deadline_passed():
                    break
                say(f"giving up on {r.id} for now (will retry on the next start)")
                continue
            if resp.status_code in (401, 403):
                say(f"HTTP {resp.status_code}: the API key was refused ({resp.text[:120]}). Stopping; "
                    f"fix GROQ_API_KEY in .env and start again (cached rows are kept).")
                return 3
            if resp.status_code != 200:
                say(f"{r.id}: HTTP {resp.status_code} {resp.text[:200]}")
                continue
            j = resp.json()
            record = {"id": r.id, "model": MODEL, "settings": SETTINGS, "template_version": TEMPLATE_VERSION,
                      "output": j["choices"][0]["message"].get("content"), "usage": j.get("usage"),
                      "finish_reason": j["choices"][0].get("finish_reason")}
            (CACHE / f"{r.id}.json").write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
            if i % 25 == 0:
                say(f"{name}: {i}/{len(todo)} done; tokens left this minute {state['remaining']}")
        if deadline_passed():
            say(f"DEADLINE {DEADLINE} reached; stopping")
            break

    # predictions files + scores, complete or not (missing rows count as failures)
    from evaluate import evaluate
    for name, rows in sets:
        missing = [r.id for r in rows if not (CACHE / f"{r.id}.json").exists()]
        pred = ROOT / "data" / "preds" / f"groq_gpt-oss-120b__{name}.jsonl"
        with pred.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                path = CACHE / f"{r.id}.json"
                if path.exists():
                    rec = json.loads(path.read_text(encoding="utf-8"))
                    f.write(json.dumps({"id": r.id, "output": rec["output"]}, ensure_ascii=False) + "\n")
        agg = evaluate(pred, ROOT / "data" / "rows" / f"{name}.jsonl", "groq_gpt-oss-120b")
        tag = "SAMPLE of test_swde_v1, " if "sample" in name else ""
        state_txt = f"PARTIAL, {len(missing)} missing counted as failures" if missing else "complete"
        say(f"{name} ({tag}{state_txt}): accuracy {agg['overall']['acc']} "
            f"({agg['overall']['pass']}/{agg['overall']['n']})")
    say("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
