r"""M6 baseline: a large open-weight model on the Groq free tier (owner approved, 9 Dec 2026).

    Start or resume (PowerShell):
    Start-Process -FilePath .venv\Scripts\python.exe -ArgumentList scripts\run_groq.py -WindowStyle Hidden

Model openai/gpt-oss-120b (largest open-weight model listed by GET /models on 9 Dec 2026), temperature 0,
reasoning_effort "low", reasoning not returned, max 1,024 completion tokens, the fixed prompt template
(drift.prompt.to_prompt) as one user message. Every response is cached in data/preds/groq/<model>/<id>.json,
so a stopped run resumes. Rate limits are read from the response headers (requests per day, tokens per
minute); the client waits when the remaining tokens are too low, obeys Retry-After on 429, and stops
cleanly if the error says a DAILY limit is reached (start again later). Order: test_real_v1, then
test_swde_v1. When both are complete it writes the predictions files and scores them (scripts/evaluate.py).
The key is read from .env (GROQ_API_KEY) and never printed.
"""

from __future__ import annotations

import json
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
from drift.schema import read_jsonl  # noqa: E402

MODEL = "openai/gpt-oss-120b"
SETTINGS = {"temperature": 0, "max_completion_tokens": 1024, "reasoning_effort": "low", "include_reasoning": False}
URL = "https://api.groq.com/openai/v1/chat/completions"
SETS = ("test_real_v1", "test_swde_v1")
CACHE = ROOT / "data" / "preds" / "groq" / MODEL.replace("/", "_")
LOG = ROOT / "data" / "preds" / "groq_run.log"


def say(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")
    print(msg, flush=True)


def seconds(text: str | None) -> float:
    """'1m26.4s' / '12.502s' / '570ms' -> seconds."""
    if not text:
        return 0.0
    total = 0.0
    for num, unit in re.findall(r"([\d.]+)(ms|h|m|s)", text):
        total += float(num) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total


def read_key() -> str:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("GROQ_API_KEY"):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("GROQ_API_KEY missing in .env")


def main() -> int:
    utf8_stdout()
    use_system_certificates()
    import requests
    key = read_key()
    CACHE.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {key}"
    remaining_tokens, reset_at = 8000, 0.0
    say(f"start: model {MODEL}, settings {SETTINGS}, template v{TEMPLATE_VERSION}")
    for name in SETS:
        rows = list(read_jsonl(ROOT / "data" / "rows" / f"{name}.jsonl"))
        todo = [r for r in rows if not (CACHE / f"{r.id}.json").exists()]
        say(f"{name}: {len(rows)} rows, {len(todo)} to do")
        for i, r in enumerate(todo, 1):
            prompt = to_prompt(r)
            need = len(prompt) // 3 + 300                      # rough token estimate for the limiter
            if remaining_tokens < need and time.time() < reset_at:
                time.sleep(max(0.0, reset_at - time.time()) + 0.5)
            for attempt in range(8):
                try:
                    resp = session.post(URL, json={"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                                                   **SETTINGS}, timeout=180)
                except requests.RequestException as exc:
                    say(f"network error ({type(exc).__name__}); retry in 30 s")
                    time.sleep(30)
                    continue
                h = resp.headers
                if "x-ratelimit-remaining-tokens" in h:
                    remaining_tokens = int(h["x-ratelimit-remaining-tokens"])
                    reset_at = time.time() + seconds(h.get("x-ratelimit-reset-tokens"))
                if resp.status_code == 429:
                    text = resp.text.lower()
                    if "per day" in text or "tpd" in text or "rpd" in text:
                        say(f"DAILY limit reached after {i - 1} new rows of {name}; start again later to resume. "
                            f"Server said: {resp.text[:300]}")
                        return 2
                    wait = float(h.get("retry-after", 0) or 0) or max(5.0, reset_at - time.time())
                    time.sleep(wait + 0.5)
                    continue
                if resp.status_code >= 500:
                    time.sleep(20 * (attempt + 1))
                    continue
                break
            else:
                say(f"giving up on {r.id} for now (will retry on the next start)")
                continue
            if resp.status_code != 200:
                say(f"{r.id}: HTTP {resp.status_code} {resp.text[:200]}")
                continue
            j = resp.json()
            record = {"id": r.id, "model": MODEL, "settings": SETTINGS, "template_version": TEMPLATE_VERSION,
                      "output": j["choices"][0]["message"].get("content"), "usage": j.get("usage"),
                      "finish_reason": j["choices"][0].get("finish_reason")}
            (CACHE / f"{r.id}.json").write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
            if i % 25 == 0:
                say(f"{name}: {i}/{len(todo)} done; tokens left this minute {remaining_tokens}")
    # all cached -> predictions files + scores
    from evaluate import evaluate
    for name in SETS:
        rows = list(read_jsonl(ROOT / "data" / "rows" / f"{name}.jsonl"))
        missing = [r.id for r in rows if not (CACHE / f"{r.id}.json").exists()]
        if missing:
            say(f"{name}: {len(missing)} rows still missing; not scoring yet")
            continue
        pred = ROOT / "data" / "preds" / f"groq_gpt-oss-120b__{name}.jsonl"
        with pred.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                rec = json.loads((CACHE / f"{r.id}.json").read_text(encoding="utf-8"))
                f.write(json.dumps({"id": r.id, "output": rec["output"]}, ensure_ascii=False) + "\n")
        agg = evaluate(pred, ROOT / "data" / "rows" / f"{name}.jsonl", "groq_gpt-oss-120b")
        say(f"{name}: scored, accuracy {agg['overall']['acc']} ({agg['overall']['pass']}/{agg['overall']['n']})")
    say("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
