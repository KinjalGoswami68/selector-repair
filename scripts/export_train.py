r"""Training export for Adaption (BUILD ONLY, nothing is uploaded).

    .venv\Scripts\python scripts\export_train.py

Sources (train role only):
  swde_v1.jsonl rows with split == "train"                       -> source swde-synthetic
  swde_more_v1.jsonl (if present; scripts/build_more_swde.py)     -> source swde-synthetic (train sites only)
  wayback_pilot_v2.jsonl + wayback_run2_collect.jsonl, split train -> source wayback (real redesigns)
  wayback_synth.jsonl                                             -> source wayback_synth
Rules:
  - every row re-checked with drift.schema.validate (snippet-level judge); any failure stops the export;
  - sites of the frozen val/test sets are excluded (val_real domains goodreads.com, tudogostoso.com.br; SWDE
    val/test sites; all test-role Wayback sites); the script asserts no train site and no train prompt is in
    val/test;
  - train rows with target_in_snippet == False are dropped (rule from M3);
  - deduplicated: same id once; exact same (prompt, completion) once; a prompt with two DIFFERENT completions
    -> all its rows dropped (conflict);
  - prompts over MAX_PROMPT_TOKENS Qwen3.5-4B tokens (chat-wrapped) are dropped (owner, 9 Dec 2026);
  - path old-selector share capped at 45% of the final set (owner, 5 Dec 2026) by a SEEDED drop of path rows,
    taken from swde-synthetic rows only (real and synth Wayback rows are scarce);
  - columns: id, prompt, completion (drift.prompt, template v1) plus metadata columns.
Writes data/rows/train_export_v1.jsonl and data/rows/train_export_v1_report.json (gitignored).

    .venv\Scripts\python scripts\export_train.py --version v2

v2 (owner, 10 Dec 2026, after Visualize): the v1 sources PLUS swde_modern_v1 (modernise change, attribute golds;
scripts/build_modern_swde.py) and wayback_synth_rating_v1 (ratingValue; scripts/build_rating_synth.py), same
checks and caps. Writes train_export_v2.jsonl / _report.json. The report adds gold styles and field counts.
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from drift.console import utf8_stdout  # noqa: E402
from drift.evaluate import value_changed  # noqa: E402
from drift.prompt import TEMPLATE_VERSION, to_completion, to_prompt  # noqa: E402
from drift.schema import read_jsonl, validate  # noqa: E402

ROWS = ROOT / "data" / "rows"
OUT = ROWS / "train_export_v1.jsonl"
REPORT = ROWS / "train_export_v1_report.json"
SEED = 20261209
PATH_CAP = 0.45
MAX_PROMPT_TOKENS = 4096
FROZEN = ("test_real_v1", "test_swde_v1", "val_real_v1", "val_swde_v1")
TOK = ROOT / "data" / "raw" / "hf" / "Qwen3.5-4B" / "tokenizer.json"
WRAP = "<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
MORE = "swde_more_v1"
V2_EXTRA = (("swde_modern_v1", "swde-synthetic"), ("wayback_synth_rating_v1", "wayback_synth"))


def load(name: str) -> list:
    return list(read_jsonl(ROWS / f"{name}.jsonl"))


def held_out() -> tuple[set, set]:
    """(sites, prompts) of everything that is not training: frozen val/test, SWDE val/test sites, test-role
    Wayback sites."""
    frozen = {n: load(n) for n in FROZEN}
    sites = {r.site for rows in frozen.values() for r in rows}
    prompts = {to_prompt(r) for rows in frozen.values() for r in rows}
    sites |= {r.site for r in load("swde_v1") if r.split in ("val", "test")}
    for name in ("wayback_pilot_v2", "wayback_run2_collect"):
        sites |= {r.site for r in load(name) if r.split == "test"}
    return sites, prompts


def candidates(include_more: bool = True, extra: tuple = ()) -> tuple[list, dict, set, set]:
    """Rows that may train, after held-out, target and judge checks and dedup (BEFORE token and path caps).
    Returns (rows, counts, held_sites, held_prompts). Also used by scripts/build_more_swde.py."""
    held_sites, held_prompts = held_out()
    counts: dict = {"read": Counter(), "dropped": Counter()}
    sources = [("swde_v1", [r for r in load("swde_v1") if r.split == "train"])]
    if include_more and (ROWS / f"{MORE}.jsonl").exists():
        sources.append((MORE, [r for r in load(MORE) if r.split == "train"]))
    sources += [("wayback_pilot_v2", [r for r in load("wayback_pilot_v2") if r.split == "train"]),
                ("wayback_run2_collect", [r for r in load("wayback_run2_collect") if r.split == "train"]),
                ("wayback_synth", load("wayback_synth"))]
    for name, source in extra:                      # v2 additions: train rows of the expected source only
        rows = load(name)
        bad = [r.id for r in rows if r.split != "train" or r.source != source]
        if bad:
            raise SystemExit(f"{name}: rows that are not {source}/train, e.g. {bad[:3]}")
        sources.append((name, rows))
    cand = []
    for fname, rows in sources:
        for r in rows:
            counts["read"][fname] += 1
            if r.site in held_sites:
                counts["dropped"][f"held_out_site ({fname})"] += 1
                continue
            if r.target_in_snippet is False:
                counts["dropped"][f"target_not_in_snippet ({fname})"] += 1
                continue
            problems = validate(r)
            if problems:
                raise SystemExit(f"row {r.id} fails the judge: {problems}")
            cand.append(r)

    seen_ids, seen_pairs, out = set(), set(), []
    for r in cand:
        pair = (to_prompt(r), to_completion(r))
        if r.id in seen_ids:
            counts["dropped"]["duplicate_id"] += 1
            continue
        if pair in seen_pairs:
            counts["dropped"]["duplicate_prompt_completion"] += 1
            continue
        seen_ids.add(r.id)
        seen_pairs.add(pair)
        out.append(r)
    by_prompt = defaultdict(set)
    for r in out:
        by_prompt[to_prompt(r)].add(to_completion(r))
    conflict = {p for p, cs in by_prompt.items() if len(cs) > 1}
    if conflict:
        before = len(out)
        out = [r for r in out if to_prompt(r) not in conflict]
        counts["dropped"]["conflicting_completion"] += before - len(out)
    return out, counts, held_sites, held_prompts


def cap_path(rows: list, cap: float, seed: int) -> tuple[list, int]:
    """Drop the fewest swde-synthetic path rows (seeded choice) so path share <= cap. Returns (rows, dropped)."""
    n, n_path = len(rows), sum(r.old_selector_style == "path" for r in rows)
    if n_path <= cap * n:
        return rows, 0
    k = 0
    while (n_path - k) > cap * (n - k):
        k += 1
    pool = sorted(r.id for r in rows if r.old_selector_style == "path" and r.source == "swde-synthetic")
    if k > len(pool):
        raise SystemExit(f"cannot reach the path cap: need to drop {k}, only {len(pool)} swde path rows")
    drop = set(random.Random(seed).sample(pool, k))
    return [r for r in rows if r.id not in drop], k


def tstats(xs: list[int]) -> dict:
    return {"n": len(xs), "min": min(xs), "median": int(statistics.median(xs)), "max": max(xs), "total": sum(xs)}


def main() -> int:
    import argparse
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=("v1", "v2"), default="v1")
    version = ap.parse_args().version
    out_path, report_path = ROWS / f"train_export_{version}.jsonl", ROWS / f"train_export_{version}_report.json"
    out, counts, held_sites, held_prompts = candidates(extra=V2_EXTRA if version == "v2" else ())

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOK))
    ptok = {r.id: len(tok.encode(WRAP.format(p=to_prompt(r))).ids) for r in out}
    long_rows = [r for r in out if ptok[r.id] > MAX_PROMPT_TOKENS]
    out = [r for r in out if ptok[r.id] <= MAX_PROMPT_TOKENS]
    counts["dropped"][f"prompt_over_{MAX_PROMPT_TOKENS}_tokens"] = len(long_rows)

    path_before = sum(r.old_selector_style == "path" for r in out)
    n_before = len(out)
    out, k = cap_path(out, PATH_CAP, SEED)
    counts["dropped"]["path_cap_seeded (swde-synthetic)"] = k

    assert not ({r.site for r in out} & held_sites), "a held-out site is in train"
    leaked = [r.id for r in out if to_prompt(r) in held_prompts]
    assert not leaked, f"train prompts equal to val/test prompts: {leaked[:5]}"
    assert len({r.id for r in out}) == len(out)

    c_tok = []
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in out:
            completion = to_completion(r)
            c_tok.append(len(tok.encode(completion).ids))
            f.write(json.dumps({"id": r.id, "prompt": to_prompt(r), "completion": completion, "source": r.source,
                                "site": r.site, "lang": r.lang, "field": r.field, "case_type": r.case_type,
                                "value_changed": value_changed(r), "old_selector_style": r.old_selector_style,
                                "template_version": TEMPLATE_VERSION}, ensure_ascii=False) + "\n")
    p_tok = [ptok[r.id] for r in out]

    def by(key):
        return dict(Counter(key(r) for r in out).most_common())

    n = len(out)
    report = {
        "rows": n, "version": version, "seed": SEED, "template_version": TEMPLATE_VERSION, "path_cap": PATH_CAP,
        "max_prompt_tokens": MAX_PROMPT_TOKENS,
        "read": dict(counts["read"]), "dropped": {k: v for k, v in counts["dropped"].items() if v},
        "dropped_long_prompt_ids": {r.id: ptok[r.id] for r in long_rows},
        "path_share_before_cap": f"{path_before}/{n_before} = {path_before / n_before:.4f}",
        "path_share_after_cap": round(sum(r.old_selector_style == "path" for r in out) / n, 4),
        "by_source": by(lambda r: r.source), "by_case": by(lambda r: r.case_type),
        "case_share": {c: round(v / n, 4) for c, v in by(lambda r: r.case_type).items()},
        "by_lang": by(lambda r: r.lang), "by_value_changed": by(value_changed),
        "by_style": by(lambda r: r.old_selector_style),
        "by_source_case": by(lambda r: f"{r.source}/{r.case_type}"),
        "gold_style": by(lambda r: r.gold_style if r.gold_selector else "none (gone)"),
        "gold_data_attribute": sum(bool(r.gold_selector) and "[data-" in r.gold_selector for r in out),
        "by_field": by(lambda r: r.field),
        "sites": len({r.site for r in out}), "held_out_sites_excluded": len(held_sites),
        "tokens_prompt_qwen35": tstats(p_tok), "tokens_completion_qwen35": tstats(c_tok),
        "tokens_total": sum(p_tok) + sum(c_tok),
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
