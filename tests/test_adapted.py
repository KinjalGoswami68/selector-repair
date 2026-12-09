"""Adapt-then-gate (drift.adapted): a fake 'adapted' file with the cases the owner listed (9 Dec 2026):
reworded instruction text, a different but still correct selector, a broken selector, a mangled snippet,
a missing id. Self-contained: hand-made rows and pages, no project data needed."""

import json
import sys
import tarfile
from dataclasses import replace
from pathlib import Path

from drift.adapted import Matcher, extract_snippet, gate_row, labelled_inputs, read_table
from drift.prompt import to_completion, to_prompt
from drift.schema import Row

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from gate_adapted import run  # noqa: E402

SNIP = ('<html><head></head><body><div class="card"><h1 class="title">Blue Shirt</h1>'
        '<span class="cost" data-k="p">$25</span><span class="mrp">$40</span></div></body></html>')
FULL = ('<html><head></head><body><nav><span class="mrp">$1</span></nav><div class="card">'
        '<h1 class="title">Blue Shirt</h1><span class="cost" data-k="p">$25</span><span class="mrp">$40</span>'
        '</div></body></html>')
GONE_SNIP = '<html><head></head><body><div class="card"><h1 class="title">Blue Shirt</h1></div></body></html>'


def row(**kw) -> Row:
    base = dict(id="r1", source="swde-synthetic", site="shop.example", lang="en", field="price",
                old_selector="span.price", case_type="loud", returned_value=None, last_known_value="$20",
                true_value="$25", html_snippet=SNIP, gold_status="repaired", gold_selector="span.cost",
                change_types=["rename_class"], split="train", target_in_snippet=True)
    base.update(kw)
    return Row(**base)


ROWS = [row(),
        row(id="r2", field="name", old_selector="h1.name", last_known_value="Blue Shirt", true_value="Blue Shirt",
            gold_selector="h1.title"),
        row(id="r3", case_type="gone", gold_status="gone", gold_selector=None, html_snippet=GONE_SNIP,
            last_known_value="$19", true_value="$19", old_selector="span.sale")]
PAGES = {"r1": FULL, "r2": FULL, "r3": GONE_SNIP}


def full_page(r):
    return PAGES[r.id]


def ans(status, sel=None):
    return json.dumps({"status": status, "selector": sel})


def test_unchanged_rows_pass():
    for r in ROWS:
        new, why = gate_row(r, to_prompt(r), to_completion(r), full_page)
        assert why == "ok", (r.id, why)
        assert new.gold_selector == r.gold_selector


def test_reworded_instruction_text_still_passes():
    r = ROWS[0]
    p = to_prompt(r).replace("You repair broken web-scraper CSS selectors after a website redesign.",
                             "Your job: fix a CSS selector that stopped working when the site changed.")
    p = p.replace("Reply with JSON only, one of:", "Answer in JSON, choosing one of:")
    assert gate_row(r, p, to_completion(r), full_page)[1] == "ok"


def test_different_but_correct_selector_is_kept_with_new_gold():
    r = ROWS[0]
    new, why = gate_row(r, to_prompt(r), ans("repaired", 'span[data-k="p"]'), full_page)
    assert why == "ok" and new.gold_selector == 'span[data-k="p"]'


def test_snippet_only_unique_selector_is_rejected_on_full_page():
    r = ROWS[0]
    # .mrp is unique in the snippet... but extracts $40, and the full page has two .mrp elements anyway
    assert gate_row(r, to_prompt(r), ans("repaired", "span.mrp"), full_page)[1] == "check_gold_failed"


def test_broken_selectors_are_rejected():
    r = ROWS[0]
    assert gate_row(r, to_prompt(r), ans("repaired", "span.nothing"), full_page)[1] == "check_gold_failed"
    assert gate_row(r, to_prompt(r), ans("repaired", "span[["), full_page)[1] in ("selector_invalid_css",
                                                                               "check_gold_failed")
    assert gate_row(r, to_prompt(r), "sure! the answer is span.cost", full_page)[1].startswith("bad_completion")
    assert gate_row(r, to_prompt(r), ans("gone"), full_page)[1] == "gone_on_repairable_row"


def test_gone_rows_pass_only_when_completion_says_gone():
    g = ROWS[2]
    assert gate_row(g, to_prompt(g), ans("gone"), full_page)[1] == "ok"
    assert gate_row(g, to_prompt(g), ans("repaired", "h1.title"), full_page)[1] == "selector_on_gone_row"


def test_mangled_snippet_is_rejected():
    r = ROWS[0]
    p = to_prompt(r)
    assert gate_row(r, p.replace('class="cost"', 'class="price-tag"'), to_completion(r), full_page)[1] \
        == "check_gold_failed"
    assert gate_row(r, p.replace("</html>", ""), to_completion(r), full_page)[1] == "snippet_not_found"
    g = ROWS[2]                                    # the gone value re-appears in an adapted snippet
    pg = to_prompt(g).replace("Blue Shirt</h1>", "Blue Shirt</h1><b>$19</b>")
    assert gate_row(g, pg, ans("gone"), full_page)[1].startswith("validate:gone_")


def test_prompt_that_lost_its_inputs_is_rejected():
    r = ROWS[0]
    p = to_prompt(r).replace("Old selector: span.price", "Old selector: (removed)")
    assert gate_row(r, p, to_completion(r), full_page)[1] == "prompt_lost_inputs"


def test_matching_by_id_labels_search_and_ambiguity():
    m = Matcher(ROWS)
    assert m.match("r2", "anything")[0].id == "r2"
    r, how = m.match(None, to_prompt(ROWS[0]))
    assert r.id == "r1" and how == "labels"
    reworded = to_prompt(ROWS[0]).replace("Old selector:", "Previously used selector =")
    assert labelled_inputs(reworded) is None
    r, how = m.match("", reworded)
    assert r.id == "r1" and how == "search"
    twin = replace(ROWS[0], id="r1b", html_snippet=SNIP.replace("$40", "$41"))
    m2 = Matcher(ROWS + [twin])
    assert m2.match(None, to_prompt(ROWS[0]))[0].id == "r1"          # tie broken by an identical snippet
    mixed = to_prompt(ROWS[0]).replace("$40", "$42")
    assert m2.match(None, mixed) == (None, "ambiguous_match")
    assert m.match(None, "no inputs here") == (None, "no_match")


def test_fake_adapted_file_end_to_end(tmp_path):
    """A downloaded file with all the cases at once, through read_table (jsonl and tar of csv) and run()."""
    r1, r2, r3 = ROWS
    recs = [
        {"id": "r1", "prompt": to_prompt(r1).replace("You repair", "You fix"), "completion": to_completion(r1)},
        {"id": "r2", "prompt": to_prompt(r2), "completion": ans("repaired", "div.card h1")},     # other, correct
        {"id": "", "prompt": to_prompt(r3), "completion": ans("gone")},                          # missing id
        {"id": "r1", "prompt": to_prompt(r1), "completion": to_completion(r1)},                  # duplicate
        {"id": "zzz", "prompt": "unrelated text", "completion": ans("gone")},                     # no match
    ]
    bad = [{"id": "r2", "prompt": to_prompt(r2), "completion": ans("repaired", "span.cost")}]   # broken
    p = tmp_path / "adapted.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in recs + bad) + "\n", encoding="utf-8")
    table = read_table(p)
    kept, rep = run(table, ROWS, full_page, {"prompt": "prompt", "completion": "completion", "id": "id"})
    assert [k[0].id for k in kept] == ["r1", "r2", "r3"]
    assert rep["rejected_by_reason"] == {"duplicate_of_earlier_row": 2, "unknown_id_and_no_match": 1}
    assert rep["matched_by"] == {"id": 2, "labels": 1}

    # same rows as a CSV inside a .tar.gz (the Parquet download is also a tar; Parquet itself needs pyarrow)
    import csv
    c = tmp_path / "part-0.csv"
    with c.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "prompt", "completion"])
        w.writeheader()
        w.writerows(recs[:3])
    t = tmp_path / "adapted.tar.gz"
    with tarfile.open(t, "w:gz") as tf:
        tf.add(c, arcname="shards/part-0.csv")
    assert [x["id"] for x in read_table(t)] == ["r1", "r2", ""]
    assert extract_snippet(to_prompt(r1)) == SNIP
