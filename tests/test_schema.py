import pytest

from drift.schema import Row, read_jsonl, validate, write_jsonl

SNIPPET = '<div class="item"><span class="cost-x9f2">₹549</span><span class="mrp">₹999</span></div>'


def make_row(**overrides) -> Row:
    base = dict(
        id="t-1", source="test", site="example.com", lang="en", field="price",
        old_selector="span.price", case_type="loud", returned_value=None,
        last_known_value="₹499", true_value="₹549", html_snippet=SNIPPET,
        gold_status="repaired", gold_selector="span.cost-x9f2",
        change_types=["class_rename", "value_change"], split="train",
    )
    base.update(overrides)
    return Row(**base)


def test_valid_loud_row():
    assert validate(make_row()) == []


def test_repaired_row_with_wrong_gold_selector_is_rejected():
    assert validate(make_row(gold_selector="span.mrp"))  # extracts ₹999, not ₹549
    assert validate(make_row(gold_selector="span["))     # invalid selector
    assert validate(make_row(gold_selector="span"))      # matches two elements


def test_silent_row():
    row = make_row(case_type="silent", old_selector="span.mrp", returned_value="₹999")
    assert validate(row) == []
    # a "silent" row whose old selector still returns the right value is not broken at all
    assert validate(make_row(case_type="silent", returned_value="₹549"))


def test_gone_row():
    snippet = '<div class="item"><h1>Shirt</h1></div>'
    row = make_row(case_type="gone", gold_status="gone", gold_selector=None, html_snippet=snippet)
    assert validate(row) == []
    # if the value is still on the page, the field is not really gone
    assert validate(make_row(case_type="gone", gold_status="gone", gold_selector=None))
    # a gone row must not carry an invented selector
    assert validate(make_row(case_type="gone", gold_status="gone", gold_selector="h1", html_snippet=snippet))


def test_jsonl_round_trip_with_hindi(tmp_path):
    rows = [make_row(), make_row(id="t-2", lang="hi", true_value="₹५४९",
                                 html_snippet='<p class="m">₹५४९</p>', gold_selector="p.m")]
    path = tmp_path / "rows.jsonl"
    assert write_jsonl(rows, path) == 2
    assert list(read_jsonl(path)) == rows
    assert "₹५४९" in path.read_text(encoding="utf-8")  # stored as real text, not \u escapes


def test_write_refuses_invalid_rows(tmp_path):
    path = tmp_path / "rows.jsonl"
    with pytest.raises(ValueError):
        write_jsonl([make_row(), make_row(id="bad", gold_selector="span.mrp")], path)
    assert not path.exists()  # nothing written, not even the valid row


FULL_PAGE = SNIPPET + '<footer><span class="cost-x9f2">₹549</span></footer>'


def test_validate_with_full_page_drops_snippet_only_gold():
    row = make_row()                       # gold "span.cost-x9f2" is unique in SNIPPET only
    assert validate(row) == []
    assert validate(row, FULL_PAGE) == ["gold_fails_full_page"]
    assert validate(make_row(gold_selector="div.item span.cost-x9f2"), FULL_PAGE) == []


def test_gate_counts_rejections_by_reason():
    from drift.schema import Gate
    gate = Gate()
    gone_snippet = '<div class="item"><h1>Shirt</h1></div>'
    assert gate.admit(make_row(gold_selector="div.item span.cost-x9f2"), FULL_PAGE) is True
    assert gate.admit(make_row(), FULL_PAGE) is False                                   # full page
    assert gate.admit(make_row(gold_selector="span.mrp"), FULL_PAGE) is False           # wrong value
    assert gate.admit(make_row(case_type="gone", gold_status="gone", gold_selector=None,
                               html_snippet=gone_snippet), gone_snippet + "<p>₹549</p>") is False
    s = gate.summary()
    assert (s["seen"], s["accepted"], s["rejected_rows"]) == (4, 1, 3)
    assert s["yield"] == 0.25
    assert s["rejections_by_reason"] == {
        "gold_fails_full_page": 2,   # span.mrp also fails the full page, so it counts there too
        "gold_fails_snippet": 1,
        "gone_value_in_full_page": 1,
    }
