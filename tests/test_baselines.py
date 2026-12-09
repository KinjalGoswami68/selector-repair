"""M6 baselines: correct on easy cases, and NO leakage of true_value / gold."""

import inspect
import json

from drift.baselines import keep_old, text_search, text_search_find
from drift.evaluate import aggregate, parse_output
from drift.prompt import VISIBLE, visible
from drift.schema import Row

SNIPPET = ('<html><body><div id="main"><h1 class="t">Paneer Tikka Masala</h1>'
           '<div class="byline"><span class="who">Asha Rao</span></div><p>Cook it slowly.</p></div></body></html>')


def _row(**kw):
    base = dict(id="r1", source="wayback", site="x.com", lang="en", field="author", old_selector=".author-name",
                case_type="loud", returned_value=None, last_known_value="Asha Rao", true_value="Asha Rao",
                html_snippet=SNIPPET, gold_status="repaired", gold_selector=".who")
    base.update(kw)
    return Row(**base)


def test_visible_has_no_answer_fields():
    assert set(VISIBLE) == {"field", "old_selector", "returned_value", "last_known_value", "html_snippet"}
    v = visible(_row())
    for hidden in ("true_value", "gold_selector", "gold_status", "recipe", "split", "case_type"):
        assert hidden not in v


def test_baseline_signatures_take_only_visible_input():
    for fn in (keep_old, text_search, text_search_find):
        assert list(inspect.signature(fn).parameters)[0] == "inp"


def test_text_search_never_reads_answer():
    """Same visible input, different true_value / gold -> identical output (true_value and gold unused)."""
    a = text_search(visible(_row()), 0.6)
    b = text_search(visible(_row(true_value="SOMETHING ELSE", gold_selector="#nope", gold_status="gone",
                                 case_type="gone")), 0.6)
    assert a == b


class _Spy(dict):
    """A visible-input dict that fails the test if anyone asks for an answer key."""
    def __getitem__(self, k):
        assert k in VISIBLE, f"baseline read {k!r}"
        return super().__getitem__(k)

    def get(self, k, default=None):
        assert k in VISIBLE, f"baseline read {k!r}"
        return super().get(k, default)


def test_spy_only_visible_keys_read():
    text_search(_Spy(visible(_row())), 0.6)
    keep_old(_Spy(visible(_row())))


def test_text_search_finds_value_and_answers_gone_when_absent():
    out = json.loads(text_search(visible(_row()), 0.6))
    assert out["status"] == "repaired" and out["selector"] in (".who", "span.who", ".byline span")
    gone = json.loads(text_search(visible(_row(last_known_value="Zubin Mehta")), 0.6))
    assert gone["status"] == "gone"


def test_parse_output_forms():
    assert parse_output('```json\n{"status": "repaired", "selector": ".a"}\n```') == (
        {"status": "repaired", "selector": ".a"}, "ok")
    assert parse_output('Sure! {"status":"gone","selector":null} hope it helps')[0]["status"] == "gone"
    assert parse_output("no idea")[1] == "no_json_object"
    assert parse_output('{"status": "repaired", "selector": ""}')[1] == "repaired_without_selector"
    assert parse_output('{"status": "maybe"}')[1] == "bad_status"


def test_aggregate_false_repair_and_invalid():
    rs = [dict(id="a", case_type="gone", source="swde-synthetic", lang="en", field="f", value_changed="gone_row",
               status="repaired", page_pass=False, page_unique=False, sibling_pass=None),
          dict(id="b", case_type="loud", source="wayback", lang="hi", field="f", value_changed="no",
               status="invalid", page_pass=False, page_unique=False, sibling_pass=None),
          dict(id="c", case_type="loud", source="wayback", lang="hi", field="f", value_changed="yes",
               status="repaired", page_pass=True, page_unique=True, sibling_pass=None)]
    agg = aggregate(rs)
    assert agg["false_repair_rate_on_gone"] == 1.0 and agg["invalid_output_rate"] == round(1 / 3, 4)
    assert agg["overall"]["pass"] == 1 and agg["by_lang"]["hi"]["acc"] == 0.5
