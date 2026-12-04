import json
from collections import Counter

from drift.build import BuildLog, build_group, load_site, rebuild_page
from drift.judge import check
from drift.prompt import to_completion, to_prompt
from drift.prune import clean_tree, window_many
from drift.schema import Gate, Row, read_jsonl, validate, write_jsonl
from drift.splits import make_splits
from drift.swde import find_sites


def _build(root, weights, case, split="train", budget=800, seed=1, fld="price"):
    info = find_sites(root)[("camera", "synth")]
    pages, gt = load_site("camera", "synth", info)
    gate, log = Gate(), BuildLog()
    rows, used = build_group("camera", "synth", fld, split, pages, gt, [case], weights, gate, log,
                             cap=10, budget=budget, global_seed=seed)
    return rows, used, gate, log


def test_rows_for_each_case_pass_the_gate_and_rebuild(synth_root, weights):
    for case in ("loud", "silent", "gone"):
        rows, used, gate, log = _build(synth_root, weights, case)
        assert used == case and rows, (case, gate.summary(), log.reasons, log.groups)
        for r in rows:
            full = rebuild_page(synth_root, r)              # rebuild rule: (site, page_id, recipe) is enough
            assert validate(r, full) == []
            assert r.seed is not None and r.recipe["case"] == case and r.old_selector_style


def test_build_is_deterministic(synth_root, weights, tmp_path):
    a, *_ = _build(synth_root, weights, "loud")
    b, *_ = _build(synth_root, weights, "loud")
    write_jsonl(a, tmp_path / "a.jsonl")
    write_jsonl(b, tmp_path / "b.jsonl")
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    assert list(read_jsonl(tmp_path / "a.jsonl")) == a


def test_value_changes_and_old_selector_is_one_per_group(synth_root, weights):
    rows, *_ = _build(synth_root, weights, "loud")
    assert len({r.old_selector for r in rows}) == 1
    assert any(r.true_value != r.last_known_value for r in rows)


def test_target_outside_snippet_only_kept_in_test(synth_root, weights):
    # a tiny budget forces some targets out of the snippet
    rows, _, gate, log = _build(synth_root, weights, "loud", split="train", budget=150)
    assert all(r.target_in_snippet for r in rows)
    test_rows, _, gate, log2 = _build(synth_root, weights, "loud", split="test", budget=150)
    if log2.recall["test"][0] < log2.recall["test"][1]:
        assert any(r.target_in_snippet is False for r in test_rows)
    for r in test_rows:
        if r.target_in_snippet is False:
            moved = Row(**{**r.__dict__, "split": "train"})
            assert "target_missing_outside_test" in validate(moved)


def test_window_many_keeps_all_anchors_within_budget():
    html = "<html><body>" + "".join(f"<div class='b{i}'><p>block {i} " + "x" * 80 + "</p></div>" for i in range(40)) + \
           "<div><span id='a1'>ONE</span></div>" + "<p>" + "y" * 900 + "</p>" + \
           "<div><span id='a2'>TWO</span></div></body></html>"
    tree = clean_tree(html)
    anchors = [tree.css_first("#a1"), tree.css_first("#a2")]
    snippet, kept = window_many(tree, anchors, 1200)
    assert "ONE" in snippet and "TWO" in snippet and len(snippet) <= 1200
    assert anchors[0].mem_id in kept and anchors[1].mem_id in kept


def test_window_many_keeps_nth_child_positions():
    html = "<html><body><div id='m'>" + "".join(f"<div><p>filler {i} " + "z" * 300 + "</p></div>" for i in range(12)) + \
           "<div><span>TARGET</span></div></div></body></html>"
    sel = "#m > div:nth-child(13) > span"
    assert check(sel, html, "TARGET")
    tree = clean_tree(html)
    snippet, _ = window_many(tree, [tree.css_first("span")], 900)
    assert len(snippet) <= 900 and "filler 0" not in snippet
    assert check(sel, snippet, "TARGET")          # 12 earlier siblings became <div></div> placeholders


def test_cleaning_keeps_script_positions_for_nth_child():
    html = "<html><body><div id='m'><script>var a = 1;</script><div>no</div><div>YES</div></div></body></html>"
    sel = "#m > div:nth-child(3)"
    assert check(sel, html, "YES")
    tree = clean_tree(html)
    snippet, _ = window_many(tree, [tree.css_first("div#m > div:nth-child(3)")], 10_000)
    assert "var a" not in snippet and check(sel, snippet, "YES")


def test_prompt_hides_answer(synth_root, weights):
    rows, *_ = _build(synth_root, weights, "loud")
    r = next(r for r in rows if r.true_value != r.last_known_value)
    p = to_prompt(r)
    assert r.old_selector in p and r.last_known_value in p and r.field in p
    assert r.gold_selector not in p and r.true_value not in p.split("New page HTML")[0]
    assert json.loads(to_completion(r)) == {"status": "repaired", "selector": r.gold_selector}
    assert check(r.gold_selector, r.html_snippet, r.true_value)


def test_make_splits_rules():
    sites = []
    for v in ("auto", "book"):
        for i in range(10):
            good = 0 if i == 0 else 100
            sites.append({"vertical": v, "site": f"{v}{i}", "fields": {"f": {"unique_innermost": good}}})
    sites[1]["site"] = sites[11]["site"] = "shared"
    out = make_splits({"sites": sites}, seed=3)
    assert out == make_splits({"sites": sites}, seed=3)
    for v in ("auto", "book"):
        c = Counter(out["splits"][v].values())
        assert c == {"train": 7, "val": 1, "test": 2}
        assert out["splits"][v][f"{v}0"] == "train"           # not usable -> never val/test
        assert out["splits"][v]["shared"] == "train"          # domain in two verticals -> train
