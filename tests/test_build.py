import json
from collections import Counter
import random

from drift.build import (BuildLog, Group, OldOption, build_episode, choose_old, load_site, prepare_group,
                         rebuild_page, score_prediction)
from drift.judge import check
from drift.prompt import to_completion, to_prompt
from drift.prune import clean_tree, window_many
from drift.schema import Gate, Row, read_jsonl, validate, write_jsonl
from drift.splits import make_splits
from drift.swde import find_sites


def _episode(root, weights, case, split="train", budget=800, k=0, fld="price"):
    info = find_sites(root)[("camera", "synth")]
    pages, gt = load_site("camera", "synth", info)
    gate, log = Gate(), BuildLog()
    group = prepare_group("camera", "synth", fld, split, pages, gt, weights, log)
    option = choose_old(group, [], random.Random(1), weights, path_allowed=True)
    allowed = {c: weights["break_ops"][c] for c in weights["case_mix"]}
    rows, used = build_episode(group, k, option, [case], allowed, weights, gate, log, budget, 1, set(), 3)
    return rows, used, gate, log


def test_episodes_for_each_case_pass_gate_siblings_and_rebuild(synth_root, weights):
    for case in ("loud", "silent", "gone"):
        rows, used, gate, log = _episode(synth_root, weights, case)
        assert used == case and 1 <= len(rows) <= 3, (case, gate.summary(), log.reasons, log.episodes)
        assert len({r.episode for r in rows}) == 1 and len({r.old_selector for r in rows}) == 1
        assert len({r.gold_selector for r in rows}) == 1                 # one gold per episode here
        for r in rows:
            assert validate(r, rebuild_page(synth_root, r)) == []       # rebuild rule
            assert r.sibling_n >= 5 and r.sibling_pass >= 0.8 and r.page_id not in r.sibling_ids
            assert r.gold_selector is None or len(r.gold_selector) <= 120


def test_score_prediction(synth_root, weights):
    rows, *_ = _episode(synth_root, weights, "loud")
    r = rows[0]
    good = score_prediction(synth_root, r, {"status": "repaired", "selector": r.gold_selector})
    assert good["page_pass"] and good["page_unique"] and good["sibling_pass"] >= 0.8 and good["sibling_n"] == r.sibling_n
    old = score_prediction(synth_root, r, {"status": "repaired", "selector": r.old_selector})
    assert not old["page_pass"] and old["sibling_pass"] == 0.0          # loud: the old selector finds nothing
    assert not score_prediction(synth_root, r, {"status": "gone", "selector": None})["page_pass"]
    gone, *_ = _episode(synth_root, weights, "gone")
    assert score_prediction(synth_root, gone[0], {"status": "gone", "selector": None})["page_pass"]
    assert not score_prediction(synth_root, gone[0], {"status": "repaired", "selector": ".price"})["page_pass"]


def test_build_is_deterministic(synth_root, weights, tmp_path):
    a, *_ = _episode(synth_root, weights, "silent")
    b, *_ = _episode(synth_root, weights, "silent")
    write_jsonl(a, tmp_path / "a.jsonl")
    write_jsonl(b, tmp_path / "b.jsonl")
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    assert list(read_jsonl(tmp_path / "a.jsonl")) == a


def test_choose_old_prefers_non_path_and_respects_path_quota(weights):
    opts = [OldOption("path", "#main > div > span", ["0", "1"]), OldOption("class", ".price", ["0"])]
    g = Group("camera", "synth", "price", "train", {}, {}, opts)
    assert choose_old(g, [], random.Random(0), weights, path_allowed=True).style == "class"
    only_path = Group("camera", "synth", "price", "train", {}, {}, opts[:1])
    assert choose_old(only_path, [], random.Random(0), weights, path_allowed=True).style == "path"
    assert choose_old(only_path, [], random.Random(0), weights, path_allowed=False) is None
    assert choose_old(g, [opts[1]], random.Random(0), weights, path_allowed=True).style == "path"   # class used up


def test_gold_longer_than_120_is_rejected(synth_root, weights):
    rows, *_ = _episode(synth_root, weights, "loud")
    long_gold = Row(**{**rows[0].__dict__, "gold_selector": "div " * 40 + rows[0].gold_selector})
    assert "gold_too_long" in validate(long_gold)


def test_target_outside_snippet_only_kept_in_test(synth_root, weights):
    rows, *_ = _episode(synth_root, weights, "loud", split="train", budget=150)
    assert all(r.target_in_snippet for r in rows)
    test_rows, *_ = _episode(synth_root, weights, "loud", split="test", budget=150)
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
    rows = [r for k in range(4) for r in _episode(synth_root, weights, "loud", k=k)[0]]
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


def test_op_cap_never_blocks_every_op_of_a_case(weights):
    """Regression (batch_002): equal counts used to block all gone ops, starving the gone case."""
    import sys
    from collections import Counter, defaultdict
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from build_rows import allowed_ops
    op = defaultdict(Counter)
    op["gone"].update({"remove_field": 3, "remove_section": 3, "empty_field": 3})
    assert set(allowed_ops(weights, op, Counter(gone=9), 3)["gone"]) == {"remove_field", "remove_section", "empty_field"}
    op["gone"]["remove_field"] = 6
    assert "remove_field" not in allowed_ops(weights, op, Counter(gone=12), 3)["gone"]
    for c in weights["break_ops"]:
        assert allowed_ops(weights, defaultdict(Counter), Counter(), 3)[c]      # never empty


def test_path_quota_uses_rows_built_not_target():
    """Regression (swde_v1): the path cap was checked against --total, so a short build ended at 52.65% path."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from build_rows import path_allowed
    assert not path_allowed(0, 0, 3, 0.45)                 # first episode: 3/3 would be 100% path
    assert path_allowed(42, 100, 3, 0.45)                  # 45/103 = 43.7%
    assert not path_allowed(45, 100, 3, 0.45)              # 48/103 = 46.6%
    assert not path_allowed(716, 1357, 3, 0.45)            # the swde_v1 situation is now refused
    # simulate a build that stops early: share never passes the cap
    path, built = 0, 0
    for _ in range(400):
        use_path = path_allowed(path, built, 3, 0.45)
        path += 3 * use_path
        built += 3
        assert path / built <= 0.45
