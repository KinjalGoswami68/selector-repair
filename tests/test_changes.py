import json

from conftest import page_html
from drift.changes import apply_recipe, hashed_name, make_row_recipe, make_site_recipe, nth_depths, observed_case
from drift.judge import normalise
from drift.selectors import MARKER, looks_hashed

HTML = page_html(3)
PRICE = "$121.39"


def run(break_op, noise=(), value_change=None, old=".price", case="loud"):
    recipe = {"case": case, "break": break_op, "noise": list(noise), "value_change": value_change}
    page = apply_recipe(HTML, PRICE, recipe)
    assert MARKER not in page.html
    return page, observed_case(old, page)


def test_rename_class_is_loud():
    page, (case, returned) = run({"op": "rename_class", "from": "price", "to": "css-ab12cd"})
    assert (case, returned) == ("loud", None)
    assert page.true_value == PRICE


def test_swap_tag_and_wrapper_break_path_selectors():
    old = "#main > div > table > tbody > tr > td.price"
    _, (case, _) = run({"op": "swap_tag", "depth": 0, "to": "th"}, old=old)
    assert case == "loud"
    _, (case, _) = run({"op": "insert_wrapper", "depth": 3, "class": "w"}, old=old)
    assert case == "loud"


def test_decoy_is_silent_and_comes_first():
    page, (case, returned) = run({"op": "insert_decoy", "depth": 1, "wrapper_class": None, "text": "$1.00",
                                  "donor_page": "0001"}, case="silent")
    assert (case, returned) == ("silent", "$1.00")
    assert page.true_value == PRICE


def test_move_token_and_swap_siblings_are_silent():
    _, (case, returned) = run({"op": "move_token", "kind": "class", "name": "price", "value": None, "to": "prev",
                               "replacement": "amount"}, case="silent")
    assert (case, returned) == ("silent", "Price:")
    _, (case, returned) = run({"op": "swap_siblings", "depth": 1, "with": "next"},
                              old="table > tbody > tr:nth-child(1) > td:nth-child(2)", case="silent")
    assert (case, returned) == ("silent", "Kodak")


def test_remove_field_is_gone_and_value_absent():
    page, (case, _) = run({"op": "remove_field", "depth": 0}, case="gone")
    assert case == "gone" and page.target is None
    assert PRICE not in normalise(page.tree.root.text(deep=True))


def test_value_change_sets_true_value():
    page, (case, _) = run({"op": "rename_class", "from": "price", "to": "p2"},
                          value_change={"donor_page": "0007", "text": "$149.79"})
    assert page.true_value == "$149.79" and case == "loud"


def test_noise_ops_keep_target():
    page, (case, _) = run({"op": "rename_class", "from": "price", "to": "p2"},
                          noise=[{"op": "hash_classes", "map": {"nav": "css-zz11yy"}},
                                 {"op": "add_wrapper", "depth": 3, "class": "w"},
                                 {"op": "reorder_blocks", "depth": 5}])   # depth 4 is now the new wrapper
    assert case == "loud" and page.true_value == PRICE
    assert "css-zz11yy" in page.html and 'class="nav"' not in page.html


def test_recipes_are_deterministic_and_json_roundtrip(weights):
    refs = [(page_html(i), f"${100 + 7 * i}.{i}9", [(f"{j:04d}", f"${100 + 7 * j}.{j}9") for j in range(10) if j != i])
            for i in range(3)]
    a = make_site_recipe("silent", "td.price", refs, 42, weights)
    b = make_site_recipe("silent", "td.price", refs, 42, weights)
    assert a == b and a is not None
    row = make_row_recipe(a, 7, refs[0][1], refs[0][2], weights)
    again = json.loads(json.dumps(row))                       # what a stored row gives back
    assert apply_recipe(refs[0][0], refs[0][1], row).html == apply_recipe(refs[0][0], refs[0][1], again).html


def test_hashed_name_is_stable_and_looks_hashed():
    assert hashed_name(1, "price") == hashed_name(1, "price") != hashed_name(2, "price")
    assert looks_hashed(hashed_name(1, "price"))


def test_insert_sibling_makes_nth_child_land_on_a_copy():
    old = "#main > div > table > tbody > tr:nth-child(1) > td:nth-child(2)"
    assert nth_depths(old) == [0, 1]
    page, (case, returned) = run({"op": "insert_sibling", "depth": 1, "copy": "next"}, old=old, case="silent")
    assert (case, returned) == ("silent", "Kodak")          # the copied Brand row now comes first
    assert page.true_value == PRICE


def test_new_gone_ops_remove_the_value():
    for op in ({"op": "remove_section", "depth": 1}, {"op": "empty_field"}):
        page, (case, returned) = run(op, case="gone")
        assert case == "gone" and PRICE not in normalise(page.tree.root.text(deep=True))
    _, (_, returned) = run({"op": "empty_field"}, case="gone")
    assert returned == ""                                    # the element is still there, but empty
