import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from export_train import cap_path  # noqa: E402


def rows():
    rs = [NS(id=f"s{i}", old_selector_style="path", source="swde-synthetic") for i in range(60)]
    rs += [NS(id=f"w{i}", old_selector_style="path", source="wayback") for i in range(10)]
    rs += [NS(id=f"c{i}", old_selector_style="class", source="swde-synthetic") for i in range(30)]
    return rs


def test_cap_reached_with_fewest_drops_and_only_swde():
    out, k = cap_path(rows(), 0.45, 7)
    n_path = sum(r.old_selector_style == "path" for r in out)
    assert n_path <= 0.45 * len(out)
    assert (n_path + 1) > 0.45 * (len(out) + 1)          # one drop fewer would break the cap
    assert all(r.id.startswith("w") for r in out if r.source == "wayback") and sum(r.source == "wayback" for r in out) == 10
    assert k == 100 - len(out)


def test_cap_is_seeded_and_noop_when_under():
    a, _ = cap_path(rows(), 0.45, 7)
    b, _ = cap_path(rows(), 0.45, 7)
    assert [r.id for r in a] == [r.id for r in b]
    few = [NS(id="a", old_selector_style="class", source="swde-synthetic")]
    assert cap_path(few, 0.45, 1) == (few, 0)
