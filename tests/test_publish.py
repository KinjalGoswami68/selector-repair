"""Publish scripts: licence goes into the card's front matter, draft markers block --confirm. No network."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from publish_hf import card_with_license, draft_markers  # noqa: E402
from publish_kaggle_model import body  # noqa: E402

CARD = "---\nbase_model: Qwen/Qwen3.5-4B\nlicense: old\n---\n\n# Title\n_pending_\n"


def test_license_replaces_the_front_matter_line():
    out = card_with_license(CARD, "apache-2.0")
    assert "license: apache-2.0" in out and "license: old" not in out and out.endswith("_pending_\n")
    assert card_with_license(CARD, None) == CARD
    with pytest.raises(SystemExit):
        card_with_license("# no front matter\n", "mit")


def test_draft_markers_and_kaggle_body():
    assert draft_markers(CARD) == ["_pending_"]
    assert draft_markers("clean card") == []
    assert body(CARD).startswith("# Title")
