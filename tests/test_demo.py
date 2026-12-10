"""demo/logic.py with the fake model: no Gradio, no weights, no network."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demo"))
import logic  # noqa: E402


def test_example_is_repaired_and_verified(monkeypatch):
    monkeypatch.delenv("SELECTOR_REPAIR_MODEL", raising=False)
    who, r = logic.run(**logic.EXAMPLE)
    assert who.startswith("FAKE")
    assert r["status"] == "repaired" and r["verified"] and r["value"] == "$25.00"
    assert r["selector"] == '[data-testid="product-price"]'


def test_missing_value_gives_unverified_gone(monkeypatch):
    monkeypatch.delenv("SELECTOR_REPAIR_MODEL", raising=False)
    _, r = logic.run(logic.EXAMPLE_HTML, "price", "span.price", "$99.99")
    assert r["status"] == "gone" and r["verified"] is False and r["selector"] is None


def test_path_fallback_selector_is_checked(monkeypatch):
    monkeypatch.delenv("SELECTOR_REPAIR_MODEL", raising=False)
    html = "<html><body><div><p>a</p><p>Blue</p></div></body></html>"
    _, r = logic.run(html, "name", ".name", "Blue")
    assert r["verified"] and r["value"] == "Blue"


def test_demo_does_not_import_heavy_libraries():
    assert "torch" not in sys.modules and "transformers" not in sys.modules and "gradio" not in sys.modules
