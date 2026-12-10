"""demo/logic.py with the fake model: no Gradio, no weights, no network. The real-model path is tested with small
fake tokenizer/model objects: same generate() settings as the locked verify-and-pick rule, 4 replies returned."""

import json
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
    # the bare "span" (2 matches on the page) is skipped by verify-and-pick: the second answer is used
    assert r["candidate_index"] == 1 and r["candidates"] == 2


def test_missing_value_gives_unverified_gone(monkeypatch):
    monkeypatch.delenv("SELECTOR_REPAIR_MODEL", raising=False)
    _, r = logic.run(logic.EXAMPLE_HTML, "price", "span.price", "$99.99")
    assert r["status"] == "gone" and r["verified"] is False and r["selector"] is None


def test_path_fallback_selector_is_checked(monkeypatch):
    monkeypatch.delenv("SELECTOR_REPAIR_MODEL", raising=False)
    html = "<html><body><div><p>a</p><p>Blue</p></div></body></html>"
    _, r = logic.run(html, "name", ".name", "Blue")
    assert r["verified"] and r["value"] == "Blue" and r["candidate_index"] == 1


def test_beam_settings_match_the_locked_rule():
    assert logic.beam_kwargs(7) == {"do_sample": False, "num_beams": 4, "num_return_sequences": 4,
                                    "max_new_tokens": 128, "pad_token_id": 7}


class _Ids(dict):
    def to(self, device):
        return self


class _Shape:
    def __init__(self, n):
        self.shape = (1, n)


class FakeTok:
    pad_token_id = 0

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking):
        self.calls.append(("template", enable_thinking, add_generation_prompt))
        return "<u>" + msgs[0]["content"]

    def __call__(self, text, return_tensors):
        return _Ids(input_ids=_Shape(3))

    def decode(self, seq, skip_special_tokens):
        return "".join(seq)


class FakeModel:
    device = "cpu"

    def __init__(self, replies):
        self.replies, self.kwargs = replies, None

    def generate(self, **kw):
        self.kwargs = kw
        return [["p", "p", "p", *r] for r in self.replies]       # 3 prompt tokens, then the reply


def test_real_path_returns_four_beams_and_heal_picks():
    page = "<html><body><p class='a'>x</p><p class='a'>y</p><span class='b'>$5</span></body></html>"
    replies = [json.dumps({"status": "repaired", "selector": s}) for s in (".a", ".b", "p", "span")]
    tok, model = FakeTok(), FakeModel(replies)
    fn = logic.make_beam_model_fn(tok, model)
    out = fn("prompt")
    assert out == replies                                         # prompt tokens cut off, 4 replies, best first
    assert model.kwargs["num_beams"] == 4 and model.kwargs["num_return_sequences"] == 4
    assert model.kwargs["do_sample"] is False and model.kwargs["max_new_tokens"] == 128
    assert tok.calls == [("template", False, True)]               # thinking off
    r = logic.heal(page, "price", "span.price", "$5", fn)
    assert r["selector"] == ".b" and r["verified"] and r["candidate_index"] == 1 and r["candidates"] == 4


def test_demo_does_not_import_heavy_libraries():
    assert "torch" not in sys.modules and "transformers" not in sys.modules and "gradio" not in sys.modules
