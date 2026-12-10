r"""heal() with a fake model: no weights, no network. Run: .venv\Scripts\python examples\heal_example.py"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from drift.heal import heal

page = '<html><body><h1 class="title">Blue Shirt</h1><span class="cost">$25</span></body></html>'
def fake_model(prompt: str) -> str:          # swap in any function: prompt text in, reply text out
    return '{"status": "repaired", "selector": "span.cost"}'

print(heal(page, "price", "span.price", "$20", fake_model))
