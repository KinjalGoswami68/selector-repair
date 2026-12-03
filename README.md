# selector-repair

A dataset and a small fine-tuned open-weight model that repair broken web-scraper CSS selectors
after a website redesign. Given the old selector, what it returns now, the last known good value,
and a pruned HTML snippet of the new page, the model answers with JSON:

```json
{"status": "repaired", "selector": "span.cost-x9f2"}
{"status": "gone", "selector": null}
```

Built for the Adaption "Adaptive Intelligence Challenge" (Dec 2026). Work in progress.

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -v
```

## Status
- Milestone 1 (judge, HTML pruner, row schema, tests): done.
- Dataset, model, baselines and results: not yet built.
