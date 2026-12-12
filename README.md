# selector-repair

A small fine-tuned model that fixes web-scraper CSS selectors broken by a site redesign: give it the old selector,
the last value it scraped and the new page, and it returns a new selector, or says the field is gone.

- Model (LoRA adapter for Qwen/Qwen3.5-4B): https://huggingface.co/Kinjalgoswami/selector-repair-qwen35-4b-lora
- Same adapter on Kaggle: https://www.kaggle.com/models/kinjalgoswami12/selector-repair-qwen35-4b-lora
- Dataset (labels, rebuild instructions): https://huggingface.co/datasets/Kinjalgoswami/selector-repair
- Full model card with every result: [release/MODEL_CARD.md](release/MODEL_CARD.md); dataset card:
  [release/DATASET_CARD.md](release/DATASET_CARD.md)

Built for the Adaption "Adaptive Intelligence Challenge" (Dec 2026). The released adapter was trained with Adaption
AutoScientist on our own verified rows (`train_export_v2.jsonl`, uploaded raw). No row rewritten by Adaptive Data was
used for training: Adaptive Data served as an audit of our labels, and Visualize showed two gaps that the v2 data
filled (see the model card).

## Results at a glance

| frozen test set | base Qwen3.5-4B | base + the same verify-and-pick | this model + verify-and-pick (shipped) |
|---|---|---|---|
| synthetic redesigns of 16 unseen sites (test_swde_v1 accuracy) | 139/327 (42.5%) | 181/327 (55.4%) | **247/327 (75.5%)** |
| invents a selector when the field is gone (false-repair rate on gone rows, test_swde_v1) | 64% | 43% | **6%** |
| real redesigns, 12 sites, 5 languages (test_real_v1 accuracy) | 142/169 (84.0%) | 147/169 (87.0%) | **148/169 (87.6%)** |

On real redesigns the tuned model is level with the base model given the same check: 148/169 against 147/169.
German is worse, 23/36 against 30/36, and all 36 German rows come from one site, chefkoch.de.

## What it does

The model answers JSON only:

```json
{"status": "repaired", "selector": "[data-testid=\"product-price\"]"}
{"status": "gone", "selector": null}
```

Three kinds of breakage: **loud** (the old selector matches nothing), **silent** (it still matches, but the wrong
thing) and **gone** (the field was removed; the right answer is "gone", not an invented selector).

## All headline results

Two frozen test sets, always reported separately. A prediction passes if its selector's first match on the full
redesigned page gives the current value; on a gone row only "gone" passes.

| system | test_real_v1 (169 real redesigns, 12 sites, 5 languages) | test_swde_v1 (327 synthetic redesigns, 16 unseen sites) | wrongly repaired gone rows (swde) |
|---|---|---|---|
| keep the old selector | 0/169 (0.0%) | 0/327 (0.0%) | 1.00 |
| text search for the last known value | 131/169 (77.5%) | 186/327 (56.9%) | 0.13 |
| Qwen3.5-4B, untuned | 142/169 (84.0%) | 139/327 (42.5%) | 0.64 |
| Qwen3.5-4B + this LoRA (v2) | 144/169 (85.2%) | 211/327 (64.5%) | 0.06 |
| **v2 + verify-and-pick (the released setting)** | **148/169 (87.6%)** | **247/327 (75.5%)** | **0.06** |
| text search, then v2 + verify-and-pick | 142/169 (84.0%) | 256/327 (78.3%) | 0.07 |

- **Verify-and-pick:** the model returns its top 4 answers (beam search) and `heal()` keeps the first one that is
  valid CSS and matches exactly one element with text on the page. It reads only the page.
- **How the release was chosen:** on validation data only, never on test. v2 had the best combined val accuracy
  (113/163, against 80 for v1 and 75 untuned). Verify-and-pick raised it to 137/163.
- **What improved:** synthetic redesigns, and "gone" fields, where the untuned model invents a selector 64% of the
  time and v2 does so 6% of the time.
- **What did not:** on real redesigns v2 alone is within 2 rows of the untuned model (144 vs 142), and German got
  worse (18/36 vs 27/36). All 36 German test rows come from one site, chefkoch.de. A Qwen3.5-9B we also tried is
  better on real pages untuned (155/169) but was not chosen, because the release is decided on val; see "Other
  models we tried" in the model card.
- The training data is 99.4% English and 94% synthetic redesigns of 2011 pages; the next step is modern,
  multilingual training data.

## Use it: `heal()`

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python examples\heal_example.py          # fake model: no weights, no network
```

`drift.heal.heal(html, field, old_selector, last_known_value, model_fn)` builds the same prompt the model was
trained on, calls `model_fn`, and checks the answer on the full page:

```python
from drift.heal import heal

result = heal(new_page_html, "price", "span.price", "$25.00", model_fn)
# {"status": "repaired" | "gone" | "invalid_output", "selector": ..., "verified": bool, "reason": ...,
#  "value": ..., "candidate_index": which answer was used, "candidates": how many the model gave}
if result["verified"]:
    price = result["value"]
```

`model_fn` takes the prompt text and returns the reply text, or a list of replies (best first) for
verify-and-pick. A ready one for the released model, with the 4-beam settings, is
`demo/logic.py` (`real_model_fn`, `make_beam_model_fn`). It needs `torch`, `transformers`, `peft` and a GPU (we
used a 16 GB T4 in fp16). The adapter was trained on the multimodal Qwen3.5 wrapper, so its layer names need the
`model.language_model.` -> `model.` rename that `real_model_fn` does. `demo/` is also a small Gradio app.

"Verified" means the selector matches exactly one real element with text, not that it is the right field, and a
"gone" answer can never be verified.

## Rebuild the dataset

The dataset publishes labels only (no HTML). Each row names its source page and the exact change applied, and
`scripts/rebuild_dataset.py` rebuilds every row byte for byte. Short version (full steps in
[release/REBUILD.md](release/REBUILD.md)):

```powershell
.venv\Scripts\python scripts\fetch_swde.py --confirm          # SWDE from the pinned mirror, hashes checked
.venv\Scripts\python scripts\extract_swde.py --extract
.venv\Scripts\python scripts\rebuild_dataset.py rebuild --labels <downloaded label folder> --out data\rows --fetch
```

`--fetch` downloads the archived pages from the Wayback Machine (at most 1 request per second, cached). The script
reports how many rows rebuilt identically; our own check rebuilt 140 of 140 sampled rows byte for byte.

## Rerun the evaluation

1. Rebuild the rows into `data/rows/` (above).
2. Baselines (keep the old selector, text search; the text-search threshold is tuned on val only):
   `.venv\Scripts\python scripts\run_baselines.py`
3. Model predictions run on a free Kaggle T4. `scripts/kaggle_package.py --user <you>` writes the prompt files;
   the notebooks in `notebooks/` (untuned, tuned, top-4 beams for verify-and-pick) read them and write
   `preds_*.jsonl`. They use the same prompt, chat template (thinking off), fp16 and max 128 new tokens.
4. Score locally:
   - `scripts/evaluate.py --pred <preds.jsonl> --test data\rows\<set>.jsonl --name <name>` for one-answer runs;
   - `scripts/verify_pick.py --model <name> --sets val_real_v1 val_swde_v1`, then the test sets, for top-4 runs;
   - `scripts/combine_preds.py --model <name>` for "text search, then model" (cutoff tuned on val only);
   - `scripts/metrics_table.py` prints the full results table.

Tests: `.venv\Scripts\python -m pytest -q` (no model, no network; tests that need the local SWDE copy skip
without it).

## Licence

- Code: Apache-2.0 ([LICENSE](LICENSE)). Adapter: Apache-2.0. Base model Qwen/Qwen3.5-4B: Apache-2.0.
- Dataset labels: CC-BY-4.0. Page content belongs to its owners and is not redistributed: neither SWDE pages
  nor archived pages are included anywhere.
- SWDE: Hao et al., SIGIR 2011 (please cite it, see the dataset card).
