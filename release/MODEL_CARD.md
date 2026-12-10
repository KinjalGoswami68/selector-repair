---
# DRAFT, not published. Owner to fill: license, repo id, base_model licence check.
base_model: Qwen/Qwen3.5-4B
library_name: peft
tags: [web-scraping, css-selectors, lora]
---

# selector-repair: Qwen3.5-4B LoRA that fixes broken scraper selectors

Give it a field name, the CSS selector that broke after a site redesign, the last value it scraped, and the new
page; it answers with a new selector, or says the field is gone.

## Results (locked metrics)

The metrics were fixed on 9 Dec 2026, before any model result existed. The two test sets are always reported
separately, never pooled. A prediction passes if its selector's FIRST match on the full redesigned page gives the
current value; on a gone row only a "gone" answer passes.

**test_real_v1** (169 real redesigns from the Wayback Machine, 12 sites, 5 languages; it has no gone rows)

| system | accuracy | value changed = yes | loud | silent |
|---|---|---|---|---|
| keep the old selector | 0/169 (0.0%) | 0/32 | 0/161 | 0/8 |
| text search for the last known value | 131/169 (77.5%) | 15/32 | 128/161 | 3/8 |
| Qwen3.5-4B, untuned | 142/169 (84.0%) | 26/32 | 138/161 | 4/8 |
| **Qwen3.5-4B + this LoRA (v1)** | _pending_ | _pending_ | _pending_ | _pending_ |
| text search, then untuned Qwen | 143/169 (84.6%) | 27/32 | 140/161 | 3/8 |
| **text search, then this LoRA** | _pending_ | _pending_ | _pending_ | _pending_ |

**test_swde_v1** (327 synthetic redesigns of 16 SWDE sites never seen in training; English)

| system | accuracy | value changed = yes | loud | silent | gone | false repair on gone rows |
|---|---|---|---|---|---|---|
| keep the old selector | 0/327 (0.0%) | 0/159 | 0/180 | 0/78 | 0/69 | 1.00 |
| text search for the last known value | 186/327 (56.9%) | 31/159 | 90/180 | 36/78 | 60/69 | 0.13 |
| Qwen3.5-4B, untuned | 139/327 (42.5%) | 66/159 | 90/180 | 24/78 | 25/69 | 0.64 |
| **Qwen3.5-4B + this LoRA (v1)** | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| text search, then untuned Qwen | 189/327 (57.8%) | 69/159 | 121/180 | 43/78 | 25/69 | 0.64 |
| **text search, then this LoRA** | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

Accuracy by language (test_real_v1)

| system | en (76) | de (36) | hi (31) | es (14) | it (12) |
|---|---|---|---|---|---|
| text search | 57 | 17 | 31 | 14 | 12 |
| Qwen3.5-4B, untuned | 61 | 27 | 29 | 13 | 12 |
| **this LoRA (v1)** | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| text search, then untuned Qwen | 61 | 25 | 31 | 14 | 12 |

Source of every number in these tables: `data/eval/<system>__<set>.json`, produced by `scripts/evaluate.py` and
printed with `scripts/metrics_table.py` (written to `data/eval/locked_metrics.md`).
- "text search, then model": text search answers first; the model is asked only when text search says gone or its
  match similarity is below a cutoff. The cutoff is tuned on the val sets only (0.80 for the untuned model;
  `data/eval/text_search_then_qwen35_4b_untuned_cutoff_tuning.json`). The script refuses to tune on test sets.
- Untuned and tuned runs use the same prompts and decoding: Kaggle T4, fp16, greedy, max 128 new tokens, thinking
  off, transformers 5.27.0 (`notebooks/kaggle_tuned_eval/`, `run_info.json` in the Kaggle output).

## How to use it

`drift.heal.heal()` builds the same prompt the model was trained on, calls your model, and then checks the answer
on the full page before you trust it.

```python
from drift.heal import heal

def model_fn(prompt: str) -> str:
    ...  # call the model (transformers + peft, an API, anything): prompt text in, reply text out

result = heal(new_page_html, "price", "span.price", "$25.00", model_fn)
# {"status": "repaired" | "gone" | "invalid_output", "selector": ..., "verified": bool, "reason": ..., "value": ...}
if result["verified"]:
    price = result["value"]
```

Prompt and output format: one user message (`drift.prompt`, template v1) with the field, old selector, what it
returns now, the last known value and a pruned HTML snippet of at most 6,000 characters. The answer is JSON only:
`{"status": "repaired", "selector": "<css>"}` or `{"status": "gone", "selector": null}`.

## Training

- Adapter: LoRA r 16, alpha 32, dropout 0, all 7 linear projections; 1 epoch, learning rate 5e-5 with a cosine
  schedule, loss on completions only. Trained by Adaption AutoScientist (run aed3b01f-773d-4dc6-978d-f11d50cfd81e),
  which stopped after 1 of 3 allowed iterations. Its own win rate was 0.4875 against a target of 0.7. That is
  AutoScientist's metric, not ours, and the API gives no reason for the early stop. Source:
  `data/rows/train_v1_report.md`.
  The adapter config names `togethercomputer/Qwen3.5-4B` as its base; see Data sources and licences.
- Training data: `train_export_v1.jsonl`, 1,361 rows. By source: 1,268 synthetic SWDE redesigns, 52 real Wayback
  redesigns, 41 synthetic changes applied to cached modern pages. Case mix: 55.0% loud, 25.0% silent, 20.0% gone.
  Source: `data/rows/train_export_v1_report.json`.
- Every training row passed the judge before it was saved: the gold selector matches exactly one element, with
  the right text, in both the snippet and the full page. Synthetic golds must also work on at least 80% of up to
  10 sibling pages that got the same redesign. Gold = the shortest selector that passes, and hashed class names
  are never used.
- Sites are split by website: no test site appears in training.

## How the test sets were built

- **test_swde_v1** (327 rows): 2 test sites per SWDE vertical (16 sites, seeded split). Each row gets a seeded
  "recipe": 1 breaking change plus 0-3 noise changes. Loud = the old selector matches nothing, silent = it matches
  the wrong thing, gone = the field was removed. In 159 of 327 rows the current value differs from the last known
  value, so searching for the old text is not enough. Sources: `data/rows/test_swde_v1.jsonl`,
  `data/rows/swde_v1_report.json`.
- **test_real_v1** (169 rows): pairs of real archived pages (an older and a 2024-2026 capture) from 12 sites in
  English, German, Hindi, Spanish and Italian. Labels come from the page's structured data (JSON-LD, microdata),
  located in the HTML under fixed rules. At most 12 rows per (site, field), seeded. 3 noisy (site, field) labels
  were dropped. Source: `data/rows/manifest.json`.
- The snippet window is chosen only from clues available at inference time (field, old selector, last known
  value). Rows where the true target fell outside the snippet stay in the test sets and count as failures: 4 in
  test_real_v1, 27 in test_swde_v1.
- Both sets are frozen with sha256 hashes in `data/rows/manifest.json` and were never used to choose data,
  prompts or thresholds. All tuning used val_real_v1 (40 rows) and val_swde_v1 (123 rows).

## Limitations

- **Mostly English training.** 98% of training rows are English (1,351 of 1,361) and 93% are SWDE, while
  test_real_v1 is 45% English. Source: `data/rows/train_export_v1_report.json`.
- **Ratings are rare.** ratingValue has 6 training rows in v1 and 12 of 1,665 in v2. Source:
  `data/rows/train_export_v2_report.json`.
- **Real test values mostly did not change.** In test_real_v1 the value is unchanged in 137 of 169 rows, which
  favours text search. The value_changed = yes column is the harder slice.
- **"Verified" means one real element, not the right value.** heal() checks that the selector is valid and
  matches exactly one element with non-empty text. It cannot know the current true value.
- **"Gone" answers cannot be verified.** A page cannot prove a field is absent, so heal() never marks a gone
  answer verified. The untuned model wrongly repairs 64% of gone rows on test_swde_v1.
- SWDE pages are US English sites from about 2011. test_real_v1 has no gone rows, because removals cannot be
  confirmed automatically on real pages.

## Adaption tools used

- **Adaptive Data pilot** (20 rows, prompt rephrasing off): Adaption returned its own answers too. Our gate kept
  18 and rejected 2: 1 failed the sibling check, 1 gave a selector on a gone row (`data/rows/adaption_pilot_20_gated_report.json`).
  With Adaption's prompt and OUR answer, 20 of 20 passed (`data/rows/adaption_pilot_20_ours_report.json`).
- **Adaptive Data full run** (1,361 rows, rephrasing on, `data/rows/adapted_v1_report.md`):
  - with Adaption's reworded prompt and OUR answer, 1,089 of 1,361 rows passed (`data/rows/train_adapted_v1_report.json`);
    262 failed because the HTML snippet was changed, 6 lost inputs, 4 had no findable snippet;
  - Adaption's own answers, scored by the same gate: it **invented a selector on 61 of 272 gone rows (22%)** and
    changed 83% of selectors on repaired rows (904 of 1,089). Its selectors were longer (median 26 characters vs
    our 16). 310 of 1,361 were rejected, 106 of them for hashed class names
    (`data/rows/train_export_v1_theirs_report.json`);
  - so the adapter trains on our own verified answers, never on Adaption's.
- **Visualize** on the v1 training set found two gaps. ratingValue had only 6 rows. Only 10 gold selectors (under
  1%) were attribute selectors, and none used a `data-*` attribute, although modern sites rely on them. Training
  data v2 (`train_export_v2.jsonl`, 1,665 rows) added 300 rows with a "modernise" redesign: hashed class names
  plus `data-testid` attributes, so the gold must be an attribute selector. That brought attribute golds from 10 to
  247 (233 with `data-*`). The cached pages gave only 6 more rating rows, so ratingValue went from 6 to 12.
  Sources: `data/rows/train_export_v1_report.json`, `data/rows/train_export_v2_report.json`. **The released adapter
  was trained on v1.** v2 is uploaded to Adaption but has not been trained on.
- **AutoScientist** trained the adapter (see Training).

## Data sources and licences

- SWDE (Hao et al., SIGIR 2011), from the GitHub mirror github.com/woailaosang/swde at commit
  e9b60dbbcb899d70e813e8b899b84e3540d540da. The mirror's CodePlex metadata names the Microsoft Reciprocal
  License. _Owner: decide what this allows and state the licence here._
- Real pairs: public pages from the Internet Archive's Wayback Machine. _Owner: decide the wording._
- Base model: Qwen/Qwen3.5-4B. _Owner: copy its licence from its Hugging Face page._
- **Base model as named by the adapter:** the adapter's `adapter_config.json` gives `base_model_name_or_path:
  togethercomputer/Qwen3.5-4B` (AutoScientist's training copy), not `Qwen/Qwen3.5-4B`. That repository is not
  public (Hugging Face API: 401, checked 10 Dec 2026), so we could not compare its weights with Qwen/Qwen3.5-4B.
  Our evaluation loads the adapter on Qwen/Qwen3.5-4B. The adapter was trained on the multimodal Qwen3.5 wrapper
  (layer names `model.language_model.layers.N`), so the eval notebook renames them to `model.layers.N`; all 256
  LoRA tensors load and every lora_B is non-zero (run_info.json of the Kaggle eval).
