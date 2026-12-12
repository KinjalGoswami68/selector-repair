---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
pipeline_tag: text-generation
datasets:
- Kinjalgoswami/selector-repair
language: [en, de, hi, es, it]
tags: [web-scraping, css-selectors, lora]
---

# selector-repair: Qwen3.5-4B LoRA that fixes broken scraper selectors

Give it a field name, the CSS selector that broke after a site redesign, the last value it scraped, and the new
page; it answers with a new selector, or says the field is gone.

## Results at a glance

| frozen test set | base Qwen3.5-4B | base + the same verify-and-pick | this model + verify-and-pick (shipped) |
|---|---|---|---|
| synthetic redesigns of 16 unseen sites (test_swde_v1 accuracy) | 139/327 (42.5%) | 181/327 (55.4%) | **247/327 (75.5%)** |
| invents a selector when the field is gone (false-repair rate on gone rows, test_swde_v1) | 64% | 43% | **6%** |
| real redesigns, 12 sites, 5 languages (test_real_v1 accuracy) | 142/169 (84.0%) | 147/169 (87.0%) | **148/169 (87.6%)** |

On real redesigns the tuned model is level with the base model given the same check: 148/169 against 147/169.
German is worse, 23/36 against 30/36, and all 36 German rows come from one site, chefkoch.de.

## Use it

```python
# from a clone of the GitHub repo; needs torch, transformers, peft and a GPU (we used a 16 GB T4, fp16)
import sys; sys.path[:0] = ["src", "demo"]
from drift.heal import heal
from logic import real_model_fn        # Qwen/Qwen3.5-4B + this adapter, top 4 beams

model_fn = real_model_fn()
result = heal(new_page_html, "price", "span.price", "$25.00", model_fn)
if result["verified"]:                 # one element with text on the full page
    price = result["value"]
```

- Dataset (labels and rebuild guide): https://huggingface.co/datasets/Kinjalgoswami/selector-repair
- Code, evaluation and `heal()`: https://github.com/KinjalGoswami68/selector-repair
- Details: [How to use it](#how-to-use-it).

## Built with Adaption

- **What trained the released adapter:** our own `train_export_v2.jsonl` (1,665 rows), uploaded raw as
  selector-repair-train-v2. No row rewritten by Adaptive Data was used for training (0 of its 1,089 rewritten
  prompts that passed our gate are in either training export).
- **Adaptive Data (an audit of our labels):** pilot of 20 rows, then a full run on 1,361 rows. On Adaption's
  rewritten prompts our answers passed our gate on 20 of 20 pilot rows and 1,089 of 1,361 full-run rows (the rest
  had a changed HTML snippet). Adaption's own answers passed on 18 of 20 in the pilot and invented a selector on 61
  of 272 gone rows (22%) in the full run. Adaption's quality grade was not recorded, so it is not reported.
- **Visualize:** showed two gaps in the v1 training set: ratingValue had 6 rows, and only 10 gold selectors were
  attribute selectors, none with `data-*`. v2 added 300 "modernise" rows: attribute golds 10 -> 247 (233 with
  `data-*`), ratingValue 6 -> 12.
- **AutoScientist:** three runs. v1 (1,361 rows, LoRA r 16, 1 epoch) stopped after 1 of 3 iterations, win rate
  0.4875. v2 (the 1,665-row v2 data, LoRA r 32, 2 epochs) used 3 of 3, win rate 0.6222: released. Run 3 trained
  Qwen3.5-9B on the same v2 data (LoRA r 16, 4 epochs), win rate 0.5037; not released (val 108/163 vs 113/163).
- **Verified data:** every training row passed our judge before it was saved (gold matches exactly one element
  with the right text in the snippet and the full page). Rows are rebuilt from labels by
  `scripts/rebuild_dataset.py`; 140 of 140 sampled rows rebuilt byte-identical.

## Limitations (short)

- German real redesigns got worse (23/36 against 30/36 with the same check), all from one site, chefkoch.de.
- Training data is 99.4% English and 94% synthetic redesigns of 2011 SWDE pages.
- ratingValue is rare in training: 12 of 1,665 rows.
- In test_real_v1 the value is unchanged in 137 of 169 rows, which favours text search.
- "Verified" means one real element with text, not the right value; a "gone" answer cannot be verified.

Full list: [Limitations](#limitations).

## How the release was chosen

**Release: v2 with verify-and-pick** (Qwen3.5-4B + LoRA trained on `train_export_v2.jsonl`; the model returns its
top 4 answers and `heal()` keeps the first one that matches exactly one element on the page). v2 was chosen by the
release rule fixed on 10 Dec 2026: the candidate with the best combined val accuracy (val_real_v1 + val_swde_v1,
model alone); ties go to the smaller model; test results never choose the release. Verify-and-pick is used because
v2 + verify beat v2 alone on combined val (137 against 113 of 163). Experiments are frozen as of 11 Dec 2026; the
Qwen3.5-9B runs are under "Other models we tried".

| candidate (model alone) | val_real_v1 | val_swde_v1 | combined val |
|---|---|---|---|
| Qwen3.5-4B, untuned | 40/40 | 35/123 | 75/163 |
| Qwen3.5-4B + LoRA v1 | 40/40 | 40/123 | 80/163 |
| **Qwen3.5-4B + LoRA v2** | 40/40 | 73/123 | **113/163** |

Source: `data/eval/<model>__val_real_v1.json` and `__val_swde_v1.json`.

**What v2 does and does not improve, in plain terms:**
- On synthetic SWDE redesigns it is much better: 211/327 (64.5%) against 139/327 for the untuned model, and it
  wrongly invents a selector on only 6% of gone rows (untuned: 64%).
- **On real redesigns the gain is within 2 rows**: 144/169 against 142/169 for the untuned model. Treat that as
  no clear change, not as an improvement.
- **German got worse**: 18/36 against 27/36 for the untuned model (v1: 14/36). English improved (71/76 against
  61/76). See Limitations.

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
| Qwen3.5-4B + LoRA v1 | 125/169 (74.0%) | 19/32 | 124/161 | 1/8 |
| **Qwen3.5-4B + LoRA v2 (released)** | **144/169 (85.2%)** | 24/32 | 143/161 | 1/8 |
| text search, then untuned Qwen | 143/169 (84.6%) | 27/32 | 140/161 | 3/8 |
| text search, then LoRA v1 | 136/169 (80.5%) | 20/32 | 133/161 | 3/8 |
| **text search, then LoRA v2** | **140/169 (82.8%)** | 24/32 | 137/161 | 3/8 |
| Qwen3.5-4B, untuned + verify-and-pick | 147/169 (87.0%) | 26/32 | 140/161 | 7/8 |
| **LoRA v2 + verify-and-pick (shipped setting)** | **148/169 (87.6%)** | 26/32 | 147/161 | 1/8 |
| text search, then LoRA v2 + verify-and-pick | 142/169 (84.0%) | 26/32 | 139/161 | 3/8 |

**test_swde_v1** (327 synthetic redesigns of 16 SWDE sites never seen in training; English)

| system | accuracy | value changed = yes | loud | silent | gone | false repair on gone rows |
|---|---|---|---|---|---|---|
| keep the old selector | 0/327 (0.0%) | 0/159 | 0/180 | 0/78 | 0/69 | 1.00 |
| text search for the last known value | 186/327 (56.9%) | 31/159 | 90/180 | 36/78 | 60/69 | 0.13 |
| Qwen3.5-4B, untuned | 139/327 (42.5%) | 66/159 | 90/180 | 24/78 | 25/69 | 0.64 |
| Qwen3.5-4B + LoRA v1 | 163/327 (49.8%) | 71/159 | 94/180 | 34/78 | 35/69 | 0.49 |
| **Qwen3.5-4B + LoRA v2 (released)** | **211/327 (64.5%)** | 88/159 | 102/180 | 44/78 | 65/69 | 0.06 |
| text search, then untuned Qwen | 189/327 (57.8%) | 69/159 | 121/180 | 43/78 | 25/69 | 0.64 |
| text search, then LoRA v1 | 203/327 (62.1%) | 74/159 | 120/180 | 49/78 | 34/69 | 0.51 |
| **text search, then LoRA v2** | **246/327 (75.2%)** | 87/159 | 127/180 | 55/78 | 64/69 | 0.07 |
| Qwen3.5-4B, untuned + verify-and-pick | 181/327 (55.4%) | 71/159 | 111/180 | 31/78 | 39/69 | 0.43 |
| **LoRA v2 + verify-and-pick (shipped setting)** | **247/327 (75.5%)** | 98/159 | 133/180 | 49/78 | 65/69 | 0.06 |
| text search, then LoRA v2 + verify-and-pick | 256/327 (78.3%) | 97/159 | 136/180 | 56/78 | 64/69 | 0.07 |

Accuracy by language (test_real_v1)

| system | en (76) | de (36) | hi (31) | es (14) | it (12) |
|---|---|---|---|---|---|
| text search | 57 | 17 | 31 | 14 | 12 |
| Qwen3.5-4B, untuned | 61 | 27 | 29 | 13 | 12 |
| LoRA v1 | 56 | 14 | 30 | 13 | 12 |
| **LoRA v2 (released)** | 71 | **18** | 30 | 13 | 12 |
| text search, then untuned Qwen | 61 | 25 | 31 | 14 | 12 |
| text search, then LoRA v1 | 61 | 18 | 31 | 14 | 12 |
| text search, then LoRA v2 | 61 | 22 | 31 | 14 | 12 |
| untuned + verify-and-pick | 62 | **30** | 30 | 13 | 12 |
| LoRA v2 + verify-and-pick | 68 | 23 | 31 | 14 | 12 |
| text search, then LoRA v2 + verify-and-pick | 61 | 24 | 31 | 14 | 12 |

Verify-and-pick rows: the model's top 4 beams (4 beams, 4 returned, greedy, max 128 new tokens, same prompt), then
the locked pick rule (`scripts/verify_pick.py`, `drift.heal.pick`). The pick was not the top answer on 11 of 169
test_real rows and 44 of 327 test_swde rows for v2 (`data/eval/qwen35_4b_lora_v2_verify_pick_stats.json`). The
combined row's cutoff was tuned on val (0.90). On real redesigns untuned + verify (147) and v2 + verify (148) are 1
row apart; German is best with the untuned model + verify (30/36).

On test_real_v1 the v2 model alone (144) beats "text search, then v2" (140); on test_swde_v1 the combined system is
best (246). Both are reported; neither result was used to choose anything.

Source of every number in these tables: `data/eval/<system>__<set>.json`, produced by `scripts/evaluate.py` and
printed with `scripts/metrics_table.py` (written to `data/eval/locked_metrics.md`).
- "text search, then model": text search answers first; the model is asked only when text search says gone or its
  match similarity is below a cutoff. The cutoff is tuned on the val sets only (0.80 for the untuned model, v1 and
  v2; `data/eval/text_search_then_<model>_cutoff_tuning.json`). The script refuses to tune on test sets.
- Untuned and tuned runs use the same prompts and decoding: Kaggle T4, fp16, greedy, max 128 new tokens, thinking
  off, transformers 5.27.0 (`notebooks/kaggle_tuned_eval/`, `run_info.json` in the Kaggle output).

## How to use it

`drift.heal.heal()` builds the same prompt the model was trained on, calls your model, and then checks the answers
on the full page before you trust them.

Use it with **verify-and-pick**: ask the model for its top 4 answers (beam search) and let `heal()` choose. If the
top answer says "gone", the result is gone. Otherwise `heal()` takes the first answer that is valid CSS and matches
exactly one element with non-empty text on the full page; if none does, it keeps the top answer, marked not
verified. It reads only the page, never the true value. This is the shipped setting because v2 + verify beat v2
alone on combined val (137/163 against 113/163; rule fixed on 10 Dec 2026, see Results for the test rows).

```python
from drift.heal import heal

def model_fn(prompt: str) -> list[str]:
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, return_tensors="pt").to(model.device)
    out = model.generate(**ids, do_sample=False, num_beams=4, num_return_sequences=4, max_new_tokens=128,
                         pad_token_id=tok.pad_token_id)
    n = ids["input_ids"].shape[1]
    return [tok.decode(seq[n:], skip_special_tokens=True) for seq in out]   # 4 replies, best first

result = heal(new_page_html, "price", "span.price", "$25.00", model_fn)
# {"status": "repaired" | "gone" | "invalid_output", "selector": ..., "verified": bool, "reason": ..., "value": ...,
#  "candidate_index": which of the 4 answers was used (0 = top), "candidates": 4}
if result["verified"]:
    price = result["value"]
```

`tok` and `model` are Qwen/Qwen3.5-4B with this adapter loaded (transformers + peft; the adapter's layer names need
the `model.language_model.` -> `model.` rename, see `demo/logic.py`). A `model_fn` that returns one string also
works: then there is nothing to pick from and the single answer is checked as before. A complete runnable version
is `demo/logic.py` (`make_beam_model_fn`).

Prompt and output format: one user message (`drift.prompt`, template v1) with the field, old selector, what it
returns now, the last known value and a pruned HTML snippet of at most 6,000 characters. The answer is JSON only:
`{"status": "repaired", "selector": "<css>"}` or `{"status": "gone", "selector": null}`.

## Training

- **v2 adapter (released):** LoRA r 32, alpha 64, dropout 0.05, all 7 linear projections; 2 epochs,
  learning rate 5e-5 with a cosine schedule (warmup 3%, minimum 10% of the peak), batch size 8, loss on completions
  only. Trained by Adaption AutoScientist (run feb9e7a8-b80f-43a3-97c5-dd94b69a07d7, 09:24-10:31 UTC on 10 Dec
  2026), which used all 3 allowed iterations. Its own best win rate was 0.6222 against a target of 0.7; that is
  AutoScientist's metric, not ours. Source: the run record from the AutoScientist API (`autoscientist.get`), also
  written to `data/rows/train_v2_report.md` by the watcher.
- **v2 training data:** `train_export_v2.jsonl`, 1,665 rows. By source: 1,566 synthetic SWDE redesigns (300 of
  them with the "modernise" redesign, see Adaption tools used), 52 real Wayback redesigns, 47 synthetic changes on
  cached modern pages. Case mix: 914 loud, 416 silent, 335 gone (54.9/25.0/20.1%). Path-style golds 45.0% after the
  seeded cap. Source: `data/rows/train_export_v2_report.json`.
- v1 adapter (superseded, reported for comparison): LoRA r 16, alpha 32, dropout 0, 1 epoch, run
  aed3b01f-773d-4dc6-978d-f11d50cfd81e, stopped after 1 of 3 iterations (win rate 0.4875, no reason given by the
  API), trained on `train_export_v1.jsonl` (1,361 rows). Source: `data/rows/train_v1_report.md`.
- Both adapter configs name `togethercomputer/Qwen3.5-4B` as their base; see Data sources and licences.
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

## Other models we tried (chosen by nobody)

Qwen3.5-9B, untuned and with a LoRA trained by AutoScientist on the same v2 data (run
542bfe7d-7542-4773-ab47-2a8a5b6e5f9d: 3 of 3 iterations, win rate 0.5037 vs target 0.7; LoRA r 16, alpha 32,
4 epochs, lr 8e-5). Evaluated on Kaggle with 2 T4 GPUs, fp16, greedy decoding, the same prompts as the 4B runs.
Neither is released: on combined val the tuned 9B scores 108/163 and the untuned 9B 99/163, both below v2 4B
(113/163), and the release rule uses val only.

| model (alone, greedy) | val combined | test_real_v1 | test_swde_v1 | German (test_real) | gone false repair (swde) |
|---|---|---|---|---|---|
| Qwen3.5-4B, untuned | 75/163 | 142/169 (84.0%) | 139/327 (42.5%) | 27/36 | 0.64 |
| Qwen3.5-4B + LoRA v2 (released) | 113/163 | 144/169 (85.2%) | 211/327 (64.5%) | 18/36 | 0.06 |
| Qwen3.5-9B, untuned | 99/163 | **155/169 (91.7%)** | 166/327 (50.8%) | **32/36** | 0.52 |
| Qwen3.5-9B + LoRA (v2 data) | 108/163 | 149/169 (88.2%) | 210/327 (64.2%) | 21/36 | 0.04 |

Source: `data/eval/qwen35_9b_untuned__<set>.json`, `data/eval/qwen35_9b_lora_v2__<set>.json`.

What this shows, stated plainly:
- **The untuned 9B is the best model we have on real redesigns**: 155/169 on test_real_v1, and 32/36 on German
  pages. We do not release it because the release is chosen on val, where it scores lower.
- **Fine-tuning helped synthetic redesigns and gone rows at both sizes**: SWDE accuracy 139 -> 211 (4B) and
  166 -> 210 (9B); wrongly repaired gone rows 64% -> 6% (4B) and 52% -> 4% (9B).
- **Fine-tuning hurt German at both sizes**: 27 -> 18 of 36 (4B) and 32 -> 21 of 36 (9B). On all real redesigns it
  cost the 9B 6 rows (155 -> 149); for the 4B the total moved by +2 rows (142 -> 144), which is no clear change.
- **Likely reason** (not tested): the training data is 99.4% English (1,655 of 1,665 rows) and 94% comes from
  SWDE, US sites from about 2011, while test_real_v1 is real 2024-2026 pages in 5 languages, 45% English.
- **Next step:** training data from modern, multilingual pages.

## Limitations

- **German real redesigns got worse.** On test_real_v1, v2 gets 18 of 36 German rows against 27 of 36 for the
  untuned model (v1: 14). English rose from 61 to 71 of 76, so the total moved by only 2 rows (142 -> 144): the
  real-redesign gain is within 2 rows and should not be read as a real improvement. **All 36 German rows come from
  one site, chefkoch.de** (12 rows each for author, name and ratingValue), so this measures one German site, not
  German pages in general. If you scrape German sites, test the untuned model and this adapter on your own pages
  first.
- **Mostly English training.** 99.4% of v2 training rows are English (1,655 of 1,665; hi 8, ru 2) and 94% are
  SWDE, while test_real_v1 is 45% English. Source: `data/rows/train_export_v2_report.json`.
- **Ratings are rare.** ratingValue has 6 training rows in v1 and 12 of 1,665 in v2. Source:
  `data/rows/train_export_v2_report.json`.
- **Real test values mostly did not change.** In test_real_v1 the value is unchanged in 137 of 169 rows, which
  favours text search. The value_changed = yes column is the harder slice.
- **"Verified" means one real element, not the right value.** heal() checks that the selector is valid and
  matches exactly one element with non-empty text. It cannot know the current true value.
- **"Gone" answers cannot be verified.** A page cannot prove a field is absent, so heal() never marks a gone
  answer verified. On test_swde_v1 the untuned model wrongly repairs 64% of gone rows, v2 6%.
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
  - none of these rewritten rows were used for training: both adapters were trained on our own exports, uploaded
    raw (v1: `train_export_v1.jsonl`, v2: `train_export_v2.jsonl`); 0 of the 1,089 rewritten prompts are in
    either export. Adaptive Data served as an audit of our labels.
- **Visualize** on the v1 training set found two gaps. ratingValue had only 6 rows. Only 10 gold selectors (under
  1%) were attribute selectors, and none used a `data-*` attribute, although modern sites rely on them. Training
  data v2 (`train_export_v2.jsonl`, 1,665 rows) added 300 rows with a "modernise" redesign: hashed class names
  plus `data-testid` attributes, so the gold must be an attribute selector. That brought attribute golds from 10 to
  247 (233 with `data-*`). The cached pages gave only 6 more rating rows, so ratingValue went from 6 to 12.
  Sources: `data/rows/train_export_v1_report.json`, `data/rows/train_export_v2_report.json`. **The release
  candidate adapter was trained on v2** (uploaded raw as selector-repair-train-v2).
- **AutoScientist** trained the adapters (see Training).

## Data sources and licences

- **This adapter: Apache-2.0.** The code (selector-repair repository): Apache-2.0. The dataset labels: CC-BY-4.0
  (see the dataset card).
- Base model: Qwen/Qwen3.5-4B, licence Apache-2.0 according to its Hugging Face page (API metadata, checked 11 Dec
  2026).
- SWDE (Hao et al., SIGIR 2011), from the GitHub mirror github.com/woailaosang/swde at commit
  e9b60dbbcb899d70e813e8b899b84e3540d540da. The mirror's CodePlex metadata names the Microsoft Reciprocal
  License. This release does not redistribute SWDE pages.
- Real pairs: public pages from the Internet Archive's Wayback Machine. Page content belongs to its owners and is
  not redistributed; the dataset gives only URLs and Wayback timestamps.
- **Base model as named by the adapter:** the adapter's `adapter_config.json` gives `base_model_name_or_path:
  togethercomputer/Qwen3.5-4B` (AutoScientist's training copy), not `Qwen/Qwen3.5-4B`. That repository is not
  public (Hugging Face API: 401, checked 10 Dec 2026), so we could not compare its weights with Qwen/Qwen3.5-4B.
  Our evaluation loads the adapter on Qwen/Qwen3.5-4B. The adapter was trained on the multimodal Qwen3.5 wrapper
  (layer names `model.language_model.layers.N`), so the eval notebook renames them to `model.layers.N`; for both v1
  and v2 all 256 LoRA tensors load and every lora_B is non-zero (run_info.json of each Kaggle eval).
