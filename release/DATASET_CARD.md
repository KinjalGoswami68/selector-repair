---
license: cc-by-4.0
tags: [web-scraping, css-selectors, html]
pretty_name: selector-repair
---

# selector-repair: repairing scraper CSS selectors after site redesigns

Each row is one broken scraper selector after a site redesign: a field name, the old CSS selector, the last value
scraped before the redesign, and the redesigned page. The answer is a new selector that extracts the field, or
"gone" when the field was removed.

**This repository holds labels only, no HTML.** Page content belongs to its owners and is not redistributed. Each
row says exactly which page it came from and how it was changed, and `scripts/rebuild_dataset.py` (in the
selector-repair code repository) rebuilds every row, including the pruned HTML snippet, from the original pages.
Every rebuilt row can be checked byte for byte against the `row_sha256` stored with its label.

## Files

| file | rows | what |
|---|---|---|
| `train.jsonl` | 1,665 | training rows (v2), train-role sites only: 1,566 synthetic SWDE, 52 real Wayback, 47 synthetic changes on archived modern pages |
| `val_swde_v1.jsonl` | 123 | synthetic redesigns, 6 SWDE val sites |
| `val_real_v1.jsonl` | 40 | real redesigns, goodreads.com and tudogostoso.com.br |
| `test_swde_v1.jsonl` | 327 | synthetic redesigns, 16 SWDE test sites |
| `test_real_v1.jsonl` | 169 | real redesigns, 12 sites, 5 languages (en, de, hi, es, it) |
| `REBUILD.md` | | how to rebuild the full rows |

Splits are by website: no val or test site appears in train. The val and test sets were frozen (sha256) before
any model was evaluated and never used to choose data, prompts or thresholds.

Case types: **loud** = the old selector matches nothing; **silent** = it still matches, but returns the wrong
thing; **gone** = the field was removed, and the right answer is "gone", not an invented selector.
Train mix: loud 914, silent 416, gone 335. Languages in train: English 1,655, Hindi 8, Russian 2.

## Fields (one JSON object per line)

- `id`, `split`, `source` (`swde-synthetic`, `wayback` = real redesign, `wayback_synth` = our change applied to an
  archived modern page), `site`, `lang`, `field`, `case_type`
- `old_selector`, `last_known_value` (what the scraper got before the redesign; the model sees this),
  `true_value` (the value on the new page; used only for scoring, the model never sees it),
  `gold_status` (`repaired` / `gone`), `gold_selector`
- where the page comes from:
  - real rows: `url`, `old_timestamp`, `new_timestamp` (Wayback Machine captures, `YYYYMMDDhhmmss`);
  - SWDE rows: `vertical`, `page_id`, `recipe` (the exact changes), `seed`;
  - wayback_synth rows: `url`, `new_timestamp`, `recipe`, `seed`
- bookkeeping: `change_types`, `old_selector_style`, `gold_style`, `episode`, `sibling_ids`, `sibling_n`,
  `sibling_pass`, `label_rule`, `target_in_snippet` (false = the target fell outside the snippet; such rows are
  kept in test and count as failures)
- `row_sha256`: sha256 of the full original row (with its HTML snippet), to check a rebuild
- Not included, rebuilt from the page: `html_snippet` (pruned HTML, at most 6,000 characters) and
  `returned_value` (what the old selector returns on the new page).

## How rows were made

- **Synthetic (SWDE):** a seeded recipe of 1 breaking change plus 0-3 noise changes is applied to a real 2011 SWDE
  page. Example changes: rename a class, change a tag, insert a decoy, remove the field. v2 adds a "modernise"
  change: hashed CSS-module class names plus `data-testid` attributes.
- **Real (Wayback Machine):** an older and a 2024-2026 archived capture of the same URL. The value comes from the
  page's structured data (JSON-LD or microdata) and is located in the HTML under fixed rules.
- **Answers:** every gold selector matches exactly one element, with the right text, in both the snippet and the
  full page. Synthetic golds must also work on at least 80% of up to 10 sibling pages given the same redesign. The
  gold is the shortest selector that passes. Hashed class names are never used. A gone row is rejected if the value
  still appears anywhere on the page.
- **No answer leakage through the snippet:** the snippet window is chosen only from inference-time clues (field,
  old selector, last known value). In test_swde_v1 the last known value differs from the current value in 159 of
  327 rows.

## Rebuilding

See `REBUILD.md`. In short: get the code, download SWDE from the pinned mirror, run
`scripts/rebuild_dataset.py rebuild --fetch`. Synthetic rows need only SWDE; real and wayback_synth rows fetch each
capture from the Wayback Machine (at most 1 request per second, cached). The script reports, per file, how many
rows rebuilt byte-identically (`ok`), differ (`differs`), or could not be rebuilt because a capture is no longer
available (`page_unavailable`); it never skips a row silently. Our own check: 20 rows of every (file, source)
pair, 140 rows, all byte-identical from the local cache (11 Dec 2026).

## Licence

- **Labels (this repository): CC-BY-4.0.** That covers our ids, recipes, selectors, case types and the other
  fields above. The short values (`last_known_value`, `true_value`) are taken from the pages they describe.
- **Page content belongs to its owners and is not redistributed** here: neither SWDE pages nor archived pages.
- SWDE (Hao et al., SIGIR 2011) comes from the GitHub mirror github.com/woailaosang/swde at commit
  e9b60dbbcb899d70e813e8b899b84e3540d540da; the mirror's CodePlex metadata names the Microsoft Reciprocal License.
- The rebuild code is Apache-2.0.

## Limitations

- Training is 99.4% English and 94% SWDE (2011 US sites); the real test set is 45% English.
- ratingValue has 12 of 1,665 training rows.
- In test_real_v1 the value is unchanged in 137 of 169 rows, so text search does well there. There are no gone
  rows in the real data, because a removal cannot be confirmed automatically.
- Ground-truth noise in SWDE is left as is. Label-adjacent values (e.g. "ISBN-13: 978...") are a known limit.
- Change weights (`configs/change_weights.json`) are our own guesses, not taken from a study of real redesigns.
- Archived captures can disappear from the Wayback Machine; such rows then cannot be rebuilt.

## Citation

Please also cite SWDE, as its README asks: Qiang Hao, Rui Cai, Yanwei Pang, and Lei Zhang. "From One Tree to a
Forest: a Unified Solution for Structured Web Data Extraction". In Proc. of the 34th International ACM SIGIR
Conference on Research and Development in Information Retrieval (SIGIR 2011), pp. 775-784, Beijing, China,
July 24-28, 2011.
