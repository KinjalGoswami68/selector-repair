---
# DRAFT, not published. The owner picks option (a) or (b) on Monday; delete the other section.
tags: [web-scraping, css-selectors, html]
---

# selector-repair: repairing scraper CSS selectors after site redesigns

Each row is one broken scraper selector after a site redesign: a field name, the old CSS selector, what it returns
now, the last value scraped before the redesign, and a pruned snippet of the new page's HTML. The answer is a new
selector that extracts the field, or "gone" when the field was removed.

## Contents

| file | rows | what | source of the count |
|---|---|---|---|
| train (v2) | 1,665 | training rows, train-role sites only | `data/rows/train_export_v2_report.json` |
| val_swde_v1 | 123 | synthetic redesigns, 6 SWDE val sites | `data/rows/val_swde_v1.jsonl` |
| val_real_v1 | 40 | real redesigns, goodreads.com and tudogostoso.com.br | `data/rows/val_real_v1.jsonl` |
| test_swde_v1 | 327 | synthetic redesigns, 16 SWDE test sites | `data/rows/test_swde_v1.jsonl` |
| test_real_v1 | 169 | real redesigns, 12 sites, 5 languages | `data/rows/test_real_v1.jsonl` |

Case types: **loud** = the old selector matches nothing; **silent** = it still matches, but returns the wrong
thing; **gone** = the field was removed, and the right answer is "gone", not an invented selector.

- Train v2 mix: loud 914, silent 416, gone 335. Sources: 1,566 synthetic SWDE, 52 real Wayback, 47 synthetic
  changes on cached modern pages. 51 sites; English 1,655, Hindi 8, Russian 2 (`train_export_v2_report.json`).
- Splits are by website: no val or test site appears in train. The val and test files are frozen with sha256 in
  `data/rows/manifest.json`.

## How rows were made

- **Synthetic (SWDE):** a seeded recipe of 1 breaking change plus 0-3 noise changes is applied to a real 2011 SWDE
  page. Example changes: rename a class, change a tag, insert a decoy, remove the field. v2 adds a "modernise"
  change: hashed CSS-module class names plus `data-testid` attributes. Every row stores (site, page_id, recipe,
  seed), and the redesigned page can be rebuilt from those four. Two separate builds gave identical bytes.
- **Real (Wayback Machine):** an older and a 2024-2026 archived capture of the same URL. The value comes from the
  page's structured data (JSON-LD or microdata) and is located in the HTML under fixed rules.
- **Answers:** every gold selector matches exactly one element, with the right text, in both the snippet and the
  full page. Synthetic golds must also work on at least 80% of up to 10 sibling pages given the same redesign. The
  gold is the shortest selector that passes. Hashed class names are never used. A gone row is rejected if the value
  still appears anywhere on the page.
- **No answer leakage through the snippet:** the snippet window is chosen only from inference-time clues (field,
  old selector, last known value). The model sees the last known value only; the judge uses the current value. In
  test_swde_v1 they differ in 159 of 327 rows.

## Publishing option (a): publish the rows with their HTML snippets

The files above are published as JSONL, one row per line, with the prompt fields, the pruned HTML snippet (at most
6,000 characters) and the answer.
- Ready to use: load and train or evaluate, no SWDE download and no Wayback access needed.
- Fully inspectable: anyone can read the exact HTML the model saw.
- Full pages are NOT included, so scoring a prediction on the full page (the locked scoring rule) needs the
  rebuild script anyway, or a published score file.
- What gets redistributed: excerpts of SWDE pages (_owner: check the SWDE licence; the mirror's metadata names
  Ms-RL_) and excerpts of archived third-party pages from 2024-2026 (_owner: decide whether excerpts are
  acceptable_).

## Publishing option (b): publish only the rebuild script plus recipes

Published: per row, (site, page_id, recipe, seed), plus the field, old selector, last known value, gold answer and
case type, all without HTML. For real rows: (url, Wayback timestamps). Users then run a script that:
1. downloads SWDE from the pinned mirror commit (e9b60dbbcb899d70e813e8b899b84e3540d540da) and checks the blob
   hashes;
2. rebuilds every synthetic page with `drift.build.rebuild_page` and cuts the same snippet;
3. for real rows, fetches each capture from the Wayback Machine (the `id_` form, max 1 request per second) and
   checks it against a published sha256 of the page.
- Redistributes no page content: only our recipes, selectors and the short values.
- Reproducibility is checkable: the rebuilt rows must hash to the published sha256.
- More work for users: SWDE is a 207 MB download. Wayback fetches are slow (a few seconds each) and a capture can
  disappear; the script must report missing pages rather than silently skipping them.
- Not written yet: the public rebuild script, and the per-page hashes for real rows.

## Limitations

- Training is 99% English (v2) and mostly SWDE (2011 US sites); the real test set is 45% English.
- ratingValue has 12 of 1,665 training rows.
- In test_real_v1 the value is unchanged in 137 of 169 rows, so text search does well there. There are no gone
  rows in the real data, because a removal cannot be confirmed automatically.
- Ground-truth noise in SWDE is left as is. Label-adjacent values (e.g. "ISBN-13: 978...") are a known limit.
- Change weights (`configs/change_weights.json`) are our own guesses, not taken from a study of real redesigns.

## Citation

Please also cite SWDE, as its README asks (`data/raw/swde_meta/README.md`): Qiang Hao, Rui Cai, Yanwei Pang, and
Lei Zhang. "From One Tree to a Forest: a Unified Solution for Structured Web Data Extraction". In Proc. of the 34th
International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR 2011), pp. 775-784,
Beijing, China, July 24-28, 2011.
