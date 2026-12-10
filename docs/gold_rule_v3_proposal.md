# Proposal (NOT built): "specific over short" gold rule for training data v3

Status: written down only, 10 Dec 2026. Nothing in the builders changes until the owner decides.

## Why
Val diagnosis of tuned v1 (`data/eval/diagnose_qwen35_4b_untuned_vs_qwen35_4b_lora_v1.md`, val only): of the 11
val_swde rows v1 lost against the untuned model, 6 were a selector that matched several elements with the wrong one
first, and 4 matched nothing. v1's selectors are much shorter than the untuned model's (median 25 vs 41 characters on
val_swde, 19 vs 34 on val_real), which matches the training golds (shortest_first, median 21).

## The rule (S)
Same candidate generator and the same checks as today (derive_selectors; <= 120 chars; no hashed names; unique and
correct on the snippet AND the full page; sibling check >= 80%). Only the ORDER changes:
1. Among passing candidates, take the shortest one that is SPECIFIC:
   - it has an ancestor step (`.box span`, `.box > span`), or
   - its one compound joins a tag or a second token to a class or attribute (`span.price`, `.a.b`, `a[rel=x]`), or
   - it is an id (`#price`; unique by definition).
   A bare `.class`, `[attr]` or `tag` is not specific.
2. If no candidate is specific, keep today's shortest pick.
3. Ties as today (id > attribute > class > path, then alphabetical).

Variant S2: also accept a bare `[data-testid="..."]` as specific (test ids are meant to be unique on a page).

## How many v2 golds would change
`scripts/gold_rule_whatif.py` (read-only; rebuilds each row's full page and siblings and re-runs the checks),
`data/eval/gold_rule_whatif.json`:

| | rows |
|---|---|
| v2 training rows with a gold | 1,330 |
| stored gold is not specific today | 327 |
| rule S would change the gold | **314** (23.6%): swde 306, wayback 5, wayback_synth 3 |
| variant S2 (bare data-testid allowed) would change | **176** (13.2%) |
| rows where no specific candidate exists | 0 |
| median gold length today -> rule S | 21 -> 22.5 characters |

Typical changes: `.msrp` -> `span.msrp`, `.name` -> `div.name`, `.value` -> `span.value`,
`.details_ourprice` -> `label.details_ourprice`. Counts are per row: today's builder shares one gold across an
episode's rows, and that is not re-simulated (the stored gold equals today's shortest pick in 1,271 of 1,330 rows).

## What it would NOT fix
- The most common val loss, `.isbn13 span` (4 matches), is already "specific" under rule S: it has an ancestor step.
  That failure is about the model's ANSWER matching several elements, which verify-and-pick targets at inference time;
  a gold rule alone cannot stop it.
- Rule S changes only how specific the gold looks. It does not add training rows, languages or real pages, so the
  real-redesign regression (German 27 -> 14 of 36 on test) is not addressed by it.

## If built
A one-function change in `drift.build.build_episode` (the `ranked` ordering), a new seed/name for the build, the
same Gate, verifier and export checks, and a rule decision recorded in the project notes before any test result is seen.
