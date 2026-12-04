"""Assign every SWDE site to exactly one split (train / val / test), per vertical, with a fixed seed.

Rules (owner, M3):
  - per vertical: 7 train, 1 val, 2 test;
  - val and test sites must be USABLE (defined below), so the test set is not empty by accident;
  - a site never appears in two splits. A "site" is the website, so a domain that SWDE has in more
    than one vertical (e.g. amazon in book and camera, which likely share a page template) is kept
    whole in TRAIN. That way no website's template can be in both train and test.
"""

from __future__ import annotations

import random
from collections import defaultdict

USABLE_MIN_PAGES = 50   # a field counts if its value is a unique innermost element on >= this many pages


def usable_fields(site_stats: dict, min_pages: int = USABLE_MIN_PAGES) -> list[str]:
    return sorted(f for f, c in site_stats["fields"].items() if c["unique_innermost"] >= min_pages)


def make_splits(stats: dict, seed: int, n_val: int = 1, n_test: int = 2,
                min_pages: int = USABLE_MIN_PAGES) -> dict:
    """stats = the content of data/swde_stats.json. Returns the dict saved as data/splits.json."""
    verticals_of = defaultdict(set)
    for s in stats["sites"]:
        verticals_of[s["site"]].add(s["vertical"])
    shared = sorted(name for name, vs in verticals_of.items() if len(vs) > 1)

    rng = random.Random(seed)
    assignment: dict[str, dict[str, str]] = {}
    by_vertical = defaultdict(list)
    for s in sorted(stats["sites"], key=lambda s: (s["vertical"], s["site"])):
        by_vertical[s["vertical"]].append(s)
    for vertical, sites in sorted(by_vertical.items()):
        eligible = [s["site"] for s in sites if s["site"] not in shared and usable_fields(s, min_pages)]
        if len(eligible) < n_val + n_test:
            raise ValueError(f"{vertical}: only {len(eligible)} usable non-shared sites, need {n_val + n_test}")
        rng.shuffle(eligible)          # eligible was built in sorted order, so this is reproducible
        val, test = eligible[:n_val], eligible[n_val:n_val + n_test]
        assignment[vertical] = {
            s["site"]: "val" if s["site"] in val else "test" if s["site"] in test else "train" for s in sites
        }
    return {
        "seed": seed,
        "usable_rule": f"at least one field whose value is a unique innermost element on >= {min_pages} "
                       f"of the extracted pages",
        "shared_domains_forced_to_train": shared,
        "usable_fields": {f"{s['vertical']}/{s['site']}": usable_fields(s, min_pages) for s in stats["sites"]},
        "splits": assignment,
    }


def split_of(splits: dict, vertical: str, site: str) -> str:
    return splits["splits"][vertical][site]
