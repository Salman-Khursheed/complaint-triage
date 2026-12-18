"""Pick the 40 February test complaints shown in the app."""

from __future__ import annotations

import pandas as pd

from triage import config

PER_TEAM = 4  # 10 teams x 4 = 40


def pick(
    test: pd.DataFrame,
    error_review: pd.DataFrame,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Per product, four complaints: two auto-routed and right, one sent to a person, and
    one auto-routed but wrong, preferring the multi-product cases from the hand review.

    `test` needs the clean test rows plus `conf`, `pred`, `auto` and the original
    `narrative`. Mostly redacted narratives (over 5% XXXX marks) are skipped: they read badly.
    """
    raw_words = test["narrative"].str.split().str.len()
    redacted = test["narrative"].str.count(r"X{2,}") / raw_words
    d = test.assign(
        correct=test["pred"] == test[config.TARGET],
        words=test["text"].str.split().str.len(),
    )[redacted <= 0.05]
    readable = d[d["words"].between(40, 220)].sample(frac=1, random_state=seed)
    multi_ids = set(error_review.loc[error_review["reason"] == "multi-product", config.ID_COLUMN])
    multi = d[d[config.ID_COLUMN].isin(multi_ids) & d["words"].between(15, 400)]

    picked = []
    for product in config.SHORT:
        g = readable[readable[config.TARGET] == product]
        wrong = multi[(multi[config.TARGET] == product) & multi["auto"] & ~multi["correct"]]
        if wrong.empty:
            wrong = g[g["auto"] & ~g["correct"]]
        chosen = pd.concat(
            [
                g[g["auto"] & g["correct"]].head(2).assign(kind="confident"),
                g[~g["auto"]].head(1).assign(kind="unsure"),
                wrong.head(1).assign(kind="confident but wrong"),
            ]
        )
        if len(chosen) < PER_TEAM:  # a small team without one of the kinds: fill from the rest
            rest = g[~g[config.ID_COLUMN].isin(chosen[config.ID_COLUMN])]
            chosen = pd.concat([chosen, rest.head(PER_TEAM - len(chosen)).assign(kind="extra")])
        picked.append(chosen)
    out = pd.concat(picked, ignore_index=True)
    out.insert(0, "sample", [f"Sample {i:02d}" for i in range(1, len(out) + 1)])
    return out
