"""D1: the deterministic data check, before any model. Prints the presentation order and split counts.

Run: python 04_src/03_split_check.py
It searches every choice of two training presentation codes and marks the one that gives the
published training count (13,910 on real OULAD). Writes 01_audit/split_check.csv.
"""
from itertools import combinations

import pandas as pd

from common import ROOT, cli_config, next_step, say
from features_oulad import split_released


def main():
    cfg = cli_config()
    df = pd.read_csv(cfg["paths"]["processed"] / "oulad_released_d14.csv")
    tr, te, order = split_released(df)
    say(f"Presentation codes in file order: {order}")
    say(f"As released: train {list(order[:int(len(order) * 0.7)])} = {tr.sum()} rows, test = {te.sum()} rows")
    say(f"Failure rate: train {df.loc[tr, 'failed'].mean():.3f}, test {df.loc[te, 'failed'].mean():.3f}")
    target = cfg["oulad"]["published"]["train_rows"]
    rows = []
    for pair in combinations(sorted(df["code_presentation"].unique()), 2):
        n = int(df["code_presentation"].isin(pair).sum())
        rows.append({"train_codes": "+".join(pair), "train_rows": n, "test_rows": len(df) - n,
                     "matches_published": n == target})
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "01_audit" / "split_check.csv", index=False)
    say(res.to_string(index=False))
    if cfg["mode"] == "demo":
        say("Demo data: the published count cannot match. On real OULAD, one row should match 13,910.")
    next_step("python 04_src/04_oulad_ladder.py")


if __name__ == "__main__":
    main()
