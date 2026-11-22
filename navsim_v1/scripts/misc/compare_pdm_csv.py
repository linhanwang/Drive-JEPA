"""Per-token comparison of two PDM-score CSVs (run_pdm_score.py / run_pdm_score_batched.py /
run_pdm_score_from_submission.py output): same token set, and which tokens differ in which columns.

    python scripts/misc/compare_pdm_csv.py <reference.csv> <new.csv>
"""
import sys

import numpy as np
import pandas as pd


def load(path):
    df = pd.read_csv(path, index_col=0)
    df = df[df["token"] != "average"].set_index("token").sort_index()
    return df


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    print(f"tokens: {len(a)} vs {len(b)}, identical sets: {set(a.index) == set(b.index)}")
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    cols = [c for c in a.columns if c in b.columns and c != "valid"]
    diff = np.zeros(len(common), dtype=bool)
    for c in cols:
        x, y = a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float)
        d = ~((x == y) | (np.isnan(x) & np.isnan(y)))
        diff |= d
        if d.any():
            print(f"  {c:40s} {d.sum():5d} tokens differ, max |diff| {np.nanmax(np.abs(x - y)[d]):.3e}")
    print(f"{diff.sum()} / {len(common)} tokens differ in some column; mean score {a['score'].mean():.6f} vs "
          f"{b['score'].mean():.6f}")
    if diff.any():
        print(pd.concat({"ref": a.loc[diff, cols], "new": b.loc[diff, cols]}, axis=1).head(10).T.to_string())
    print("CSV IDENTICAL" if not diff.any() and set(a.index) == set(b.index) else "CSV DIFFER")


if __name__ == "__main__":
    main()
