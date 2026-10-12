"""Query-difficulty buckets (Person A).

Tags every test caption with simple, explainable rules, then reports Recall@K
per bucket for each trained run. This tests hypothesis H2: the local model
should help MORE on long / multi-object / spatial queries.

    python -m src.buckets --runs g_global l1_maxsim l2_weighted --split test
Needs results/ranks/{run}_{split}.npy, which train.py writes after the test evaluation.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SPATIAL = ["next to", "behind", "under", "beneath", "on top of", "beside", "in front of",
           "above", "below", "near", "between", "across from", "inside"]
COUNTING = ["two", "three", "four", "five", "six", "several", "group", "pair", "couple",
            "many", "multiple"]
MULTI_OBJECT_MARKERS = [" and ", " with ", " while ", " next to ", " holding "]


def tag_caption(text):
    t = f" {text.lower()} "
    n = len(text.split())
    return {
        "short": n <= 8,
        "long": n >= 12,
        "multi_object": any(m in t for m in MULTI_OBJECT_MARKERS),
        "spatial": any(f" {w} " in t for w in SPATIAL),
        "counting": any(f" {w} " in t for w in COUNTING),
        "n_words": n,
    }


def tag_split(data_dir, split):
    """DataFrame with one row per caption (index = caption id, 5 per image)."""
    with open(Path(data_dir) / f"{split}_captions.json") as f:
        per_image = json.load(f)
    rows = []
    for img_idx, caps in enumerate(per_image):
        for c in caps:
            rows.append({"image": img_idx, "caption": c, **tag_caption(c)})
    df = pd.DataFrame(rows)
    df["all"] = True
    return df


def bucket_recall(ranks, df, buckets, ks=(1, 5, 10)):
    out = {}
    for b in buckets:
        sel = df[b].to_numpy()
        n = int(sel.sum())
        out[b] = {"n": n}
        for k in ks:
            out[b][f"R@{k}"] = float(100.0 * (ranks[sel] <= k).mean()) if n else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--results_dir", default="results")
    args = ap.parse_args()

    df = tag_split(args.data_dir, args.split)
    buckets = ["all", "short", "long", "multi_object", "spatial", "counting"]
    print("bucket sizes:", {b: int(df[b].sum()) for b in buckets})
    rows = []
    for run in args.runs:
        ranks = np.load(Path(args.results_dir) / "ranks" / f"{run}_{args.split}.npy")
        assert len(ranks) == len(df), f"{run}: {len(ranks)} ranks vs {len(df)} captions"
        for b, m in bucket_recall(ranks, df, buckets).items():
            rows.append({"run": run, "bucket": b, **m})
    out = pd.DataFrame(rows)
    out_path = Path(args.results_dir) / "buckets.csv"
    out.to_csv(out_path, index=False)
    print(out.pivot(index="bucket", columns="run", values="R@10").round(1))
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
