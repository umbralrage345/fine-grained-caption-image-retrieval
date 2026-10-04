"""
scripts/bucket_analysis.py  (Person A — Task A6)
-------------------------------------------------
Tags test captions with difficulty buckets and computes R@1/5/10 per bucket.

Bucket definitions (word-rule heuristics):
  short       — caption has ≤ 8 tokens
  long        — caption has ≥ 12 tokens
  multi_obj   — contains: and / with / while / next to / holding
  spatial     — contains: next to / behind / under / beside / in front of /
                          above / below / near / between / inside
  counting    — contains: two / three / four / five / six / several / group /
                          pair / couple / many / multiple

Usage:
  python scripts/bucket_analysis.py --run g_global
  python scripts/bucket_analysis.py --run l2_weighted
"""

import argparse
import json
import os
import re

import numpy as np
import pandas as pd


MAX_LEN = 32


MULTI_OBJ_PATTERNS = [r"\band\b", r"\bwith\b", r"\bwhile\b", r"\bnext to\b", r"\bholding\b"]
SPATIAL_PATTERNS   = [r"\bnext to\b", r"\bbehind\b", r"\bunder\b", r"\bbeside\b",
                      r"\bin front of\b", r"\babove\b", r"\bbelow\b", r"\bnear\b",
                      r"\bbetween\b", r"\binside\b"]
COUNTING_WORDS     = {"two","three","four","five","six","several","group",
                      "pair","couple","many","multiple"}


def tag_caption(text: str) -> dict[str, bool]:
    t = text.lower()
    tokens = re.findall(r"[a-z0-9]+", t)
    return {
        "short":     len(tokens) <= 8,
        "long":      len(tokens) >= 12,
        "multi_obj": any(re.search(p, t) for p in MULTI_OBJ_PATTERNS),
        "spatial":   any(re.search(p, t) for p in SPATIAL_PATTERNS),
        "counting":  bool(set(tokens) & COUNTING_WORDS),
    }


def recall_at_k(ranks: np.ndarray, k: int) -> float:
    return float((ranks <= k).mean() * 100)


def analyze(run: str, data_dir: str, results_dir: str) -> None:
    ranks_path = os.path.join(results_dir, "ranks", f"{run}_test.npy")
    captions_path = os.path.join(data_dir, "test_captions.json")

    if not os.path.isfile(ranks_path):
        raise FileNotFoundError(f"Ranks file not found: {ranks_path}\nRun training first.")
    if not os.path.isfile(captions_path):
        raise FileNotFoundError(f"Captions file not found: {captions_path}\nRun preprocessing first.")

    ranks = np.load(ranks_path)            # (5000,) one rank per test caption
    with open(captions_path) as f:
        cap_text = json.load(f)            # list of 5000 images × 5 captions

    flat_captions = [cap for img_caps in cap_text for cap in img_caps]
    assert len(flat_captions) == len(ranks), (
        f"Mismatch: {len(flat_captions)} captions vs {len(ranks)} ranks"
    )

    buckets = ["short", "long", "multi_obj", "spatial", "counting"]
    rows = []

    for bucket in buckets:
        mask = np.array([tag_caption(c)[bucket] for c in flat_captions])
        n    = int(mask.sum())
        if n == 0:
            print(f"  [WARNING] Bucket '{bucket}' is empty — check pattern definitions.")
            continue
        r1  = recall_at_k(ranks[mask], 1)
        r5  = recall_at_k(ranks[mask], 5)
        r10 = recall_at_k(ranks[mask], 10)
        rows.append({"run": run, "bucket": bucket, "n": n, "R@1": r1, "R@5": r5, "R@10": r10})
        print(f"  {bucket:12s}  n={n:5d}  R@1={r1:5.1f}  R@5={r5:5.1f}  R@10={r10:5.1f}")

    # Save
    df = pd.DataFrame(rows)
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, f"{run}_buckets.csv")
    df.to_csv(out_path, index=False)
    print(f"\n  Saved bucket table: {out_path}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",         required=True, help="e.g. g_global or l2_weighted")
    parser.add_argument("--data_dir",    default="data")
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()

    print(f"Bucket analysis for run: {args.run}")
    analyze(args.run, args.data_dir, args.results_dir)


if __name__ == "__main__":
    main()
