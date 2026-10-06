"""Generate a tiny SYNTHETIC dataset in the exact format of the real pipeline.

Use it to test the code (or develop the model) before the real features exist.
Each fake image hides 3 "concepts" in random regions; its captions mention
those concepts, so a model that matches words to regions can learn the task.

    python scripts/make_fake_data.py --out_dir data_fake --feat_dir features_fake
    python -m src.train --config configs/l2_weighted.yaml --data_dir data_fake \
        --feat_dir features_fake --epochs 5 --run_name fake_l2
"""
import argparse
import json
from pathlib import Path

import numpy as np

N_CONCEPTS, N_FILLER, DIM, P = 40, 20, 2048, 49
MAX_LEN = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data_fake")
    ap.add_argument("--feat_dir", default="features_fake")
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_val", type=int, default=200)
    ap.add_argument("--n_test", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.RandomState(args.seed)
    out, feat = Path(args.out_dir), Path(args.feat_dir)
    out.mkdir(parents=True, exist_ok=True)
    feat.mkdir(parents=True, exist_ok=True)

    concept_words = [f"obj{i}" for i in range(N_CONCEPTS)]
    filler_words = ["a", "the", "of", "in", "with", "next", "to", "and", "on", "near"] + \
                   [f"f{i}" for i in range(N_FILLER - 10)]
    vocab = {"<pad>": 0, "<unk>": 1}
    for w in concept_words + filler_words:
        vocab[w] = len(vocab)
    json.dump(vocab, open(out / "vocab.json", "w"))
    np.save(out / "glove_matrix.npy", rng.normal(0, 0.3, (len(vocab), 300)).astype(np.float32))
    prototypes = rng.normal(0, 1, (N_CONCEPTS, DIM)).astype(np.float32)

    for split, n in (("train", args.n_train), ("val", args.n_val), ("test", args.n_test)):
        regions = np.lib.format.open_memmap(feat / f"{split}_regions.npy", mode="w+",
                                            dtype=np.float16, shape=(n, P, DIM))
        ids_all, mask_all, text_all = [], [], []
        for i in range(n):
            concepts = rng.choice(N_CONCEPTS, 3, replace=False)
            img = rng.normal(0, 0.5, (P, DIM)).astype(np.float32)
            for c, pos in zip(concepts, rng.choice(P, 3, replace=False)):
                img[pos] += prototypes[c]
            regions[i] = np.maximum(img, 0).astype(np.float16)   # ReLU-like, like ResNet output
            caps = []
            for _ in range(5):
                k = rng.choice([2, 3])
                words = [concept_words[c] for c in rng.choice(concepts, k, replace=False)]
                words += list(rng.choice(filler_words, rng.randint(2, 7)))
                rng.shuffle(words)
                ids = [vocab[w] for w in words][:MAX_LEN]
                mask = [True] * len(ids) + [False] * (MAX_LEN - len(ids))
                ids = ids + [0] * (MAX_LEN - len(ids))
                ids_all.append(ids)
                mask_all.append(mask)
                caps.append(" ".join(words))
            text_all.append(caps)
        regions.flush()
        np.save(out / f"{split}_captions.npy", np.asarray(ids_all, dtype=np.int64))
        np.save(out / f"{split}_masks.npy", np.asarray(mask_all, dtype=bool))
        json.dump([f"{split}_{i}.jpg" for i in range(n)], open(out / f"{split}_images.json", "w"))
        json.dump(text_all, open(out / f"{split}_captions.json", "w"))
    print(f"fake data written to {out}/ and {feat}/")


if __name__ == "__main__":
    main()
