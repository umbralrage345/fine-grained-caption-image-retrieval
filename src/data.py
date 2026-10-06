"""Data pipeline (Person A).

Two jobs:
  1. `prepare_data`: one-off preprocessing. Reads the Karpathy split JSON and
     writes vocab, GloVe matrix, caption id/mask arrays and image lists.
  2. `CachedRetrievalDataset`: serves cached region features + captions to the
     trainer.

Run preprocessing once:
    python -m src.data --split_json raw/dataset_flickr30k.json \
        --glove raw/glove.6B.300d.txt --out_dir data
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

PAD, UNK = 0, 1
MAX_LEN = 32
SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------
# Tokenization helpers
# --------------------------------------------------------------------------
def simple_tokenize(text):
    """Lowercase and keep alphanumeric words. Matches Karpathy's tokens closely."""
    return re.findall(r"[a-z0-9]+", text.lower())


def encode_tokens(tokens, vocab, max_len=MAX_LEN):
    """tokens -> (ids[max_len], mask[max_len])."""
    ids = [vocab.get(t, UNK) for t in tokens][:max_len]
    n = len(ids)
    mask = [True] * n + [False] * (max_len - n)
    ids = ids + [PAD] * (max_len - n)
    return ids, mask


def tokenize_query(text, vocab, max_len=MAX_LEN):
    """Encode a free-text query (used by the demo). Returns int64/bool tensors (1, T)."""
    tokens = simple_tokenize(text) or ["<unk>"]
    ids, mask = encode_tokens(tokens, vocab, max_len)
    return (torch.tensor([ids], dtype=torch.long),
            torch.tensor([mask], dtype=torch.bool))


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
def load_karpathy(split_json):
    """Return {split: [(filename, [5 token lists]), ...]}."""
    with open(split_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = {s: [] for s in SPLITS}
    for img in data["images"]:
        split = img["split"]
        if split == "restval":          # COCO-style extra training images
            split = "train"
        if split not in out:
            continue
        sents = [s["tokens"] for s in img["sentences"]]
        if len(sents) == 0:
            continue
        while len(sents) < 5:           # pad by repeating if an image has <5
            sents.append(sents[len(sents) % len(img["sentences"])])
        out[split].append((img["filename"], sents[:5]))
    return out


def build_vocab(train_items, min_count=5):
    counts = Counter(t for _, sents in train_items for s in sents for t in s)
    words = sorted(w for w, c in counts.items() if c >= min_count)
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for w in words:
        vocab[w] = len(vocab)
    return vocab


def build_glove_matrix(vocab, glove_path, dim=300, seed=0):
    """(V, dim) matrix: GloVe vector if the word is known, small random otherwise."""
    rng = np.random.RandomState(seed)
    mat = rng.normal(0, 0.1, size=(len(vocab), dim)).astype(np.float32)
    mat[PAD] = 0.0
    found = 0
    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            word = parts[0]
            if word in vocab:
                vec = np.asarray(parts[1:], dtype=np.float32)
                if vec.shape[0] == dim:
                    mat[vocab[word]] = vec
                    found += 1
    print(f"GloVe coverage: {found}/{len(vocab)} words")
    return mat


def prepare_data(split_json, glove_path, out_dir, min_count=5, max_len=MAX_LEN):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = load_karpathy(split_json)
    for s in SPLITS:
        print(f"{s}: {len(items[s])} images")

    vocab = build_vocab(items["train"], min_count)
    print(f"vocab size: {len(vocab)}")
    with open(out_dir / "vocab.json", "w") as f:
        json.dump(vocab, f)
    np.save(out_dir / "glove_matrix.npy", build_glove_matrix(vocab, glove_path))

    for s in SPLITS:
        files = [fn for fn, _ in items[s]]
        ids_all, mask_all, text_all = [], [], []
        for _, sents in items[s]:
            text_all.append([" ".join(t) for t in sents])
            for toks in sents:
                ids, mask = encode_tokens(toks, vocab, max_len)
                ids_all.append(ids)
                mask_all.append(mask)
        np.save(out_dir / f"{s}_captions.npy", np.asarray(ids_all, dtype=np.int64))
        np.save(out_dir / f"{s}_masks.npy", np.asarray(mask_all, dtype=bool))
        with open(out_dir / f"{s}_images.json", "w") as f:
            json.dump(files, f)
        with open(out_dir / f"{s}_captions.json", "w") as f:
            json.dump(text_all, f)
    print(f"Saved processed data to {out_dir}")


# --------------------------------------------------------------------------
# Dataset used by the trainer
# --------------------------------------------------------------------------
def load_split_arrays(split, data_dir, feat_dir, in_memory=True, limit=None):
    """Load regions (N,49,2048 fp16), caption ids (5N,T), masks (5N,T)."""
    mmap = None if in_memory else "r"
    regions = np.load(Path(feat_dir) / f"{split}_regions.npy", mmap_mode=mmap)
    ids = np.load(Path(data_dir) / f"{split}_captions.npy")
    masks = np.load(Path(data_dir) / f"{split}_masks.npy")
    n = regions.shape[0]
    if limit is not None:
        n = min(n, limit)
    # If features were extracted with --limit, keep only the matching captions.
    regions, ids, masks = regions[:n], ids[: 5 * n], masks[: 5 * n]
    assert ids.shape[0] == 5 * n == masks.shape[0], (
        f"image/caption count mismatch: {n} images vs {ids.shape[0]} captions")
    return regions, ids, masks


class CachedRetrievalDataset(Dataset):
    """One item per image: (regions, ids, mask) with a random one of its 5 captions.

    Each image appears once per batch, so the diagonal of the batch similarity
    matrix holds the only positives (no accidental duplicates as negatives).
    """

    def __init__(self, split, data_dir, feat_dir, in_memory=True, limit=None):
        self.regions, self.ids, self.masks = load_split_arrays(
            split, data_dir, feat_dir, in_memory, limit)

    def __len__(self):
        return self.regions.shape[0]

    def __getitem__(self, i):
        c = 5 * i + int(torch.randint(5, (1,)))   # torch RNG is seeded per worker
        regions = torch.from_numpy(np.asarray(self.regions[i], dtype=np.float32))
        return (regions,
                torch.from_numpy(self.ids[c]),
                torch.from_numpy(self.masks[c]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split_json", required=True, help="dataset_flickr30k.json (Karpathy)")
    ap.add_argument("--glove", required=True, help="glove.6B.300d.txt")
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--min_count", type=int, default=5)
    args = ap.parse_args()
    prepare_data(args.split_json, args.glove, args.out_dir, args.min_count)
