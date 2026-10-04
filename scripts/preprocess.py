"""
scripts/preprocess.py  (Person A — Task A3)
-------------------------------------------
Parses the Karpathy split JSON and produces:
  data/{split}_images.json    — ordered list of filenames
  data/{split}_captions.npy  — (5N, 32) int64 caption token ids
  data/{split}_masks.npy     — (5N, 32) bool masks
  data/{split}_captions.json — per-image list of 5 caption strings
  data/vocab.json            — word → id (0=pad, 1=unk)
  data/glove_matrix.npy      — (vocab_size, 300) float32

Usage:
  python scripts/preprocess.py \
      --split_json data/dataset_flickr30k.json \
      --glove      data/glove.6B.300d.txt \
      --data_dir   data
"""

import argparse
import json
import os
import re
from collections import Counter

import numpy as np


MAX_LEN = 32
PAD_ID  = 0
UNK_ID  = 1
MIN_FREQ = 5
EMBED_DIM = 300


def tokenize(text: str) -> list[str]:
    """Lowercase and keep alphanumeric tokens only."""
    return re.findall(r"[a-z0-9]+", text.lower())


def build_vocab(train_captions: list[list[str]]) -> dict[str, int]:
    """Build word→id from train captions; ids 0 and 1 reserved."""
    counter: Counter = Counter()
    for tokens in train_captions:
        counter.update(tokens)
    vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID}
    for word, freq in counter.items():
        if freq >= MIN_FREQ:
            vocab[word] = len(vocab)
    return vocab


def encode_captions(
    captions: list[str], vocab: dict[str, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a flat list of caption strings → ids (N,32), masks (N,32)."""
    N = len(captions)
    ids   = np.zeros((N, MAX_LEN), dtype=np.int64)
    masks = np.zeros((N, MAX_LEN), dtype=bool)
    for i, cap in enumerate(captions):
        tokens = tokenize(cap)[:MAX_LEN]
        for j, tok in enumerate(tokens):
            ids[i, j]   = vocab.get(tok, UNK_ID)
            masks[i, j] = True
    return ids, masks


def load_glove(path: str, vocab: dict[str, int]) -> np.ndarray:
    """Build (vocab_size, 300) GloVe matrix; unknown words get small random init."""
    vocab_size = len(vocab)
    matrix = np.zeros((vocab_size, EMBED_DIM), dtype=np.float32)
    np.random.seed(42)
    # Small random for unknowns (pad stays zero)
    matrix[UNK_ID:] = np.random.normal(scale=0.01, size=(vocab_size - 2, EMBED_DIM))

    found = 0
    print(f"Loading GloVe from {path} ...")
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            word  = parts[0]
            if word in vocab:
                matrix[vocab[word]] = np.array(parts[1:], dtype=np.float32)
                found += 1
    print(f"  GloVe: {found}/{vocab_size - 2} vocabulary words found in vectors.")
    return matrix


def process_split(
    entries: list[dict],
    vocab: dict[str, int],
    split: str,
    data_dir: str,
) -> None:
    images_list: list[str] = []
    all_captions_flat: list[str] = []
    captions_per_image: list[list[str]] = []

    for entry in entries:
        filename = entry["filename"]
        sentences = entry["sentences"][:5]
        # Repeat if fewer than 5
        while len(sentences) < 5:
            sentences.append(sentences[0])
        images_list.append(filename)
        raw = [s["raw"] for s in sentences]
        captions_per_image.append(raw)
        all_captions_flat.extend(raw)

    ids, masks = encode_captions(all_captions_flat, vocab)

    # Verify shapes
    N = len(images_list)
    assert ids.shape   == (5 * N, MAX_LEN), f"ids shape mismatch: {ids.shape}"
    assert masks.shape == (5 * N, MAX_LEN), f"masks shape mismatch: {masks.shape}"

    # Save
    with open(os.path.join(data_dir, f"{split}_images.json"), "w") as f:
        json.dump(images_list, f)
    np.save(os.path.join(data_dir, f"{split}_captions.npy"), ids)
    np.save(os.path.join(data_dir, f"{split}_masks.npy"),    masks)
    with open(os.path.join(data_dir, f"{split}_captions.json"), "w") as f:
        json.dump(captions_per_image, f)

    print(f"  {split}: {N} images, {5*N} captions  — ids {ids.shape}, masks {masks.shape}")


def verify_sample(data_dir: str, split: str, vocab: dict[str, int]) -> None:
    """Decode the first caption and compare with the stored text."""
    ids    = np.load(os.path.join(data_dir, f"{split}_captions.npy"))
    masks  = np.load(os.path.join(data_dir, f"{split}_masks.npy"))
    with open(os.path.join(data_dir, f"{split}_captions.json")) as f:
        cap_text = json.load(f)

    id2word = {v: k for k, v in vocab.items()}
    first_ids = ids[0][masks[0]]
    decoded   = " ".join(id2word.get(int(i), "<unk>") for i in first_ids)
    original  = cap_text[0][0]
    print(f"\n  [Verify {split}]")
    print(f"    Original : {original}")
    print(f"    Decoded  : {decoded}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split_json", default="data/dataset_flickr30k.json")
    parser.add_argument("--glove",      default="data/glove.6B.300d.txt")
    parser.add_argument("--data_dir",   default="data")
    args = parser.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)

    print("Loading split JSON ...")
    with open(args.split_json) as f:
        dataset = json.load(f)

    split_map: dict[str, list] = {"train": [], "val": [], "test": []}
    for entry in dataset["images"]:
        split_map[entry["split"]].append(entry)
    for s, lst in split_map.items():
        print(f"  {s}: {len(lst)} images")

    # Build vocab from train only
    print("\nBuilding vocabulary from train captions ...")
    train_tokens = [
        tokenize(s["raw"])
        for entry in split_map["train"]
        for s in entry["sentences"][:5]
    ]
    vocab = build_vocab(train_tokens)
    print(f"  Vocabulary size: {len(vocab)}")
    with open(os.path.join(args.data_dir, "vocab.json"), "w") as f:
        json.dump(vocab, f)

    # Process each split
    print("\nProcessing splits ...")
    for split in ("train", "val", "test"):
        process_split(split_map[split], vocab, split, args.data_dir)

    # Build and save GloVe matrix
    matrix = load_glove(args.glove, vocab)
    np.save(os.path.join(args.data_dir, "glove_matrix.npy"), matrix)
    print(f"  Saved glove_matrix.npy  shape={matrix.shape}")

    # Quick verification
    verify_sample(args.data_dir, "train", vocab)

    print("\nPreprocessing complete.")


if __name__ == "__main__":
    main()
