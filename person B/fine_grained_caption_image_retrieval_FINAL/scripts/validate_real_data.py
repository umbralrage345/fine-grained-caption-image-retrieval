import json
from pathlib import Path
import numpy as np


def main():
    data = Path("data")
    feat = Path("features")
    required = [
        data / "vocab.json", data / "glove_matrix.npy",
        *[data / f"{s}_captions.npy" for s in ("train", "val", "test")],
        *[data / f"{s}_masks.npy" for s in ("train", "val", "test")],
        *[data / f"{s}_images.json" for s in ("train", "val", "test")],
        *[data / f"{s}_captions.json" for s in ("train", "val", "test")],
        *[feat / f"{s}_regions.npy" for s in ("train", "val", "test")],
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        print("Missing required Person A outputs:")
        for p in missing:
            print(" -", p)
        raise SystemExit(2)

    vocab = json.load(open(data / "vocab.json"))
    glove = np.load(data / "glove_matrix.npy", mmap_mode="r")
    assert glove.shape == (len(vocab), 300), f"GloVe shape {glove.shape} != {(len(vocab), 300)}"

    expected = {"train": None, "val": None, "test": 1000}
    for split in expected:
        regions = np.load(feat / f"{split}_regions.npy", mmap_mode="r")
        ids = np.load(data / f"{split}_captions.npy", mmap_mode="r")
        masks = np.load(data / f"{split}_masks.npy", mmap_mode="r")
        images = json.load(open(data / f"{split}_images.json"))
        captions = json.load(open(data / f"{split}_captions.json"))
        n = regions.shape[0]
        assert regions.shape[1:] == (49, 2048), f"{split}: bad region shape {regions.shape}"
        assert ids.shape == (5 * n, 32), f"{split}: bad caption ids shape {ids.shape}"
        assert masks.shape == ids.shape, f"{split}: ids/mask mismatch"
        assert len(images) == n == len(captions), f"{split}: image/caption JSON mismatch"
        assert np.isfinite(regions).all(), f"{split}: non-finite features"
        if expected[split] is not None:
            assert n == expected[split], f"{split}: expected {expected[split]} images, got {n}"
        print(f"{split}: images={n}, captions={len(ids)}, regions={regions.shape}, dtype={regions.dtype}")

    print("Real-data validation passed.")


if __name__ == "__main__":
    main()
