"""Package everything the live demo needs into demo_assets/ (Person B).

After this, the demo runs on any laptop WITHOUT a GPU, the full dataset, or the
raw features: it only needs the small files written here.

    python scripts/make_demo_assets.py --runs g_global l2_weighted \
        --images_dir raw/flickr30k_images

Writes:
  demo_assets/{run}.pt            trained model (state dict + config)
  demo_assets/{run}_gallery.npy   test images after the image head, (N, 49, 256) fp16
  demo_assets/vocab.json
  demo_assets/gallery.json        filenames + one reference caption per test image
  demo_assets/thumbs/{i}.jpg      256px thumbnails (only if --images_dir is given)
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import encode_gallery          # noqa: E402
from src.train import load_checkpoint            # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run names under checkpoints/")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--feat_dir", default="features")
    ap.add_argument("--images_dir", default=None, help="folder with the original images (for thumbnails)")
    ap.add_argument("--out_dir", default="demo_assets")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    out = Path(args.out_dir)
    (out / "thumbs").mkdir(parents=True, exist_ok=True)
    regions = np.load(Path(args.feat_dir) / f"{args.split}_regions.npy", mmap_mode="r")

    for run in args.runs:
        ckpt = Path(args.ckpt_dir) / run / "best.pt"
        model, _ = load_checkpoint(ckpt, "cpu")
        gallery = encode_gallery(model, regions, "cpu").numpy().astype(np.float16)
        np.save(out / f"{run}_gallery.npy", gallery)
        shutil.copy(ckpt, out / f"{run}.pt")
        print(f"{run}: gallery {gallery.shape}")

    shutil.copy(Path(args.data_dir) / "vocab.json", out / "vocab.json")
    files = json.load(open(Path(args.data_dir) / f"{args.split}_images.json"))
    caps = json.load(open(Path(args.data_dir) / f"{args.split}_captions.json"))
    json.dump([{"file": f, "caption": c[0]} for f, c in zip(files, caps)],
              open(out / "gallery.json", "w"))

    if args.images_dir:
        from PIL import Image
        for i, f in enumerate(files[: regions.shape[0]]):
            img = Image.open(Path(args.images_dir) / f).convert("RGB")
            img = img.resize((256, 256))      # same squash as the 224x224 feature extraction
            img.save(out / "thumbs" / f"{i}.jpg", quality=85)
        print(f"wrote {len(files)} thumbnails")
    print(f"demo assets ready in {out}/")


if __name__ == "__main__":
    main()
