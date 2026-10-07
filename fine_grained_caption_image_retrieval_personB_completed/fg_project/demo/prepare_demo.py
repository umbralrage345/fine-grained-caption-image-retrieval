"""Build the compact CPU demo package from a trained real Flickr30k model.

Example:
python demo/prepare_demo.py \
  --checkpoint checkpoints/l2_weighted_best.pt \
  --vocab data/vocab.json \
  --regions features/test_regions.npy \
  --images data/test_images.json \
  --image-dir /path/to/flickr30k_images \
  --output-dir demo_assets

The projected gallery is float16 (1000 x 49 x 256 ~= 24 MiB).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from models import FineGrainedRetrievalModel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--vocab", required=True)
    p.add_argument("--regions", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--image-dir", required=True)
    p.add_argument("--output-dir", default="demo_assets")
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=1000)
    args = p.parse_args()

    out = Path(args.output_dir)
    thumbs = out / "thumbnails"
    thumbs.mkdir(parents=True, exist_ok=True)
    vocab = json.load(open(args.vocab, encoding="utf-8"))
    ck = torch.load(args.checkpoint, map_location=args.device)
    cfg = ck.get("config", {})
    model = FineGrainedRetrievalModel(len(vocab), dropout=float(cfg.get("dropout", 0.1)), dim=int(cfg.get("dim", 256)))
    model.load_state_dict(ck["model"])
    model.eval().to(args.device)

    regions = np.load(args.regions, mmap_mode="r")[:args.limit]
    names = json.load(open(args.images, encoding="utf-8"))[: len(regions)]
    projected = np.empty((len(regions), 49, 256), dtype=np.float16)
    with torch.no_grad():
        for a in range(0, len(regions), 64):
            x = torch.from_numpy(np.asarray(regions[a:a + 64], dtype=np.float32)).to(args.device)
            projected[a:a + len(x)] = model.encode_images(x).cpu().numpy().astype(np.float16)
    np.save(out / "gallery_features.npy", projected)
    json.dump(names, open(out / "gallery_images.json", "w", encoding="utf-8"), indent=2)
    shutil.copy2(args.vocab, out / "vocab.json")
    shutil.copy2(args.checkpoint, out / "checkpoint.pt")

    image_root = Path(args.image_dir)
    for name in names:
        src = image_root / name
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy2(src, thumbs / Path(name).name)
    print(f"Prepared {len(names)} gallery images in {out}")
    print(f"Projected feature file: {projected.nbytes / (1024**2):.1f} MiB")


if __name__ == "__main__":
    main()
