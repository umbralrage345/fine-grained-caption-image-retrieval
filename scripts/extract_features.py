"""
scripts/extract_features.py  (Person A — Task A4)
--------------------------------------------------
Extracts ResNet-50 region features for each image split.

Output:
  features/{split}_regions.npy  — shape (N, 49, 2048), float16, memory-mapped

Usage:
  python scripts/extract_features.py --split val   # Do val and test first!
  python scripts/extract_features.py --split test
  python scripts/extract_features.py --split train

  # Debug mode (first 50 images only):
  python scripts/extract_features.py --split val --limit 50
"""

import argparse
import json
import os

import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
from torch import nn


REGIONS_PER_IMAGE = 49   # 7×7 spatial grid from ResNet-50 layer4
FEATURE_DIM       = 2048


def build_extractor() -> nn.Module:
    """ResNet-50 with pooling and classifier removed; returns (B, 2048, 7, 7)."""
    backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    extractor = nn.Sequential(*list(backbone.children())[:-2])  # drop avgpool + fc
    extractor.eval()
    return extractor


def get_transform() -> T.Compose:
    return T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std =[0.229, 0.224, 0.225]),
    ])


@torch.no_grad()
def extract_split(
    split: str,
    images_dir: str,
    data_dir: str,
    features_dir: str,
    limit: int | None = None,
    batch_size: int = 64,
    device: str = "cpu",
) -> None:
    with open(os.path.join(data_dir, f"{split}_images.json")) as f:
        filenames: list[str] = json.load(f)

    if limit is not None:
        filenames = filenames[:limit]
        print(f"  [DEBUG] Limiting to first {limit} images.")

    N = len(filenames)
    out_path = os.path.join(features_dir, f"{split}_regions.npy")
    os.makedirs(features_dir, exist_ok=True)

    # Pre-allocate memory-mapped file
    fp = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.float16, shape=(N, REGIONS_PER_IMAGE, FEATURE_DIM)
    )

    extractor = build_extractor().to(device)
    transform = get_transform()

    print(f"  Extracting {N} images for split='{split}' ...")
    for start in range(0, N, batch_size):
        batch_files = filenames[start : start + batch_size]
        imgs = []
        for fn in batch_files:
            img = Image.open(os.path.join(images_dir, fn)).convert("RGB")
            imgs.append(transform(img))

        batch = torch.stack(imgs).to(device)          # (B, 3, 224, 224)
        feats = extractor(batch)                       # (B, 2048, 7, 7)
        feats = feats.permute(0, 2, 3, 1)             # (B, 7, 7, 2048)
        feats = feats.reshape(len(imgs), REGIONS_PER_IMAGE, FEATURE_DIM)  # (B, 49, 2048)
        feats = feats.cpu().numpy().astype(np.float16)
        fp[start : start + len(imgs)] = feats

        if (start // batch_size) % 10 == 0:
            print(f"    {start + len(imgs)}/{N}", end="\r", flush=True)

    # Verify
    assert not np.any(np.isnan(fp[:].astype(np.float32))), "NaNs found in features!"
    print(f"\n  Saved: {out_path}  shape={fp.shape}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split",        default="val", choices=["train", "val", "test"])
    parser.add_argument("--images_dir",   default="data/flickr30k_images")
    parser.add_argument("--data_dir",     default="data")
    parser.add_argument("--features_dir", default="features")
    parser.add_argument("--limit",        type=int, default=None,
                        help="Only process the first N images (debug)")
    parser.add_argument("--batch_size",   type=int, default=64)
    parser.add_argument("--device",       default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print(f"Device: {args.device}")
    extract_split(
        split       = args.split,
        images_dir  = args.images_dir,
        data_dir    = args.data_dir,
        features_dir= args.features_dir,
        limit       = args.limit,
        batch_size  = args.batch_size,
        device      = args.device,
    )


if __name__ == "__main__":
    main()
