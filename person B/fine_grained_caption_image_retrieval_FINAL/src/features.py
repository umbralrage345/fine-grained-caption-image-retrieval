"""Region feature extraction (Person A).

Runs every image through a FROZEN ResNet-50 once and caches the last conv map
as 49 region vectors (7x7 grid) of size 2048, stored as fp16.

    python -m src.features --images_dir raw/flickr30k_images --data_dir data --out_dir features

Output: features/{split}_regions.npy with shape (N_images, 49, 2048), float16,
in the same order as data/{split}_images.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_backbone(pretrained=True):
    import torchvision
    weights = "IMAGENET1K_V2" if pretrained else None
    net = torchvision.models.resnet50(weights=weights)
    # drop global pool + fc: output is (B, 2048, 7, 7) for 224x224 input
    return torch.nn.Sequential(*list(net.children())[:-2]).eval()


def build_transform():
    import torchvision.transforms as T
    return T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])


class ImageFolderList(Dataset):
    def __init__(self, images_dir, filenames, transform):
        self.dir, self.files, self.tf = Path(images_dir), filenames, transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.dir / self.files[i]).convert("RGB")
        return self.tf(img)


@torch.no_grad()
def extract_split(split, images_dir, data_dir, out_dir, batch_size=64,
                  num_workers=2, device=None, limit=None, pretrained=True):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    with open(Path(data_dir) / f"{split}_images.json") as f:
        files = json.load(f)
    if limit:
        files = files[:limit]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{split}_regions.npy"

    net = build_backbone(pretrained).to(device)
    loader = DataLoader(ImageFolderList(images_dir, files, build_transform()),
                        batch_size=batch_size, num_workers=num_workers)
    # write straight to disk so RAM usage stays small
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16,
                                    shape=(len(files), 49, 2048))
    pos = 0
    for batch in tqdm(loader, desc=f"features[{split}]"):
        fmap = net(batch.to(device))                       # (B, 2048, 7, 7)
        regions = fmap.flatten(2).transpose(1, 2)          # (B, 49, 2048)
        out[pos:pos + regions.shape[0]] = regions.half().cpu().numpy()
        pos += regions.shape[0]
    out.flush()
    print(f"saved {out_path} with shape {out.shape}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="features")
    ap.add_argument("--splits", nargs="+", default=["val", "test", "train"])
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="only first N images per split (debug)")
    args = ap.parse_args()
    for s in args.splits:
        extract_split(s, args.images_dir, args.data_dir, args.out_dir,
                      args.batch_size, args.num_workers, limit=args.limit)
