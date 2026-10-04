"""
src/dataset.py  (Person A — Task A3)
-------------------------------------
PyTorch Dataset that serves one image's region features paired with a randomly
chosen caption (one of its 5) per epoch.

Contract shapes:
  regions  : (49, 2048) float32  (loaded from float16 on disk)
  ids      : (32,)       int64
  mask     : (32,)       bool
  img_idx  : int         (image index in the split)
"""

import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset


class Flickr30kDataset(Dataset):
    """
    Args:
        split       : 'train' | 'val' | 'test'
        data_dir    : folder with preprocessed .npy / .json files
        features_dir: folder with {split}_regions.npy
        in_memory   : if True (default), loads all features into RAM;
                      if False, uses memory mapping (low-RAM machines)
    """

    def __init__(
        self,
        split: str,
        data_dir: str = "data",
        features_dir: str = "features",
        in_memory: bool = True,
    ) -> None:
        self.split = split

        # Load caption arrays
        cap_ids_path  = os.path.join(data_dir, f"{split}_captions.npy")
        cap_mask_path = os.path.join(data_dir, f"{split}_masks.npy")
        self.cap_ids  = np.load(cap_ids_path)   # (5N, 32)
        self.cap_mask = np.load(cap_mask_path)  # (5N, 32)

        # Load image list
        with open(os.path.join(data_dir, f"{split}_images.json")) as f:
            self.images: list[str] = json.load(f)

        self.N = len(self.images)
        assert self.cap_ids.shape[0] == 5 * self.N, (
            f"Caption count {self.cap_ids.shape[0]} != 5×{self.N}"
        )

        # Load region features
        feat_path = os.path.join(features_dir, f"{split}_regions.npy")
        if in_memory:
            raw = np.load(feat_path).astype(np.float32)  # (N, 49, 2048)
            self.regions = raw
        else:
            self.regions = np.load(feat_path, mmap_mode="r")  # memory mapped

    def __len__(self) -> int:
        return self.N

    def __getitem__(self, img_idx: int) -> dict:
        # Pick one of the 5 captions randomly using the worker's seeded RNG
        cap_start = img_idx * 5
        cap_choice = int(torch.randint(0, 5, (1,)).item())
        cap_idx    = cap_start + cap_choice

        regions = torch.from_numpy(np.array(self.regions[img_idx]))  # (49, 2048)
        ids     = torch.from_numpy(self.cap_ids[cap_idx])             # (32,)
        mask    = torch.from_numpy(self.cap_mask[cap_idx])            # (32,)

        return {
            "regions":  regions,   # (49, 2048) float32
            "ids":      ids,       # (32,)       int64
            "mask":     mask,      # (32,)       bool
            "img_idx":  img_idx,
        }
