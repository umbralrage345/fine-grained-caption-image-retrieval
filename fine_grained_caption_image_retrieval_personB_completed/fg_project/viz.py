"""Qualitative word-to-region visualization for the L2 model.

This module works with the project's real Flickr30k assets. It does not create
synthetic heatmaps for reporting. The CLI can be used to generate a heatmap for
one caption/image pair once a trained checkpoint and original image are available.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models import FineGrainedRetrievalModel


def load_vocab(path: str | Path):
    with open(path, encoding="utf-8") as f:
        vocab = json.load(f)
    inv = {int(i): w for w, i in vocab.items()}
    return vocab, inv


def tokenize_query(text: str) -> list[str]:
    # Keep this deliberately close to the notebook's token-level representation:
    # lowercase words, while stripping punctuation that is not useful for lookup.
    import re
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower())


def encode_query(text: str, vocab: dict, max_len: int = 32):
    tokens = tokenize_query(text)[:max_len]
    ids = [int(vocab.get(tok, vocab.get("<unk>", 1))) for tok in tokens]
    mask = [True] * len(ids)
    ids += [int(vocab.get("<pad>", 0))] * (max_len - len(ids))
    mask += [False] * (max_len - len(mask))
    return torch.tensor([ids], dtype=torch.long), torch.tensor([mask], dtype=torch.bool), tokens


def load_checkpoint(checkpoint: str | Path, vocab_size: int, device: str = "cpu"):
    ck = torch.load(checkpoint, map_location=device)
    cfg = ck.get("config", {})
    dim = int(cfg.get("dim", 256))
    dropout = float(cfg.get("dropout", 0.1))
    model = FineGrainedRetrievalModel(vocab_size, dropout=dropout, dim=dim)
    model.load_state_dict(ck["model"])
    model.eval().to(device)
    return model, ck


def _words_from_ids(ids: torch.Tensor, mask: torch.Tensor, inv_vocab: dict[int, str]):
    ids = ids[0].detach().cpu().tolist()
    mask = mask[0].detach().cpu().bool().tolist()
    return [inv_vocab.get(int(i), "<unk>") for i, keep in zip(ids, mask) if keep]


@torch.no_grad()
def word_region_details(model, ids, mask, regions, device="cpu"):
    """Return real-word weights, best regions, and 7x7 similarity maps."""
    regions = torch.as_tensor(np.asarray(regions), dtype=torch.float32, device=device)
    if regions.ndim == 2:
        regions = regions.unsqueeze(0)
    txt = model.encode_text(ids.to(device), mask.to(device))
    # Accept either raw ResNet regions (49,2048) or already projected demo
    # regions (49,256). The latter avoids re-running the image encoder in the demo.
    if regions.shape[-1] == 2048:
        img = model.encode_images(regions)
    elif regions.shape[-1] == model.dim:
        img = F.normalize(regions, p=2, dim=-1)
    else:
        raise ValueError(f"Expected last dimension 2048 or {model.dim}, got {regions.shape[-1]}")
    real = mask.bool()[0]
    words = txt[0, real]
    sims = words @ img[0].T  # words x 49
    best_scores, best_idx = sims.max(dim=1)
    weights = model.word_weights(txt, mask)[0, real]
    return {
        "word_vectors": words,
        "weights": weights.cpu().numpy(),
        "best_region": best_idx.cpu().numpy(),
        "best_scores": best_scores.cpu().numpy(),
        "maps": sims.reshape(-1, 7, 7).cpu().numpy(),
        "words": None,
    }


def _overlay(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    import matplotlib.cm as cm
    from PIL import ImageEnhance

    image = image.convert("RGB")
    heat = np.asarray(heatmap, dtype=np.float32)
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
    rgba = (cm.get_cmap("jet")(heat)[..., :3] * 255).astype(np.uint8)
    hm = Image.fromarray(rgba).resize(image.size, Image.Resampling.BILINEAR)
    blended = Image.blend(image, hm, alpha=max(0.0, min(1.0, alpha)))
    return ImageEnhance.Contrast(blended).enhance(1.05)


def make_heatmaps(image_path: str | Path, words: Sequence[str], maps: np.ndarray,
                  weights: Sequence[float], top_k: int = 4, alpha: float = 0.45):
    """Create one overlay per highest-weighted real word."""
    import matplotlib.pyplot as plt

    image = Image.open(image_path).convert("RGB")
    order = np.argsort(-np.asarray(weights))[: min(top_k, len(words))]
    overlays = []
    for idx in order:
        overlays.append((words[idx], float(weights[idx]), _overlay(image, maps[idx], alpha)))

    fig, axes = plt.subplots(1, len(overlays), figsize=(4 * len(overlays), 4))
    if len(overlays) == 1:
        axes = [axes]
    for ax, (word, weight, overlay) in zip(axes, overlays):
        ax.imshow(overlay)
        ax.set_title(f"{word}  (weight={weight:.3f})")
        ax.axis("off")
    fig.tight_layout()
    return fig, overlays


def generate_heatmap(checkpoint, vocab_path, image_path, query, regions, output,
                     device="cpu", top_k=4):
    vocab, inv = load_vocab(vocab_path)
    model, _ = load_checkpoint(checkpoint, len(vocab), device)
    ids, mask, _ = encode_query(query, vocab)
    details = word_region_details(model, ids, mask, regions, device)
    details["words"] = _words_from_ids(ids, mask, inv)
    fig, overlays = make_heatmaps(image_path, details["words"], details["maps"], details["weights"], top_k)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    return details, overlays


def main():
    p = argparse.ArgumentParser(description="Generate L2 word-to-region heatmaps")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--vocab", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--regions", required=True, help=".npy containing one image's (49,2048) regions")
    p.add_argument("--query", required=True)
    p.add_argument("--output", default="heatmap.png")
    p.add_argument("--device", default="cpu")
    p.add_argument("--top-k", type=int, default=4)
    args = p.parse_args()

    regions = np.load(args.regions)
    details, _ = generate_heatmap(args.checkpoint, args.vocab, args.image, args.query,
                                  regions, args.output, args.device, args.top_k)
    details["words"] = details["words"] or []
    print(f"saved: {args.output}")
    for w, weight, region, score in zip(details["words"], details["weights"],
                                         details["best_region"], details["best_scores"]):
        print(f"{w:>16s} weight={weight:.4f} best_region={int(region)} score={score:.4f}")


if __name__ == "__main__":
    main()
