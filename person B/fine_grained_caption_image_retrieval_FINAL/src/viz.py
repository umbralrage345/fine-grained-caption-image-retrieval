"""L2 word-to-region heatmap visualization.

For a real caption/image pair, compute word-region cosine similarities,
select the highest-weight words, reshape their 49 region scores to 7x7,
and overlay the upsampled maps on the original image.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import tokenize_query, simple_tokenize
from .train import load_checkpoint


@torch.no_grad()
def word_region_sims(model, ids, mask, img_emb):
    txt = model.encode_text(ids, mask)
    sims = torch.einsum("td,pd->tp", txt[0], img_emb)
    n = int(mask.sum())
    if hasattr(model.scorer, "word_weights"):
        weights = model.scorer.word_weights(txt, mask)[0]
    else:
        weights = mask[0].float() / mask[0].sum().clamp(min=1)
    return sims[:n].cpu().numpy(), weights[:n].cpu().numpy()


def heatmap_figure(image, words, sims, weights, top_words=4, grid=7):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort(-weights)[: min(top_words, len(weights))]
    order = sorted(order.tolist())
    fig, axes = plt.subplots(1, len(order) + 1, figsize=(3 * (len(order) + 1), 3.2))
    if len(order) == 0:
        axes = [axes]
    axes[0].imshow(image)
    axes[0].set_title("image", fontsize=10)
    axes[0].axis("off")
    w_img, h_img = image.size
    for ax, t in zip(axes[1:], order):
        m = torch.from_numpy(sims[t].reshape(grid, grid))[None, None]
        m = F.interpolate(m, size=(h_img, w_img), mode="bilinear", align_corners=False)[0, 0].numpy()
        ax.imshow(image)
        ax.imshow(m, cmap="jet", alpha=0.45)
        ax.set_title(f"'{words[t]}' (w={weights[t]:.2f})", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--regions", required=True, help="one image's (1,49,2048) or (49,2048) array")
    ap.add_argument("--query", required=True)
    ap.add_argument("--output", default="heatmap.png")
    args = ap.parse_args()

    from PIL import Image
    vocab = json.load(open(args.vocab))
    model, _ = load_checkpoint(args.checkpoint, "cpu")
    ids, mask = tokenize_query(args.query, vocab)
    regions = np.load(args.regions).astype(np.float32)
    if regions.ndim == 2:
        regions = regions[None]
    if regions.shape != (1, 49, 2048):
        raise ValueError(f"expected one image's regions with shape (1,49,2048), got {regions.shape}")
    img_emb = model.encode_images(torch.from_numpy(regions))[0]
    sims, weights = word_region_sims(model, ids, mask, img_emb)
    words = simple_tokenize(args.query)[: len(weights)] or ["<unk>"]
    image = Image.open(args.image).convert("RGB")
    fig = heatmap_figure(image, words, sims, weights)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"saved {args.output}")
    print("top words:", [(words[i], round(float(weights[i]), 4)) for i in np.argsort(-weights)[:4]])


if __name__ == "__main__":
    main()
