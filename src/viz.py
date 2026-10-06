"""Visualization (Person B): which image region does each word match best?

For a caption and one image we compute word-by-region cosines (T x 49) and
draw, for the most important words, the 7x7 similarity map upsampled over the
image.
"""
import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def word_region_sims(model, ids, mask, img_emb):
    """ids/mask: (1, T). img_emb: (P, D) projected regions of ONE image.

    Returns (sims (T_real, P) numpy, word_weights (T_real,) numpy).
    """
    txt = model.encode_text(ids, mask)                       # (1, T, D)
    sims = torch.einsum("td,pd->tp", txt[0], img_emb)        # (T, P)
    n = int(mask.sum())
    if hasattr(model.scorer, "word_weights"):
        w = model.scorer.word_weights(txt, mask)[0]
    else:
        w = mask[0].float() / mask[0].sum()
    return sims[:n].cpu().numpy(), w[:n].cpu().numpy()


def heatmap_figure(image, words, sims, weights, top_words=4, grid=7):
    """image: PIL image. words: list[str]. Returns a matplotlib Figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort(-weights)[:top_words]
    order = sorted(order.tolist())
    fig, axes = plt.subplots(1, len(order) + 1, figsize=(3 * (len(order) + 1), 3.2))
    axes[0].imshow(image)
    axes[0].set_title("image", fontsize=10)
    axes[0].axis("off")
    w_img, h_img = image.size
    for ax, t in zip(axes[1:], order):
        m = torch.from_numpy(sims[t].reshape(grid, grid))[None, None]
        m = F.interpolate(m, size=(h_img, w_img), mode="bilinear", align_corners=False)[0, 0].numpy()
        ax.imshow(image)
        ax.imshow(m, cmap="jet", alpha=0.45)
        ax.set_title(f"'{words[t]}'  (w={weights[t]:.2f})", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    return fig
