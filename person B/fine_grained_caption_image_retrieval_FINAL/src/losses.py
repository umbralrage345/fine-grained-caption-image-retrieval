"""Losses (Person B).

S is the (B, B) batch similarity matrix with S[i, j] = image i vs caption j.
The diagonal holds the true pairs; every off-diagonal entry is a negative.
"""
import torch
import torch.nn.functional as F


def info_nce(S, temperature=0.05):
    """Symmetric cross-entropy over the batch (CLIP-style)."""
    logits = S / temperature
    y = torch.arange(S.size(0), device=S.device)
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.t(), y)) / 2


def vsepp(S, margin=0.2):
    """Hardest-negative hinge loss (VSE++). Only the worst negative per positive counts."""
    pos = S.diag().view(-1, 1)
    cost_cap = (margin + S - pos).clamp(min=0)         # image vs wrong captions
    cost_img = (margin + S - pos.t()).clamp(min=0)     # caption vs wrong images
    eye = torch.eye(S.size(0), device=S.device, dtype=torch.bool)
    cost_cap = cost_cap.masked_fill(eye, 0)
    cost_img = cost_img.masked_fill(eye, 0)
    return (cost_cap.max(dim=1)[0].mean() + cost_img.max(dim=0)[0].mean())


def get_loss(name, temperature=0.05, margin=0.2):
    if name == "info_nce":
        return lambda S: info_nce(S, temperature)
    if name == "vsepp":
        return lambda S: vsepp(S, margin)
    raise ValueError(f"unknown loss '{name}' (use info_nce or vsepp)")
