import torch
import torch.nn.functional as F


def symmetric_infonce(similarity, temperature=0.05):
    """Symmetric image-text InfoNCE with diagonal positives."""
    if similarity.ndim != 2 or similarity.shape[0] != similarity.shape[1]:
        raise ValueError("InfoNCE expects a square similarity matrix.")
    logits = similarity / temperature
    target = torch.arange(logits.size(0), device=logits.device)
    loss_t2i = F.cross_entropy(logits, target)
    loss_i2t = F.cross_entropy(logits.T, target)
    return 0.5 * (loss_t2i + loss_i2t)


def vsepp_hard_negative(similarity, margin=0.2):
    """VSE++-style hardest-negative bidirectional hinge loss."""
    n = similarity.size(0)
    diagonal = similarity.diag().view(n, 1)
    cost_s = (margin + similarity - diagonal).clamp_min(0)
    cost_im = (margin + similarity - diagonal.T).clamp_min(0)

    eye = torch.eye(n, device=similarity.device, dtype=torch.bool)
    cost_s = cost_s.masked_fill(eye, 0)
    cost_im = cost_im.masked_fill(eye, 0)

    return cost_s.max(dim=1).values.mean() + cost_im.max(dim=0).values.mean()
