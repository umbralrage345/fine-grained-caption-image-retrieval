"""Evaluation (Person A).

Protocol: gallery = all images of a split, queries = their 5N captions.
Caption c belongs to image c // 5.

    python -m src.evaluate --sanity                       # check the evaluator itself
    python -m src.evaluate --ckpt checkpoints/l2/best.pt --split test
"""
import argparse

import numpy as np
import torch

from .data import load_split_arrays


# --------------------------------------------------------------------------
# Metrics from a score matrix
# --------------------------------------------------------------------------
def recall_from_scores(scores, ks=(1, 5, 10)):
    """scores: (5N, N) tensor, scores[c, i] = caption c vs image i.

    Returns (metrics dict, t2i_ranks array of length 5N, 1 = best).
    """
    scores = scores.float()
    n_cap, n_img = scores.shape
    assert n_cap == 5 * n_img, f"expected 5 captions per image, got {n_cap} vs {n_img}"

    # text -> image
    gt = torch.arange(n_cap, device=scores.device) // 5
    correct = scores[torch.arange(n_cap, device=scores.device), gt]
    t2i = (scores > correct[:, None]).sum(1) + 1                 # (5N,)

    # image -> text: best rank over the image's 5 captions
    st = scores.t()                                              # (N, 5N)
    idx = torch.arange(n_img, device=scores.device)[:, None] * 5 + torch.arange(5, device=scores.device)
    gt_scores = torch.gather(st, 1, idx)                         # (N, 5)
    i2t = (st[:, :, None] > gt_scores[:, None, :]).sum(1) + 1    # (N, 5)
    i2t = i2t.min(dim=1).values

    m = {}
    for k in ks:
        m[f"t2i_R@{k}"] = 100.0 * (t2i <= k).float().mean().item()
        m[f"i2t_R@{k}"] = 100.0 * (i2t <= k).float().mean().item()
    m["t2i_meanrank"] = t2i.float().mean().item()
    m["t2i_medrank"] = t2i.float().median().item()
    m["rsum"] = sum(m[f"t2i_R@{k}"] + m[f"i2t_R@{k}"] for k in ks)
    return m, t2i.cpu().numpy()


# --------------------------------------------------------------------------
# Computing scores for a model
# --------------------------------------------------------------------------
@torch.no_grad()
def encode_gallery(model, regions, device, chunk=256):
    out = []
    for s in range(0, regions.shape[0], chunk):
        r = torch.from_numpy(np.asarray(regions[s:s + chunk], dtype=np.float32)).to(device)
        out.append(model.encode_images(r))
    return torch.cat(out)                                        # (N, P, D)


@torch.no_grad()
def score_matrix(model, img_emb, ids, masks, device, cap_chunk=64, img_chunk=250):
    """Chunked so memory stays small. Returns (5N, N) on CPU."""
    ids = torch.as_tensor(ids)
    masks = torch.as_tensor(masks)
    rows = []
    for s in range(0, ids.shape[0], cap_chunk):
        i, m = ids[s:s + cap_chunk].to(device), masks[s:s + cap_chunk].to(device)
        t_eff = int(m.sum(1).max().clamp(min=1))                 # trim padding -> faster
        i, m = i[:, :t_eff], m[:, :t_eff]
        txt = model.encode_text(i, m)
        cols = [model.score(txt, m, img_emb[j:j + img_chunk]).cpu()
                for j in range(0, img_emb.shape[0], img_chunk)]
        rows.append(torch.cat(cols, dim=1))
    return torch.cat(rows)


@torch.no_grad()
def evaluate_model(model, split, data_dir, feat_dir, device, limit=None, in_memory=True):
    model.eval()
    regions, ids, masks = load_split_arrays(split, data_dir, feat_dir, in_memory, limit)
    img_emb = encode_gallery(model, regions, device)
    scores = score_matrix(model, img_emb, ids, masks, device)
    return recall_from_scores(scores)


# --------------------------------------------------------------------------
# Sanity check of the evaluator itself
# --------------------------------------------------------------------------
def sanity_check(n_img=1000, seed=0):
    g = torch.Generator().manual_seed(seed)
    rand = torch.rand(5 * n_img, n_img, generator=g)
    m, _ = recall_from_scores(rand)
    print(f"random scores  -> t2i R@10 = {m['t2i_R@10']:.2f}% (expect ~{1000 / n_img:.1f}%)")

    perfect = torch.zeros(5 * n_img, n_img)
    perfect[torch.arange(5 * n_img), torch.arange(5 * n_img) // 5] = 1.0
    m, _ = recall_from_scores(perfect)
    print(f"perfect scores -> t2i R@1  = {m['t2i_R@1']:.2f}%, i2t R@1 = {m['i2t_R@1']:.2f}% (expect 100)")
    assert m["t2i_R@1"] == 100.0 and m["i2t_R@1"] == 100.0
    print("evaluator sanity check passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--ckpt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--feat_dir", default="features")
    args = ap.parse_args()
    if args.sanity:
        sanity_check()
    else:
        from .train import load_checkpoint
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model, _ = load_checkpoint(args.ckpt, dev)
        metrics, _ = evaluate_model(model, args.split, args.data_dir, args.feat_dir, dev)
        for k, v in metrics.items():
            print(f"{k}: {v:.2f}")
