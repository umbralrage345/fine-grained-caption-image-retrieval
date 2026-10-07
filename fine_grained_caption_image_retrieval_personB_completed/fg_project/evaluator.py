"""Retrieval evaluator (Person B placeholder, same output contract as Person A's A5).

Caption c belongs to image c // 5. Ranks are 1-based:
    t2i rank = 1 + number of images scoring strictly higher than the true image
    i2t rank = best (smallest) rank among the image's 5 captions
"""
import numpy as np
import torch


def compute_metrics(sim):
    """sim: (5N captions x N images) tensor. Returns (metrics dict, t2i ranks ndarray)."""
    sim = sim.float().cpu()
    C, N = sim.shape
    assert C == 5 * N, f"expected 5N captions, got {C} captions for {N} images"
    cap = torch.arange(C)
    pos = sim[cap, cap // 5]
    t2i = 1 + (sim > pos[:, None]).sum(1)

    simT = sim.T                                              # (N, C)
    own_idx = 5 * torch.arange(N)[:, None] + torch.arange(5)  # (N, 5)
    own = simT.gather(1, own_idx)                             # (N, 5)
    i2t = torch.empty(N, dtype=torch.long)
    for a in range(0, N, 100):                                # chunked: keeps memory small
        i2t[a:a + 100] = (1 + (simT[a:a + 100, None, :] > own[a:a + 100, :, None]).sum(-1)).min(1).values

    m = {}
    for name, r in (("t2i", t2i), ("i2t", i2t)):
        for k in (1, 5, 10):
            m[f"{name}_r{k}"] = 100.0 * (r <= k).float().mean().item()
        m[f"{name}_mean_rank"] = r.float().mean().item()
        m[f"{name}_median_rank"] = r.float().median().item()
    m["rsum"] = sum(m[f"{n}_r{k}"] for n in ("t2i", "i2t") for k in (1, 5, 10))
    return m, t2i.numpy()


@torch.no_grad()
def evaluate(model, regions, ids, mask, scorer, device, cap_chunk=64, img_chunk=256):
    """regions (N,49,2048) array, ids/mask (5N,T) arrays -> (metrics, t2i ranks)."""
    model.eval()
    N = len(regions)
    gallery = torch.cat([
        model.encode_images(torch.from_numpy(np.asarray(regions[a:a + 256], dtype=np.float32)).to(device))
        for a in range(0, N, 256)])
    rows = []
    for a in range(0, 5 * N, cap_chunk):
        i_, m_ = ids[a:a + cap_chunk], mask[a:a + cap_chunk]
        t_max = max(int(np.asarray(m_).sum(1).max()), 1)       # trim padding in this chunk
        i_ = torch.as_tensor(np.asarray(i_[:, :t_max]), dtype=torch.long, device=device)
        m_ = torch.as_tensor(np.asarray(m_[:, :t_max]), dtype=torch.bool, device=device)
        rows.append(model.score(model.encode_text(i_, m_), m_, gallery, scorer, cap_chunk, img_chunk).cpu())
    return compute_metrics(torch.cat(rows))


def self_check(n_images=1000, seed=0):
    """Random scores -> ~1% R@10; perfect scores -> 100%."""
    g = torch.Generator().manual_seed(seed)
    rand, _ = compute_metrics(torch.rand(5 * n_images, n_images, generator=g))
    perfect = torch.zeros(5 * n_images, n_images)
    perfect[torch.arange(5 * n_images), torch.arange(5 * n_images) // 5] = 1.0
    perf, _ = compute_metrics(perfect)
    return rand, perf


if __name__ == "__main__":
    r, p = self_check()
    print(f"random:  t2i R@10={r['t2i_r10']:.2f}% (expect ~1%)")
    print(f"perfect: t2i R@10={p['t2i_r10']:.2f}% (expect 100%)")
