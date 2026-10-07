"""Run:  python tests/test_models.py   (or: pytest tests)"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import torch
import torch.nn.functional as F

from evaluator import compute_metrics, self_check
from losses import symmetric_infonce, vsepp_hard_negative
from models import FineGrainedRetrievalModel
from train import TrainDataset, load_config

SCORERS = ("g", "l1", "l2", "l3")


def make(b=5, t=9, v=100, seed=0):
    torch.manual_seed(seed)
    ids = torch.randint(2, v, (b, t))
    mask = torch.ones(b, t, dtype=torch.bool)
    mask[0, -3:] = False
    mask[1, -1:] = False
    ids[~mask] = 0
    model = FineGrainedRetrievalModel(v).eval()
    return model, ids, mask, torch.randn(b, 49, 2048)


def test_shapes_and_normalisation():
    model, ids, mask, reg = make()
    txt, img = model.encode_text(ids, mask), model.encode_images(reg)
    assert txt.shape == (5, 9, 256) and img.shape == (5, 49, 256)
    assert torch.allclose(txt[mask].norm(dim=-1), torch.ones(int(mask.sum())), atol=1e-5)
    assert torch.allclose(img.norm(dim=-1), torch.ones(5, 49), atol=1e-5)
    assert txt[~mask].abs().max() == 0, "pad vectors must be exactly zero"
    for s in SCORERS:
        assert model.score(txt, mask, img, s).shape == (5, 5)


def test_padding_has_no_effect():
    model, ids, mask, reg = make()
    img = model.encode_images(reg)
    base = {s: model.score(model.encode_text(ids, mask), mask, img, s) for s in SCORERS}
    ids2 = torch.cat([ids, torch.zeros(5, 6, dtype=torch.long)], 1)          # extra pad columns
    mask2 = torch.cat([mask, torch.zeros(5, 6, dtype=torch.bool)], 1)
    ids3 = ids2.clone()
    ids3[~mask2] = torch.randint(2, 100, (int((~mask2).sum()),))             # junk ids under pads
    for s in SCORERS:
        for other in (ids2, ids3):
            diff = (model.score(model.encode_text(other, mask2), mask2, img, s) - base[s]).abs().max()
            assert diff < 1e-5, f"{s}: padding changed score by {diff:.2e}"


def test_l2_weights():
    model, ids, mask, _ = make()
    txt = model.encode_text(ids, mask)
    w = model.word_weights(txt, mask)
    assert torch.allclose(w.sum(-1), torch.ones(5), atol=1e-5)
    assert (w[~mask] == 0).all()
    assert (w[mask] > 0).all()


def test_local_scorers_match_bruteforce():
    model, ids, mask, reg = make(b=4, t=7)
    txt, img = model.encode_text(ids, mask), model.encode_images(reg)
    w2 = model.word_weights(txt, mask)
    l1, l2 = model.score(txt, mask, img, "l1"), model.score(txt, mask, img, "l2")
    for c in range(4):
        n = int(mask[c].sum())
        for i in range(4):
            best = torch.stack([(img[i] @ txt[c, k]).max() for k in range(n)])
            assert torch.allclose(l1[c, i], best.mean(), atol=1e-5)
            assert torch.allclose(l2[c, i], (best * w2[c, :n]).sum(), atol=1e-5)
    g = model.score(txt, mask, img, "g")
    assert torch.allclose(model.score(txt, mask, img, "l3"), 0.5 * (l2 + g), atol=1e-6)


def test_chunking_is_exact():
    model, ids, mask, reg = make(b=7)
    txt, img = model.encode_text(ids, mask), model.encode_images(reg)
    for s in SCORERS:
        full = model.score(txt, mask, img, s, cap_chunk=100, img_chunk=100)
        small = model.score(txt, mask, img, s, cap_chunk=2, img_chunk=3)
        assert torch.allclose(full, small, atol=1e-6), s


def test_gradients_flow():
    model, ids, mask, reg = make()
    model.train()
    for s in SCORERS:
        model.zero_grad()
        symmetric_infonce(model.similarity(ids, mask, reg, s)).backward()
        assert model.image_projection.weight.grad.abs().sum() > 0, s
        assert model.gru.weight_ih_l0.grad.abs().sum() > 0, s
    assert model.word_importance.weight.grad is not None  # L3 uses L2 weights


def test_losses():
    b = 16
    assert symmetric_infonce(torch.eye(b) * 10).item() < 1e-5
    assert abs(symmetric_infonce(torch.zeros(b, b)).item() - math.log(b)) < 1e-5
    big = torch.randn(256, 256) * 0.01  # near-constant random matrix -> ~ log(256)
    assert abs(symmetric_infonce(big, 0.05).item() - math.log(256)) < 0.3
    s = torch.randn(b, b)
    assert abs(symmetric_infonce(s).item() - symmetric_infonce(s.T).item()) < 1e-6
    assert vsepp_hard_negative(torch.eye(b)).item() == 0.0
    # naive hardest-negative check
    s, m, tot = torch.randn(6, 6), 0.2, 0.0
    for i in range(6):
        tot += max(max(m + s[i, j] - s[i, i] for j in range(6) if j != i), 0)
        tot += max(max(m + s[j, i] - s[i, i] for j in range(6) if j != i), 0)
    assert abs(vsepp_hard_negative(s, m).item() - tot / 6) < 1e-5


def test_evaluator_selfcheck_and_mapping():
    rand, perf = self_check(1000)
    assert 0.3 < rand["t2i_r10"] < 2.5, rand["t2i_r10"]            # ~1% chance level
    assert perf["t2i_r1"] == 100 and perf["i2t_r1"] == 100
    # caption c belongs to image c // 5: shift the labels by one -> must NOT be perfect
    n = 50
    sim = torch.zeros(5 * n, n)
    sim[torch.arange(5 * n), (torch.arange(5 * n) // 5 + 1) % n] = 1.0
    assert compute_metrics(sim)[0]["t2i_r1"] == 0.0


def test_one_caption_per_image():
    n, T = 20, 4
    ids = (torch.arange(5 * n)[:, None] * torch.ones(1, T, dtype=torch.long)).numpy()   # id value = caption index
    ds = TrainDataset(np.zeros((n, 49, 2048), np.float16), ids, np.ones((5 * n, T), bool))
    seen = set()
    for _ in range(40):
        for i in range(n):
            _, cid, _, idx = ds[i]
            assert int(cid[0]) // 5 == idx, "caption must belong to its image"
            seen.add(int(cid[0]) % 5)
    assert seen == {0, 1, 2, 3, 4}, "all 5 captions should be sampled over time"


def test_cli_overrides():
    cfg = load_config(["--model", "l1", "--epochs", "3", "--batch-size", "7", "--lr", "0.01", "--temperature", "0.1",
                       "--seed", "1", "--no-in-memory", "--config", "configs/l2_weighted.yaml"])
    assert cfg["model"] == "l1" and cfg["epochs"] == 3 and cfg["batch_size"] == 7  # CLI beats YAML
    assert cfg["lr"] == 0.01 and cfg["temperature"] == 0.1 and cfg["in_memory"] is False
    assert load_config(["--config", "configs/l2_weighted.yaml"])["model"] == "l2"   # YAML beats default


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("All tests passed.")
