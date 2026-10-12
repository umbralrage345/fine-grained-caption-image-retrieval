import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.models import Retriever
from src.losses import info_nce, vsepp
from src.data import CachedRetrievalDataset
from src.evaluate import recall_from_scores, sanity_check


def make(b=5, t=9, v=100):
    torch.manual_seed(0)
    ids = torch.randint(2, v, (b, t))
    mask = torch.ones(b, t, dtype=torch.bool)
    mask[0, -3:] = False
    mask[1, -1:] = False
    ids[~mask] = 0
    return Retriever(v).eval(), ids, mask, torch.randn(b, 49, 2048)


def test_shapes_normalization_and_scores():
    model, ids, mask, reg = make()
    txt, img = model.encode_text(ids, mask), model.encode_images(reg)
    assert txt.shape == (5, 9, 256)
    assert img.shape == (5, 49, 256)
    assert torch.allclose(txt[mask].norm(dim=-1), torch.ones(int(mask.sum())), atol=1e-5)
    assert torch.allclose(img.norm(dim=-1), torch.ones(5, 49), atol=1e-5)
    assert txt[~mask].abs().max() == 0
    for scorer in ("global", "late_plain", "late_weighted", "hybrid"):
        assert model.score(txt, mask, img).shape == (5, 5)
        model.scorer_name = scorer
        model.scorer = __import__("src.models", fromlist=["build_scorer"]).build_scorer(scorer, 256)
        assert model.score(txt, mask, img).shape == (5, 5)


def test_padding_invariance():
    model, ids, mask, reg = make()
    img = model.encode_images(reg)
    base = model.score(model.encode_text(ids, mask), mask, img)
    ids2 = torch.cat([ids, torch.randint(2, 100, (5, 6))], 1)
    mask2 = torch.cat([mask, torch.zeros(5, 6, dtype=torch.bool)], 1)
    out = model.score(model.encode_text(ids2, mask2), mask2, img)
    assert torch.allclose(base, out, atol=1e-5)


def test_l2_weights_sum_to_one():
    model, ids, mask, _ = make()
    txt = model.encode_text(ids, mask)
    w = model.scorer.word_weights(txt, mask)
    assert torch.allclose(w.sum(-1), torch.ones(5), atol=1e-5)
    assert (w[~mask] == 0).all()


def test_local_matches_bruteforce():
    model, ids, mask, reg = make(b=4, t=7)
    txt, img = model.encode_text(ids, mask), model.encode_images(reg)
    model.scorer = __import__("src.models", fromlist=["build_scorer"]).build_scorer("late_plain", 256)
    l1 = model.score(txt, mask, img)
    for c in range(4):
        n = int(mask[c].sum())
        for i in range(4):
            best = torch.stack([(txt[c, k] @ img[i].t()).max() for k in range(n)])
            assert torch.allclose(l1[c, i], best.mean(), atol=1e-5)


def test_losses():
    b = 16
    assert info_nce(torch.eye(b) * 10).item() < 1e-5
    assert abs(info_nce(torch.zeros(b, b)).item() - math.log(b)) < 1e-5
    assert vsepp(torch.eye(b)).item() == 0.0


def test_evaluator_sanity_and_mapping():
    sanity_check(100)
    scores = torch.zeros(25, 5)
    scores[torch.arange(25), torch.arange(25) // 5] = 1
    metrics, ranks = recall_from_scores(scores)
    assert metrics["t2i_R@1"] == 100.0
    assert np.all(ranks == 1)


def test_gradients_flow():
    model, ids, mask, reg = make()
    model.train()
    S = model.similarity(reg, ids, mask)
    info_nce(S).backward()
    assert model.image_head.proj.weight.grad is not None
    assert model.text_encoder.gru.weight_ih_l0.grad is not None


def test_one_caption_per_image():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        p = Path(td); (p / "data").mkdir(); (p / "features").mkdir()
        n, t = 20, 4
        np.save(p / "features/train_regions.npy", np.zeros((n,49,2048), np.float16))
        ids = np.arange(5*n)[:,None].repeat(t,1)
        masks = np.ones((5*n,t), bool)
        np.save(p / "data/train_captions.npy", ids)
        np.save(p / "data/train_masks.npy", masks)
        ds = CachedRetrievalDataset("train", str(p/"data"), str(p/"features"), in_memory=True)
        for i in range(n):
            _, cap, _ = ds[i]
            assert int(cap[0]) // 5 == i


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
