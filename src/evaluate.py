"""
src/evaluate.py  (Person A — Task A5)
--------------------------------------
Evaluator for text-to-image and image-to-text retrieval.

Usage (CLI):
  python src/evaluate.py --run g_global --split test
  python src/evaluate.py --self_check          # sanity check only

Returns a dict with:
  t2i_r1, t2i_r5, t2i_r10
  i2t_r1, i2t_r5, i2t_r10
  t2i_mean_rank, t2i_median_rank
  summed_recall
  per_caption_ranks  (np.ndarray)
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F


CHUNK_SIZE = 128  # captions scored per chunk to limit VRAM/RAM


def recall_at(ranks: np.ndarray, k: int) -> float:
    return float((ranks <= k).mean() * 100)


def evaluate(
    model,
    data_dir: str,
    features_dir: str,
    split: str = "test",
    chunk_size: int = CHUNK_SIZE,
    device: str = "cpu",
) -> dict:
    """
    Full evaluation loop.

    model must implement:
      encode_images(regions: Tensor (B,49,2048)) -> (B,49,256)
      encode_text(ids: Tensor (B,T), mask: Tensor (B,T)) -> (B,T,256)
      score(text_vecs, mask, image_vecs) -> (captions, images)
    """
    model.eval()

    # ------------------------------------------------------------------ #
    # 1. Load data
    # ------------------------------------------------------------------ #
    cap_ids  = torch.from_numpy(np.load(os.path.join(data_dir, f"{split}_captions.npy")))
    cap_mask = torch.from_numpy(np.load(os.path.join(data_dir, f"{split}_masks.npy")))
    regions  = np.load(os.path.join(features_dir, f"{split}_regions.npy")).astype(np.float32)
    # cap_ids  : (5N, 32)
    # cap_mask : (5N, 32)
    # regions  : (N, 49, 2048)

    num_images   = regions.shape[0]
    num_captions = cap_ids.shape[0]
    assert num_captions == 5 * num_images

    # ------------------------------------------------------------------ #
    # 2. Encode gallery images once
    # ------------------------------------------------------------------ #
    image_vecs_list = []
    with torch.no_grad():
        for start in range(0, num_images, chunk_size):
            batch = torch.from_numpy(regions[start : start + chunk_size]).to(device)
            vecs  = model.encode_images(batch)   # (B, 49, 256)
            image_vecs_list.append(vecs.cpu())
    image_vecs = torch.cat(image_vecs_list, dim=0)  # (N, 49, 256)

    # ------------------------------------------------------------------ #
    # 3. Score captions vs gallery in chunks
    # ------------------------------------------------------------------ #
    score_matrix = torch.zeros(num_captions, num_images)  # (5N, N)

    with torch.no_grad():
        for start in range(0, num_captions, chunk_size):
            ids_chunk  = cap_ids [start : start + chunk_size].to(device)  # (C, 32)
            mask_chunk = cap_mask[start : start + chunk_size].to(device)  # (C, 32)

            # Trim trailing padding to the longest real caption in this chunk
            max_len = int(mask_chunk.sum(dim=1).max().clamp(min=1).item())
            ids_chunk  = ids_chunk [:, :max_len]
            mask_chunk = mask_chunk[:, :max_len]

            text_vecs = model.encode_text(ids_chunk, mask_chunk)  # (C, T, 256)

            # Score against every image — chunked to avoid huge tensors
            chunk_scores = model.score(text_vecs, mask_chunk, image_vecs.to(device))  # (C, N)
            score_matrix[start : start + chunk_scores.shape[0]] = chunk_scores.cpu()

    # ------------------------------------------------------------------ #
    # 4. Text-to-image ranks
    # ------------------------------------------------------------------ #
    # For caption c, its true image is c // 5
    t2i_ranks = np.empty(num_captions, dtype=np.int64)
    scores_np  = score_matrix.numpy()

    for c in range(num_captions):
        true_img = c // 5
        true_score = scores_np[c, true_img]
        # rank = 1 + number of images with strictly higher score
        t2i_ranks[c] = 1 + int((scores_np[c] > true_score).sum())

    # ------------------------------------------------------------------ #
    # 5. Image-to-text ranks  (best of 5 captions)
    # ------------------------------------------------------------------ #
    i2t_ranks = np.empty(num_images, dtype=np.int64)

    for img in range(num_images):
        cap_start = img * 5
        cap_end   = cap_start + 5
        # For each caption of this image, rank it among all captions of the gallery
        # score_matrix transposed: (N, 5N) → scores per image vs all captions
        # We want: for caption c, rank = 1 + #{captions with higher similarity to img}
        img_scores = scores_np[:, img]  # (5N,) score of each caption vs this image
        best_rank = num_captions
        for c in range(cap_start, cap_end):
            true_score = img_scores[c]
            rank = 1 + int((img_scores > true_score).sum())
            best_rank = min(best_rank, rank)
        i2t_ranks[img] = best_rank

    # ------------------------------------------------------------------ #
    # 6. Aggregate metrics
    # ------------------------------------------------------------------ #
    results = {
        "t2i_r1":          recall_at(t2i_ranks, 1),
        "t2i_r5":          recall_at(t2i_ranks, 5),
        "t2i_r10":         recall_at(t2i_ranks, 10),
        "i2t_r1":          recall_at(i2t_ranks, 1),
        "i2t_r5":          recall_at(i2t_ranks, 5),
        "i2t_r10":         recall_at(i2t_ranks, 10),
        "t2i_mean_rank":   float(t2i_ranks.mean()),
        "t2i_median_rank": float(np.median(t2i_ranks)),
        "summed_recall":   0.0,                          # filled below
        "per_caption_ranks": t2i_ranks,
    }
    results["summed_recall"] = (
        results["t2i_r1"] + results["t2i_r5"] + results["t2i_r10"] +
        results["i2t_r1"] + results["i2t_r5"] + results["i2t_r10"]
    )
    return results


# ------------------------------------------------------------------ #
# Self-check utilities
# ------------------------------------------------------------------ #

class _RandomModel:
    """Returns random unit scores — for the lower-bound self-check."""
    def encode_images(self, regions):
        B = regions.shape[0]
        v = torch.randn(B, 49, 256)
        return F.normalize(v, dim=-1)

    def encode_text(self, ids, mask):
        B, T = ids.shape
        v = torch.randn(B, T, 256)
        return F.normalize(v, dim=-1)

    def score(self, text_vecs, mask, image_vecs):
        C, N = text_vecs.shape[0], image_vecs.shape[0]
        return torch.randn(C, N)


class _PerfectModel:
    """Returns similarity = 1 for true pair, 0 elsewhere — upper-bound check."""
    def __init__(self, num_captions, num_images):
        self.num_captions = num_captions
        self.num_images   = num_images
        self._call = 0

    def encode_images(self, regions):
        return F.normalize(torch.randn(regions.shape[0], 49, 256), dim=-1)

    def encode_text(self, ids, mask):
        return F.normalize(torch.randn(ids.shape[0], ids.shape[1], 256), dim=-1)

    def score(self, text_vecs, mask, image_vecs):
        C = text_vecs.shape[0]
        N = image_vecs.shape[0]
        mat = torch.zeros(C, N)
        # The caption indices passed in order; derive global offset from call count
        for local_c in range(C):
            true_img = (self._call * CHUNK_SIZE + local_c) // 5
            if true_img < N:
                mat[local_c, true_img] = 1.0
        self._call += 1
        return mat


def self_check(data_dir: str, features_dir: str, split: str = "test") -> None:
    """Verify the evaluator with random (≈1% R@10) and perfect (100% R@10) models."""
    import tempfile, shutil

    # Build tiny synthetic data if real data not present
    if not os.path.isfile(os.path.join(data_dir, f"{split}_captions.npy")):
        print("  [self_check] Real data not found — using synthetic 50-image gallery.")
        tmp = tempfile.mkdtemp()
        _make_synthetic(tmp, tmp, split, N=50)
        data_dir2, features_dir2 = tmp, tmp
    else:
        data_dir2, features_dir2 = data_dir, features_dir

    print("  [self_check] Random model (expect R@10 ≈ 1% on 1000-image gallery):")
    r = _run_check(_RandomModel(), data_dir2, features_dir2, split)
    print(f"    T2I R@1={r['t2i_r1']:.1f}  R@10={r['t2i_r10']:.1f}")

    num_images = np.load(os.path.join(features_dir2, f"{split}_regions.npy")).shape[0]
    num_captions = num_images * 5
    print("  [self_check] Perfect model (expect R@10 = 100%):")
    r = _run_check(_PerfectModel(num_captions, num_images), data_dir2, features_dir2, split)
    print(f"    T2I R@1={r['t2i_r1']:.1f}  R@10={r['t2i_r10']:.1f}")

    if data_dir2 != data_dir:
        shutil.rmtree(tmp)


def _run_check(model, data_dir, features_dir, split):
    return evaluate(model, data_dir, features_dir, split)


def _make_synthetic(data_dir, features_dir, split, N=50):
    """Create tiny fake arrays matching the contract shapes."""
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(features_dir, exist_ok=True)
    ids   = np.zeros((5*N, 32), dtype=np.int64)
    masks = np.ones( (5*N, 32), dtype=bool)
    np.save(os.path.join(data_dir, f"{split}_captions.npy"), ids)
    np.save(os.path.join(data_dir, f"{split}_masks.npy"),    masks)
    regions = np.random.randn(N, 49, 2048).astype(np.float16)
    np.save(os.path.join(features_dir, f"{split}_regions.npy"), regions)
    with open(os.path.join(data_dir, f"{split}_images.json"), "w") as f:
        json.dump([f"{i:06d}.jpg" for i in range(N)], f)


# ------------------------------------------------------------------ #
# CLI entry point
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(description="Run evaluation or self-check")
    parser.add_argument("--run",          default=None,  help="Run name (loads checkpoint)")
    parser.add_argument("--split",        default="test")
    parser.add_argument("--data_dir",     default="data")
    parser.add_argument("--features_dir", default="features")
    parser.add_argument("--results_dir",  default="results")
    parser.add_argument("--self_check",   action="store_true")
    args = parser.parse_args()

    if args.self_check:
        self_check(args.data_dir, args.features_dir, args.split)
        return

    if args.run is None:
        parser.error("--run is required unless --self_check is set")

    # Load model (Person B's trainer saves checkpoints)
    ckpt_path = os.path.join("checkpoints", f"{args.run}_best.pt")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # Import here to avoid circular imports at module level
    from src.model import RetrievalModel  # type: ignore  # noqa: F401
    ckpt = torch.load(ckpt_path, map_location="cpu")
    # Model instantiation is handled by Person B's trainer; we load state here.
    # For now, print a reminder.
    print(f"[evaluate.py] Checkpoint found: {ckpt_path}")
    print("  Integrate with Person B's RetrievalModel to evaluate.")


if __name__ == "__main__":
    main()
