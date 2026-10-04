# Data and Model Interface Contracts

Both persons agreed on these contracts before parallel development began.
Person B can build and test against random tensors of these exact shapes before Person A's real data exists.

## File Formats

| Item | Path | Shape / Format |
|---|---|---|
| Region features | `features/{split}_regions.npy` | `(N, 49, 2048)` float16, ordered like image list |
| Image list | `data/{split}_images.json` | list of filenames in feature order |
| Caption ids | `data/{split}_captions.npy` | `(5N, 32)` int64; caption `c` → image `c // 5` |
| Caption masks | `data/{split}_masks.npy` | `(5N, 32)` bool, True = real word |
| Caption text | `data/{split}_captions.json` | per image: list of 5 caption strings |
| Vocabulary | `data/vocab.json` | word → id; 0 = pad, 1 = unknown |
| GloVe matrix | `data/glove_matrix.npy` | `(vocab_size, 300)` float32 |

## Embedding Size

All projected vectors: **256-d**.

## Model Interface

```python
# Image encoder
image_vecs = model.encode_images(regions)   # (B, 49, 2048) → (B, 49, 256)

# Text encoder
text_vecs  = model.encode_text(ids, mask)   # ids: (B, T), mask: (B, T) → (B, T, 256)

# Scorer
scores     = model.score(text_vecs, mask, image_vecs)  # → (captions, images)
```

All output vectors must be **L2-normalized**.

## Evaluation Output

```python
{
  "t2i_r1":   float,
  "t2i_r5":   float,
  "t2i_r10":  float,
  "i2t_r1":   float,
  "i2t_r5":   float,
  "i2t_r10":  float,
  "t2i_mean_rank":   float,
  "t2i_median_rank": float,
  "summed_recall":   float,
  "per_caption_ranks": np.ndarray  # shape (num_captions,)
}
```

## Results Files

| File | Description |
|---|---|
| `results/ranks/{run}_test.npy` | one rank per test caption |
| `results/results.csv` | one row per run/split: run_name, scorer, loss, seed, date, all metrics |

## Config Files

One YAML per experiment in `configs/`:
- `g_global.yaml`
- `l1_maxsim.yaml`
- `l2_weighted.yaml`
- `l3_hybrid.yaml` (optional)

## Git Rules

- `main` always works
- One branch per task
- The other person reviews each pull request
- Small commits with clear messages from both
- **Never commit**: data, features, raw images, or large checkpoints
