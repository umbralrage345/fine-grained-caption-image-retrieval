# Fine-Grained Caption-Image Retrieval (word-to-region matching)

Text-to-image retrieval on Flickr30k. Instead of comparing one average vector per sentence with one per image (the global baseline **G**), each word looks for its best-matching image region (7×7 grid = 49 regions) and a learned weight says how much each word matters (**L2**). **L1** is the same with equal word weights. Metric: Recall@1/5/10 on the 1,000 test images (5,000 captions as queries).

Problem statement taken from the paper "Neural Caption-Image Retrieval" (Qian & Lamberti, Stanford CS229); the implementation is our own.

## Results (seed 42, 25 epochs, InfoNCE τ=0.05)

### Text → Image retrieval

| Model | R@1 | R@5 | R@10 | Mean rank | Median rank |
|---|---|---|---|---|---|
| G (global baseline) | 29.28 | 58.68 | 70.52 | 22.14 | 4 |
| **L2 (ours)** | **29.72** | **59.82** | **72.66** | **20.16** | **3** |

### Image → Text retrieval

| Model | R@1 | R@5 | R@10 |
|---|---|---|---|
| G (global baseline) | 38.9 | 69.6 | 81.0 |
| L2 (ours) | 27.7 | 63.0 | 75.9 |

> L2 improves text→image retrieval consistently. Image→text favours G, likely because the global mean-pooling of word vectors aligns well with the 5-caption aggregation used in I2T ranking.

### Text → Image R@10 by query type

| Query type | G | L2 | Δ |
|---|---|---|---|
| Short (≤ 8 words) | 65.4 | 65.4 | 0.0 |
| Long (≥ 12 words) | 72.6 | **76.3** | **+3.7** |
| Multi-object | 70.7 | **74.8** | **+4.1** |
| Spatial relations | 68.5 | **73.2** | **+4.7** |
| Counting | 68.5 | **71.8** | **+3.3** |
| All | 70.5 | 72.7 | +2.2 |

**Key finding:** L2's gains are concentrated on hard, compositional queries (long, multi-object, spatial), consistent with hypothesis H2 — word-level attention matters most when the caption describes multiple things or relations.

---

## Setup

```bash
pip install -r requirements.txt
```

## Run the live demo (laptop, CPU only — no dataset needed)

```bash
python app.py                                        # opens Gradio web page
python app.py --cli "a man riding a bike"            # terminal-only
python app.py --cli "two dogs playing in the snow"
```

The demo compares G and L2 side-by-side and shows the word-to-region heatmap for L2's top result. It starts in ~10 seconds using precomputed `demo_assets/`.

## Evaluator self-check (no data needed)

```bash
python -m src.evaluate --sanity
# Expected: random scores → R@10 ≈ 1%, perfect scores → R@1/10 = 100%
```

## Pipeline

1. Preprocess captions (vocab, ids, masks, GloVe matrix): run in Kaggle notebook, output in `data/`.
2. Extract frozen ResNet-50 region features: output in `features/` (shape N × 49 × 2048, float16).
3. Train G / L1 / L2 (`src/train.py`), evaluate on val and test (`src/evaluate.py`).
4. Analyse by query difficulty (`src/buckets.py`).
5. Package demo assets (`scripts/make_demo_assets.py`) and run the demo (`app.py`).

## Data layout

```
data/      {train,val,test}_captions.npy  (5N, 32) int64
           {train,val,test}_masks.npy     (5N, 32) bool
           {train,val,test}_images.json
           {train,val,test}_captions.json
           vocab.json    glove_matrix.npy (V, 300)
features/  {train,val,test}_regions.npy  (N, 49, 2048) float16
```

Caption `c` belongs to image `c // 5` (Karpathy convention).

## Train on Kaggle (GPU on, Internet on)

```bash
git clone https://github.com/umbralrage345/fine-grained-caption-image-retrieval.git
cd fine-grained-caption-image-retrieval
pip install -q gradio            # everything else is preinstalled on Kaggle

# Paths of the attached archive dataset
D=/kaggle/input/<your-dataset>/data
F=/kaggle/input/<your-dataset>/features

python -m src.evaluate --sanity
# Overfit debug (loss must approach 0)
python -m src.train --config configs/l2_weighted.yaml --data_dir $D --feat_dir $F --overfit 100
# Full runs
python -m src.train --config configs/g_global.yaml    --data_dir $D --feat_dir $F
python -m src.train --config configs/l2_weighted.yaml --data_dir $D --feat_dir $F
python -m src.train --config configs/l1_maxsim.yaml   --data_dir $D --feat_dir $F   # optional
# Bucket analysis
python -m src.buckets --runs g_global l2_weighted --split test --data_dir $D
```

## Build demo assets (Kaggle — needs the raw images)

```bash
python scripts/make_demo_assets.py \
    --runs g_global l2_weighted \
    --data_dir $D --feat_dir $F \
    --images_dir /kaggle/input/datasets/hsankesara/flickr-image-dataset/flickr30k_images/flickr30k_images
```

Download `demo_assets/` from Kaggle output into the repo root on your laptop.

## Test the code without any real data

```bash
python scripts/make_fake_data.py --out_dir data_fake --feat_dir features_fake
python -m src.train --config configs/l2_weighted.yaml \
    --data_dir data_fake --feat_dir features_fake --epochs 5 --run_name fake_l2
```

## Team

See [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md).
