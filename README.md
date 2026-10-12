# Fine-Grained Caption-Image Retrieval (word-to-region matching)

Text-to-image retrieval on Flickr30k. Instead of comparing one average vector per sentence with one per image (the global baseline **G**), each word looks for its best-matching image region (7×7 grid = 49 regions) and a learned weight determines how much each word matters (**L2**). **L1** is the corresponding unweighted local model with uniform word weights. Evaluation is performed on the standard 1,000 Flickr30k test images (5,000 captions as queries).

Problem formulation based on "Neural Caption-Image Retrieval" (Qian & Lamberti, Stanford CS229); model implementation, late interaction scoring, and training pipeline are our own.

---

## Benchmark Results (seed 42, 25 epochs, InfoNCE τ=0.05)

### Text → Image Retrieval (Primary Task)

| Model | R@1 (%) | R@5 (%) | R@10 (%) | Mean Rank | Median Rank |
|---|---:|---:|---:|---:|---:|
| G (Global Baseline) | 29.28 | 58.68 | 70.52 | 22.14 | 4.0 |
| **L2 (Weighted Local - Ours)** | **29.72** | **59.82** | **72.66** | **20.16** | **3.0** |
| *Difference (L2 − G)* | *+0.44 pp* | *+1.14 pp* | *+2.14 pp* | *-1.98* | *-1.0* |

### Image → Text Retrieval

| Model | R@1 (%) | R@5 (%) | R@10 (%) |
|---|---:|---:|---:|
| **G (Global Baseline)** | **38.90** | **69.60** | **81.00** |
| L2 (Weighted Local - Ours) | 27.70 | 63.00 | 75.90 |
| *Difference (L2 − G)* | *-11.20 pp* | *-6.60 pp* | *-5.10 pp* |

**Summed Recall:** G = **347.98** vs. L2 = **328.80**

### Text → Image Recall@10 by Query Difficulty (5,000 Test Captions)

| Query Category | Heuristic / Description | Captions ($N$) | G R@10 (%) | L2 R@10 (%) | Difference |
|---|---|---:|---:|---:|---:|
| **Short** | $\le 8$ words | 1,148 | 65.4 | 65.4 | 0.0 pp |
| **Long** | $\ge 12$ words | 2,447 | 72.6 | **76.3** | **+3.7 pp** |
| **Multi-Object** | Contains *and*, *with*, *while*, *next to*, *holding* | 2,329 | 70.7 | **74.8** | **+4.1 pp** |
| **Spatial** | Contains *next to*, *behind*, *under*, *in front of*, etc. | 619 | 68.5 | **73.2** | **+4.7 pp** |
| **Counting** | Contains number words (*two*, *group*, *pair*, etc.) | 1,364 | 68.5 | **71.8** | **+3.3 pp** |
| **All Captions** | Full test split | 5,000 | 70.5 | **72.7** | **+2.2 pp** |

**Scientific Takeaway:** L2's retrieval gains are concentrated on compositional, multi-entity captions (+4.7 pp on spatial, +4.1 pp on multi-object). On simple, short captions (≤ 8 words), global sentence vectors already capture the single concept cleanly (0.0 pp delta). Because L1 lacks a verified real-data run, hypothesis H3 (learned vs. uniform weights) is reported as unverified.

---

## Repository Structure

```
.
├── configs/             # Experiment configs (g_global, l1_maxsim, l2_weighted, l3_hybrid)
├── demo/                # Review-day runbook & usage guides
│   └── REVIEW_DAY_RUNBOOK.md
├── demo_assets/         # Compact demo metadata & thumbnails
│   ├── gallery.json     # Test image filenames and reference captions (1,000 entries)
│   ├── vocab.json       # Vocabulary token-to-id mapping (7,415 tokens)
│   └── thumbs/          # 1,000 real Flickr30k test thumbnails (256x256 RGB JPEG)
├── presentation/        # Project defense presentation deliverables
│   ├── Fine_Grained_Retrieval_Final.pptx   # Final 19-slide presentation
│   ├── RESULTS_REFERENCE.md               # Exact verified metric reference sheet
│   └── SPEAKER_NOTES.md                   # 6-minute presentation script & Q&A defenses
├── results/             # Genuine experimental results & training logs
│   ├── buckets.csv      # Query-difficulty Recall@10 breakdown
│   ├── results.csv      # Test & validation retrieval metrics
│   └── logs/            # Epoch-by-epoch training logs
├── scripts/             # Reproducibility & verification tools
│   ├── audit_provenance.py       # Checkpoint & gallery alignment auditor
│   ├── fetch_test_thumbnails.py  # Utility to download 1,000 test thumbnails from HF
│   ├── make_demo_assets.py       # Packages trained models into demo assets
│   ├── make_fake_data.py         # Generates synthetic data for pipeline smoke-tests
│   └── verify_all.py             # Full automated integrity verification suite
├── src/                 # Core model & pipeline implementation
│   ├── buckets.py       # Query tagging & difficulty bucket analysis
│   ├── data.py          # Flickr30k dataset loading, tokenization, & GloVe embedding
│   ├── evaluate.py      # Chunked score matrix computation & rank evaluation
│   ├── features.py      # ResNet-50 layer-4 (7x7 -> 49x2048) feature extractor
│   ├── losses.py        # Symmetric InfoNCE & VSE++ ranking losses
│   ├── models.py        # ImageHead, TextEncoder, GlobalScorer, LateInteraction
│   ├── train.py         # AdamW trainer with validation checkpoint selection
│   └── viz.py           # Word-to-region 7x7 similarity heatmap generator
├── CONTRIBUTIONS.md     # Author contributions & AI disclosure
├── README.md            # Project documentation & benchmark results
└── requirements.txt     # Python dependencies
```

---

## Setup & Quick Start

```bash
# Clone repository
git clone https://github.com/umbralrage345/fine-grained-caption-image-retrieval.git
cd fine-grained-caption-image-retrieval

# Install dependencies
pip install -r requirements.txt
```

---

## Running the Live Demo (CPU-Only)

The demo runs locally in ~5 seconds on standard laptop hardware using the precomputed test gallery assets and real 256×256 Flickr30k photographs.

```bash
# Launch interactive Gradio web interface (http://127.0.0.1:7860)
python app.py

# Or run terminal CLI query
python app.py --cli "a man riding a bicycle"
python app.py --cli "two people standing next to a car"
python app.py --cli "a dog running through the grass"
```

> **Note on Model Weights:** The demo uses precomputed gallery embeddings (`g_global_gallery.npy`, `l2_weighted_gallery.npy`) and trained checkpoints (`g_global.pt`, `l2_weighted.pt`) in `demo_assets/`. Because binary models (~25 MB each) exceed standard lightweight repository guidelines, they are distributed alongside training checkpoints in our Kaggle dataset release.

---

## Evaluation & Integrity Checks

```bash
# 1. Self-contained evaluator sanity check (verifies mathematical rank logic)
python -m src.evaluate --sanity

# 2. Automated repository integrity suite
python scripts/verify_all.py

# 3. Checkpoint provenance and alignment audit
python scripts/audit_provenance.py
```

---

## Training on Kaggle (GPU)

To reproduce the 25-epoch training runs from scratch:

```bash
# Set dataset directories (Kaggle environment)
DATA=/kaggle/working/data
FEATS=/kaggle/working/features

# Global baseline
python -m src.train --config configs/g_global.yaml --data_dir $DATA --feat_dir $FEATS

# L2 Late Interaction model
python -m src.train --config configs/l2_weighted.yaml --data_dir $DATA --feat_dir $FEATS

# Query-difficulty bucket analysis
python -m src.buckets --runs g_global l2_weighted --split test --data_dir $DATA
```

---

## Team & Attribution

See [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md) for individual project work breakdown and academic disclosures.
