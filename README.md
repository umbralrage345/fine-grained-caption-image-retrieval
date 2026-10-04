# Fine-Grained Caption-Image Retrieval

Course: UE24CS352A Machine Learning, mini-project (team of 2).

## Overview

Given a text caption, this system ranks a gallery of images by relevance using fine-grained word-to-region matching on **Flickr30k**.

Three models are compared:
| Model | Image Side | Text Side | Score |
|---|---|---|---|
| **G** (baseline) | 49 region vectors averaged | word vectors averaged | one cosine |
| **L1** | 49 region vectors | one vector per word | max-region per word, uniform weights |
| **L2** (main) | 49 region vectors | one vector per word | max-region per word, **learned word weights** |

## Setup

```bash
pip install -r requirements.txt
```

## Data Download

See [`scripts/download_data.py`](scripts/download_data.py) for instructions on downloading:
- Flickr30k images (Kaggle or HuggingFace)
- Karpathy split JSON
- GloVe 6B 300-d vectors

## Preprocessing

```bash
python scripts/preprocess.py --split_json data/dataset_flickr30k.json --glove data/glove.6B.300d.txt
```

## Feature Extraction

```bash
python scripts/extract_features.py --split val   # val and test first (critical path)
python scripts/extract_features.py --split test
python scripts/extract_features.py --split train
```

## Training

```bash
# Global baseline
python src/train.py --config configs/g_global.yaml

# Main model
python src/train.py --config configs/l2_weighted.yaml

# Debug overfit mode
python src/train.py --config configs/g_global.yaml --overfit_debug --limit 100
```

## Evaluation

```bash
python src/evaluate.py --run g_global
python src/evaluate.py --run l2_weighted
```

## Bucket Analysis

```bash
python scripts/bucket_analysis.py --run g_global
python scripts/bucket_analysis.py --run l2_weighted
```

## Demo

```bash
# Web UI (Gradio)
python demo/app.py

# Command-line
python demo/app.py --cli --query "a dog running on the beach"
```

See [`docs/interfaces.md`](docs/interfaces.md) for data contracts and the model interface.

## Repository Structure

```
.
├── configs/          # One YAML per experiment
├── data/             # Processed caption ids, masks, vocab (not raw data)
├── demo/             # Gradio web app + precomputed gallery
├── docs/             # Interface contracts, contributions
├── features/         # Extracted ResNet-50 region features (not committed)
├── notebooks/        # Exploratory analysis
├── report/           # Write-up PDF source
├── results/          # CSV metrics, plots, rank arrays
├── scripts/          # Data download, preprocessing, feature extraction
└── src/              # Model, loss, trainer, evaluator
```

## Individual Contributions

See [`docs/contributions.md`](docs/contributions.md).

## Results

See [`results/results.csv`](results/results.csv) after training.
