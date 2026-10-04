# Individual Contributions

Course: UE24CS352A Machine Learning, mini-project (team of 2).

## Person A

- **A1**: Repository setup, folder structure, gitignore, README skeleton
- **A2**: Data download (Flickr30k images, Karpathy split JSON, GloVe vectors)
- **A3**: Preprocessing — vocabulary, tokenization, caption arrays, GloVe matrix, dataset class
- **A4**: Region feature extraction (ResNet-50, 49 × 2048 per image, saved as float16)
- **A5**: Evaluator — chunked scoring, R@1/5/10 both directions, mean/median rank, self-check mode
- **A6**: Query-difficulty bucket analysis (short, long, multi-object, spatial, counting)
- **A7**: Results tables, bucket bar charts, learning-curve plots
- **A8**: README — full reproduction steps, fresh-clone test
- **A9**: Write-up PDF
- **A10**: Presentation sections: problem, dataset, evaluation, results, bucket analysis

## Person B

- **B1**: Model components — image head, text encoder (GloVe + biGRU), global scorer (G), local scorers (L1/L2), optional hybrid (L3)
- **B2**: InfoNCE loss (and hinge-loss backup)
- **B3**: Trainer — YAML + CLI config, AdamW with two param groups, cosine LR schedule, checkpoint saving, per-run CSV logging
- **B4**: Training runs — G, L2, L1, L3 (time permitting)
- **B5**: Heatmap visualization — word-region cosine maps overlaid on images
- **B6**: Live demo — Gradio web app + CLI, CPU-only, no raw data needed
- **B7**: Slide deck
- **B8**: Presentation sections: model idea, training, demo; backup video
