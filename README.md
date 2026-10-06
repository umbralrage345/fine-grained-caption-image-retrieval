# Fine-Grained Caption-Image Retrieval (word-to-region matching)

Text-to-image retrieval on Flickr30k. Instead of comparing one average vector per sentence with one per image (the global baseline **G**), each word looks for its best-matching image region (7x7 grid = 49 regions) and a learned weight says how much each word matters (**L2**). **L1** is the same with equal word weights. Metric: Recall@1/5/10 on the 1,000 test images (5,000 captions as queries).

Problem statement taken from the paper "Neural Caption-Image Retrieval" (Qian and Lamberti); the implementation is our own.

## Pipeline
1. Preprocess captions (vocab, ids, masks, GloVe matrix): done in the Kaggle notebook, output in `data/`.
2. Extract frozen ResNet-50 region features: output in `features/` (shape N x 49 x 2048, float16).
3. Train G / L1 / L2 (`src/train.py`), evaluate on val and test (`src/evaluate.py`).
4. Analyse by query difficulty (`src/buckets.py`).
5. Package demo assets (`scripts/make_demo_assets.py`) and run the demo (`app.py`).

## Data layout expected by the code
```
data/      train|val|test _captions.npy (5N,32) int64, _masks.npy (5N,32) bool,
           _images.json, _captions.json, vocab.json, glove_matrix.npy (V,300)
features/  train|val|test _regions.npy (N,49,2048) float16
```
Caption `c` belongs to image `c // 5`.

## Run on Kaggle (GPU on, Internet on)
```bash
git clone https://github.com/<user>/<repo>.git && cd <repo>
pip install -q gradio            # everything else is preinstalled on Kaggle

# paths of the attached dataset (adjust to what `find /kaggle/input -name train_regions.npy` shows)
D=/kaggle/input/<your-dataset>/data
F=/kaggle/input/<your-dataset>/features

python -m src.evaluate --sanity                                   # evaluator self-check
python -m src.train --config configs/l2_weighted.yaml --data_dir $D --feat_dir $F --overfit 100   # loss must approach 0
python -m src.train --config configs/g_global.yaml    --data_dir $D --feat_dir $F --epochs 1 --no_test   # smoke test
python -m src.train --config configs/g_global.yaml    --data_dir $D --feat_dir $F
python -m src.train --config configs/l2_weighted.yaml --data_dir $D --feat_dir $F
python -m src.train --config configs/l1_maxsim.yaml   --data_dir $D --feat_dir $F      # optional
python -m src.buckets --runs g_global l2_weighted --split test --data_dir $D
```
Outputs: `checkpoints/<run>/best.pt`, `results/results.csv`, `results/logs/<run>.csv`, `results/ranks/<run>_test.npy`, `results/buckets.csv`.

## Build the demo assets (on Kaggle, needs the images attached)
```bash
python scripts/make_demo_assets.py --runs g_global l2_weighted --data_dir $D --feat_dir $F \
  --images_dir /kaggle/input/datasets/hsankesara/flickr-image-dataset/flickr30k_images/flickr30k_images
```
Download the `demo_assets/` folder into the repo on your laptop.

## Run the live demo (laptop, CPU only)
```bash
pip install -r requirements.txt
python app.py                                  # opens a web page
python app.py --cli "a man riding a bike"      # terminal-only check
```

## Test the code without any data
```bash
python scripts/make_fake_data.py --out_dir data_fake --feat_dir features_fake
python -m src.train --config configs/l2_weighted.yaml --data_dir data_fake --feat_dir features_fake --epochs 5 --run_name fake_l2
```

## Team
See `CONTRIBUTIONS.md`.
