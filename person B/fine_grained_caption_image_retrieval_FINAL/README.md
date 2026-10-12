# Fine-Grained Caption-Image Retrieval

Machine Learning mini-project implementing Person B's fine-grained retrieval work package.

## Models
- **G**: global mean-pooled image/text cosine baseline.
- **L1**: word-to-region MaxSim with equal word weights.
- **L2**: word-to-region MaxSim with learned word-importance weights; main model.
- **L3**: optional 0.5 × (L2 + G) hybrid.

The architecture follows the project specification: 49 ResNet-50 regions of 2048 dimensions projected to 256 dimensions, learned 49×256 positional embeddings, and a trainable 300-d GloVe + single-layer BiGRU text encoder with 128 hidden units per direction. Real word vectors are normalized and padding is masked.

## Project layout
```text
src/                 model, loss, training, data, evaluation, feature, bucket, visualization code
configs/             G/L1/L2/L3 experiment configs
scripts/             synthetic data, real-data validation, experiment runner, demo packaging
tests/               unit/integration tests
app.py               CPU Gradio + CLI demo
demo/                recording instructions
presentation/        review deck
```

## 1. Run tests
```bash
python tests/test_models.py
```

## 2. Synthetic pipeline validation
Synthetic data validates code only; never use its metrics as final project results.

```bash
python scripts/make_fake_data.py --out_dir data_fake --feat_dir features_fake --n_train 32 --n_val 8 --n_test 8
python -m src.train --config configs/g_global.yaml --data_dir data_fake --feat_dir features_fake --epochs 1 --batch_size 8 --train_limit 32 --val_limit 8 --run_name fake_g --num_workers 0
python -m src.train --config configs/l2_weighted.yaml --data_dir data_fake --feat_dir features_fake --epochs 1 --batch_size 8 --train_limit 32 --val_limit 8 --run_name fake_l2 --num_workers 0
python -m src.train --config configs/l1_maxsim.yaml --data_dir data_fake --feat_dir features_fake --epochs 1 --batch_size 8 --train_limit 32 --val_limit 8 --run_name fake_l1 --num_workers 0
```

## 3. Real Flickr30k data
The Person A preprocessing pipeline must first create the cached arrays and feature files:

```text
data/vocab.json
data/glove_matrix.npy
data/{train,val,test}_captions.npy
data/{train,val,test}_masks.npy
data/{train,val,test}_images.json
data/{train,val,test}_captions.json
features/{train,val,test}_regions.npy
```

Validate them:
```bash
python scripts/validate_real_data.py
```

Run the required comparison in order G → L2 → L1:
```bash
python scripts/run_experiments.py --epochs 25 --device cuda
```

Or individually:
```bash
python -m src.train --config configs/g_global.yaml
python -m src.train --config configs/l2_weighted.yaml
python -m src.train --config configs/l1_maxsim.yaml
```

The trainer uses one random caption per image per training item, validates every epoch, selects the best checkpoint by validation summed recall, reloads it, evaluates val/test, saves test ranks, and appends metrics to `results/results.csv`.

## 4. Bucket analysis
After all three test rank files exist:
```bash
python -m src.buckets --runs g_global l2_weighted l1_maxsim --split test --data_dir data --results_dir results
```

This reports all/short/long/multi-object/spatial/counting buckets.

## 5. Heatmaps
Use the L2 checkpoint with a real Flickr30k image and its 49×2048 feature vector. `src/viz.py` supports a CLI for generating a PNG overlay.

## 6. CPU demo
Build compact demo assets after real G/L2 training:
```bash
python scripts/make_demo_assets.py --runs g_global l2_weighted --data_dir data --feat_dir features --images_dir /path/to/flickr30k_images --out_dir demo_assets
```

Test the required queries:
```bash
python app.py --cli "a man riding a bicycle"
python app.py --cli "two people standing next to a car"
python app.py --cli "a dog running through the grass"
```

Then launch `python app.py`.

## 7. Presentation and backup recording
- `presentation/Fine_Grained_Retrieval_PersonB.pptx`
- `demo/RECORDING_SCRIPT.md`

The results slide must be filled only with real Flickr30k G/L1/L2 metrics after training. Do not fabricate values.

## Current status
Code-level Person B work is complete and tested. The only substantive blocker for final experimental completion is the missing generated real Flickr30k `data/` + `features/` outputs and original test images. Once those are available, run the real experiments, bucket analysis, heatmaps and demo packaging.
