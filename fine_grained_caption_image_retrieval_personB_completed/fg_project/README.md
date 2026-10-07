# Fine-Grained Caption-Image Retrieval — Person B

Person B implementation for the Machine Learning mini-project. The project compares:

- **G** — global image/text cosine baseline
- **L1** — equal-weight word-to-region max matching
- **L2** — learned word-importance weighted word-to-region matching (main model)
- **L3** — optional G/L2 hybrid

The fixed architecture uses 49 ResNet-50 7×7 image regions projected from 2048→256 and a trainable 300-d GloVe + single-layer BiGRU text encoder with 128 hidden units per direction.

## 1. Tests

```bash
python tests/test_models.py
```

The tests cover shapes, normalization, padding invariance, L1/L2 correctness, chunking, gradient flow, losses, evaluator mapping and the one-caption-per-image training rule.

## 2. Synthetic smoke tests

Synthetic data is **only for pipeline validation**, never for final reporting:

```bash
python train.py --synthetic --model g --epochs 1 --train-limit 16 --val-limit 8 --test-limit 8 --device cpu
python train.py --synthetic --model l2 --epochs 1 --train-limit 16 --val-limit 8 --test-limit 8 --device cpu
python train.py --synthetic --model l1 --epochs 1 --train-limit 16 --val-limit 8 --test-limit 8 --device cpu
```

## 3. Real Flickr30k data

The Kaggle preprocessing notebook should produce:

```text
data/vocab.json
data/glove_matrix.npy
data/train_captions.npy
data/val_captions.npy
data/test_captions.npy
data/train_masks.npy
data/val_masks.npy
data/test_masks.npy
data/train_images.json
data/val_images.json
data/test_images.json
features/train_regions.npy
features/val_regions.npy
features/test_regions.npy
```

Validate them before training:

```bash
python scripts/validate_real_data.py
```

Then train and compare the required models:

```bash
python scripts/run_experiments.py --epochs 25 --device cuda
```

Or run one model directly:

```bash
python train.py --config configs/g_global.yaml
python train.py --config configs/l2_weighted.yaml
python train.py --config configs/l1_maxsim.yaml
```

Real evaluation uses the 1,000-image test gallery and 5,000 captions when the full Person A outputs are present. The best checkpoint is selected by validation summed recall.

## 4. Heatmaps

`viz.py` generates L2 qualitative word-to-region overlays. It requires a real trained checkpoint, one original image, and that image's raw 49×2048 feature array.

Example:

```bash
python viz.py --checkpoint checkpoints/l2_weighted_best.pt \
  --vocab data/vocab.json --image /path/to/image.jpg \
  --regions one_image_regions.npy --query "a man riding a bicycle" \
  --output heatmap.png
```

Heatmaps are intended for **real images only**.

## 5. CPU Gradio demo

After final real training, create the compact demo package:

```bash
python demo/prepare_demo.py \
  --checkpoint checkpoints/l2_weighted_best.pt \
  --vocab data/vocab.json \
  --regions features/test_regions.npy \
  --images data/test_images.json \
  --image-dir /path/to/flickr30k_images \
  --output-dir demo_assets
```

Then validate the CLI:

```bash
python app.py --cli "a man riding a bicycle"
python app.py --cli "two people standing next to a car"
python app.py --cli "a dog running through the grass"
```

Launch the UI:

```bash
python app.py
```

The demo package stores projected 49×256 gallery features as float16, plus the checkpoint, vocabulary and thumbnails, so the runtime does not need the complete Flickr30k dataset or a GPU.

## 6. Presentation and backup demo

Presentation: `presentation/Fine_Grained_Retrieval_PersonB.pptx`

Backup recording script: `demo/RECORDING_SCRIPT.md`

## Important honesty rule

No final Flickr30k retrieval numbers are included until the real generated `.npy`/`.json` outputs and real training runs exist. Synthetic smoke-test results are not experimental evidence.
