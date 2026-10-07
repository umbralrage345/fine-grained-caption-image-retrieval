# Person B Final Audit

## Completed in this environment

- Existing `models.py`, `losses.py`, `train.py`, and `evaluator.py` verified.
- `viz.py` added for real-image L2 word-to-region heatmaps.
- `app.py` added for CPU Gradio G/L2 top-5 retrieval and L2 heatmaps.
- `demo/prepare_demo.py` added for the compact projected-feature demo package.
- `demo/RECORDING_SCRIPT.md` added for the backup demo recording.
- `scripts/validate_real_data.py` added to validate Person A outputs.
- `scripts/run_experiments.py` added to run G → L2 → L1 consistently.
- Presentation deck added at `presentation/Fine_Grained_Retrieval_PersonB.pptx`.
- README and dependencies updated.

## Tests run

`python tests/test_models.py` — all 10 tests passed.

Additional syntax compilation passed for all Python modules.

Synthetic one-epoch smoke tests were run for G, L2 and L1 with 16 train images and 8 validation/test images. All three completed and produced retrieval output. These numbers are **pipeline smoke-test results only** and must not be presented as Flickr30k results.

The demo CLI was also exercised against a temporary synthetic demo package and returned top-5 results for the required bicycle query. The heatmap function was exercised on a temporary synthetic image and generated an overlay. These are implementation tests, not qualitative evidence.

## Still blocked by Person A data

The uploaded Kaggle notebook contains the preprocessing code, but the generated real files were not available in this environment at the time of completion. Final real training therefore cannot honestly be run yet.

Required real files:

- `data/vocab.json`
- `data/glove_matrix.npy`
- `data/train_captions.npy`
- `data/val_captions.npy`
- `data/test_captions.npy`
- `data/train_masks.npy`
- `data/val_masks.npy`
- `data/test_masks.npy`
- `data/train_images.json`
- `data/val_images.json`
- `data/test_images.json`
- `features/train_regions.npy`
- `features/val_regions.npy`
- `features/test_regions.npy`

The original Flickr30k images are also required to generate real heatmap overlays and thumbnails.

## Final execution order once data is downloaded

```bash
python scripts/validate_real_data.py
python scripts/run_experiments.py --epochs 25 --device cuda
python demo/prepare_demo.py --checkpoint checkpoints/l2_weighted_best.pt --vocab data/vocab.json --regions features/test_regions.npy --images data/test_images.json --image-dir /path/to/flickr30k_images --output-dir demo_assets
python app.py --cli "a man riding a bicycle"
python app.py
```

Then record the backup demo using `demo/RECORDING_SCRIPT.md` and fill the presentation results slide with the real G/L1/L2 metrics.
