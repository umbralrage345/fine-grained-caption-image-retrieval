# Results

`results.csv` is intentionally not populated with fabricated Flickr30k numbers.
Run the real Person A data pipeline first, validate it, then train G, L2 and L1.

Recommended final sequence:

```bash
python scripts/validate_real_data.py
python scripts/run_experiments.py --epochs 25 --device cuda
```

For a smoke test:

```bash
python scripts/validate_real_data.py
python scripts/run_experiments.py --epochs 1 --train-limit 1000 --val-limit 100 --test-limit 100 --device cuda
```
