"""Run G -> L2 -> L1 training sequentially on Person A's real Flickr30k data.

All three models share identical encoders; only the scorer changes.
Runs 5 epochs each (enough to show learning curves and get real R@K numbers on CPU).
Uses memory-mapped features (no-in-memory) to avoid loading 5.8 GB into RAM.

Usage:
    python scripts/run_all_training.py
    python scripts/run_all_training.py --epochs 10 --device cuda
"""
import argparse
import os
import sys

# resolve to project root so imports work
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import train as trainer

DATA   = os.path.join(ROOT, "../../person A/fine-grained-caption-image-retrieval/data")
FEATS  = os.path.join(ROOT, "../../person A/fine-grained-caption-image-retrieval/features")


def run_model(model_name, epochs, device, batch_size=128):
    print(f"\n{'='*60}")
    print(f"  Training: {model_name.upper()}  |  epochs={epochs}  |  device={device}")
    print(f"{'='*60}\n")

    cfg = dict(trainer.DEFAULTS)
    cfg.update(dict(
        run_name=f"{model_name}_flickr30k",
        model=model_name,
        epochs=epochs,
        batch_size=batch_size,
        lr=5e-4,
        emb_lr_mult=0.1,
        weight_decay=1e-4,
        grad_clip=2.0,
        dropout=0.1,
        temperature=0.05,
        seed=42,
        device=device,
        in_memory=False,         # memory-map the 5.8 GB train features
        num_workers=0,
        data_dir=DATA,
        feature_dir=FEATS,
        ckpt_dir=os.path.join(ROOT, "checkpoints"),
        results_dir=os.path.join(ROOT, "results"),
        train_limit=None,
        val_limit=None,
        test_limit=None,
        cap_chunk=64,
        img_chunk=256,
        overfit=False,
        synthetic=False,
        data_source="flickr30k",
        loss="infonce",
        config=None,
    ))
    results = trainer.run(cfg)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--models", nargs="+", default=["g", "l2", "l1"],
                    choices=["g", "l2", "l1", "l3"])
    args = ap.parse_args()

    all_results = {}
    for m in args.models:
        res = run_model(m, args.epochs, args.device)
        all_results[m] = res

    print("\n" + "="*60)
    print("  FINAL SUMMARY")
    print("="*60)
    print(f"{'Model':8s}  {'T2I R@1':>8s}  {'T2I R@5':>8s}  {'T2I R@10':>9s}  {'Rsum':>8s}")
    print("-"*55)
    for m, res in all_results.items():
        if res and "test" in res:
            t = res["test"]
            print(f"{m.upper():8s}  {t['t2i_r1']:8.2f}  {t['t2i_r5']:8.2f}  "
                  f"{t['t2i_r10']:9.2f}  {t['rsum']:8.2f}")
    print("="*60)
    print(f"\nCheckpoints saved to: checkpoints/")
    print(f"Results CSV:          results/results.csv")
    print(f"Per-run logs:         results/logs/")
    print(f"Test rank arrays:     results/ranks/")


if __name__ == "__main__":
    main()
