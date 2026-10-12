"""Training (Person B).

    python -m src.train --config configs/l2_weighted.yaml
    python -m src.train --config configs/l2_weighted.yaml --overfit 100   # debug: must reach ~0 loss
    python -m src.train --config configs/g_global.yaml --epochs 2 --train_limit 2000   # quick test
"""
import argparse
import csv
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import CachedRetrievalDataset
from .evaluate import evaluate_model
from .losses import get_loss
from .models import Retriever, count_parameters

DEFAULTS = dict(
    run_name="run",
    scorer="late_weighted",      # global | late_plain | late_weighted | hybrid
    dim=256,
    loss="info_nce",             # info_nce | vsepp
    temperature=0.05,
    margin=0.2,
    epochs=25,
    batch_size=128,
    lr=5e-4,
    embed_lr_mult=0.1,           # GloVe embeddings move slower than the rest
    weight_decay=1e-4,
    grad_clip=2.0,
    dropout=0.1,
    seed=42,
    num_workers=2,
    in_memory=True,              # False -> memory-map features (slower, less RAM)
    data_dir="data",
    feat_dir="features",
    ckpt_dir="checkpoints",
    results_dir="results",
    train_limit=None,
    val_limit=None,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path, overrides):
    cfg = dict(DEFAULTS)
    if path:
        with open(path) as f:
            cfg.update(yaml.safe_load(f) or {})
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def build_model(cfg, vocab_size, glove):
    return Retriever(vocab_size, scorer=cfg["scorer"], dim=cfg["dim"], glove=glove,
                     dropout=cfg["dropout"])


def save_checkpoint(path, model, cfg, vocab_size):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": cfg, "vocab_size": vocab_size}, path)


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device)
    model = build_model(ck["config"], ck["vocab_size"], glove=None).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck["config"]


def append_result(results_dir, run, split, metrics, cfg):
    path = Path(results_dir) / "results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"run": run, "split": split, "scorer": cfg["scorer"], "loss": cfg["loss"],
           "seed": cfg["seed"], "date": datetime.now().strftime("%Y-%m-%d %H:%M"), **metrics}
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    # every setting in DEFAULTS can be overridden from the command line
    for key, val in DEFAULTS.items():
        if isinstance(val, bool):
            ap.add_argument(f"--{key}", type=lambda x: x.lower() in ("1", "true", "yes"), default=None)
        elif key in ("train_limit", "val_limit"):
            ap.add_argument(f"--{key}", type=int, default=None)
        else:
            ap.add_argument(f"--{key}", type=type(val), default=None)
    ap.add_argument("--overfit", type=int, default=None,
                    help="train on N images only and print the loss (sanity check)")
    ap.add_argument("--no_test", action="store_true", help="skip the final test evaluation")
    args = ap.parse_args()
    overrides = {k: v for k, v in vars(args).items() if k in DEFAULTS and v is not None}
    cfg = load_config(args.config, overrides)
    if args.overfit:
        cfg["train_limit"] = args.overfit
        cfg["epochs"] = max(cfg["epochs"], 60)
        cfg["batch_size"] = min(cfg["batch_size"], args.overfit)
    set_seed(cfg["seed"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"run={cfg['run_name']} scorer={cfg['scorer']} loss={cfg['loss']} device={dev}")

    with open(Path(cfg["data_dir"]) / "vocab.json") as f:
        vocab_size = len(json.load(f))
    glove = np.load(Path(cfg["data_dir"]) / "glove_matrix.npy")

    train_ds = CachedRetrievalDataset("train", cfg["data_dir"], cfg["feat_dir"],
                                      cfg["in_memory"], cfg["train_limit"])
    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                          drop_last=len(train_ds) >= cfg["batch_size"],
                          num_workers=cfg["num_workers"], pin_memory=(dev == "cuda"))

    model = build_model(cfg, vocab_size, glove).to(dev)
    print(f"trainable parameters: {count_parameters(model):,}")
    embed_params = list(model.text_encoder.embed.parameters())
    embed_ids = {id(p) for p in embed_params}
    other = [p for p in model.parameters() if p.requires_grad and id(p) not in embed_ids]
    opt = torch.optim.AdamW(
        [{"params": other, "lr": cfg["lr"]},
         {"params": embed_params, "lr": cfg["lr"] * cfg["embed_lr_mult"]}],
        weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    loss_fn = get_loss(cfg["loss"], cfg["temperature"], cfg["margin"])

    ckpt_path = Path(cfg["ckpt_dir"]) / cfg["run_name"] / "best.pt"
    log_path = Path(cfg["results_dir"]) / "logs" / f"{cfg['run_name']}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_t2i_R@1", "val_t2i_R@10", "val_rsum", "seconds"])

    best_rsum = -1.0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for regions, ids, mask in tqdm(train_dl, desc=f"epoch {epoch}", leave=False):
            regions, ids, mask = regions.to(dev), ids.to(dev), mask.to(dev)
            S = model.similarity(regions, ids, mask)         # (B, B) image x caption
            loss = loss_fn(S)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            total += loss.item()
            n += 1
        sched.step()
        train_loss = total / max(n, 1)

        if args.overfit:
            print(f"epoch {epoch:3d}  loss {train_loss:.4f}")
            continue
        val, _ = evaluate_model(model, "val", cfg["data_dir"], cfg["feat_dir"], dev,
                                cfg["val_limit"], cfg["in_memory"])
        secs = time.time() - t0
        print(f"epoch {epoch:3d}  loss {train_loss:.4f}  val t2i R@1 {val['t2i_R@1']:.1f} "
              f"R@10 {val['t2i_R@10']:.1f}  rsum {val['rsum']:.1f}  ({secs:.0f}s)")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.5f}", f"{val['t2i_R@1']:.2f}",
                                    f"{val['t2i_R@10']:.2f}", f"{val['rsum']:.2f}", f"{secs:.0f}"])
        if val["rsum"] > best_rsum:
            best_rsum = val["rsum"]
            save_checkpoint(ckpt_path, model, cfg, vocab_size)

    if args.overfit:
        return

    # final numbers from the best-on-validation checkpoint
    model, _ = load_checkpoint(ckpt_path, dev)
    val, _ = evaluate_model(model, "val", cfg["data_dir"], cfg["feat_dir"], dev,
                            cfg["val_limit"], cfg["in_memory"])
    append_result(cfg["results_dir"], cfg["run_name"], "val", val, cfg)
    if not args.no_test:
        test, ranks = evaluate_model(model, "test", cfg["data_dir"], cfg["feat_dir"], dev,
                                     None, cfg["in_memory"])
        append_result(cfg["results_dir"], cfg["run_name"], "test", test, cfg)
        rank_dir = Path(cfg["results_dir"]) / "ranks"
        rank_dir.mkdir(parents=True, exist_ok=True)
        np.save(rank_dir / f"{cfg['run_name']}_test.npy", ranks)
        print("TEST:", {k: round(v, 2) for k, v in test.items()})


if __name__ == "__main__":
    main()
