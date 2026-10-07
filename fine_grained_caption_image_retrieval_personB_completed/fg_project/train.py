"""Trainer for G / L1 / L2 / L3 caption-image retrieval.

Settings: built-in defaults < YAML (--config) < command line. Every setting is a CLI flag.

    python train.py --synthetic --model g --epochs 1            # pipeline smoke test (fake data)
    python train.py --synthetic --model l2 --overfit --epochs 150
    python train.py --config configs/l2_weighted.yaml           # real data (needs Person A's files)
    python train.py --model g --epochs 1 --train-limit 1000     # real-data smoke test
"""
import argparse
import csv
import json
import os
import random
import time
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from evaluator import evaluate
from losses import symmetric_infonce, vsepp_hard_negative
from models import SCORERS, FineGrainedRetrievalModel

DEFAULTS = dict(
    run_name=None, model="l2", dim=256, loss="infonce", temperature=0.05, margin=0.2,
    epochs=25, batch_size=128, lr=5e-4, emb_lr_mult=0.1, weight_decay=1e-4, grad_clip=2.0,
    dropout=0.1, seed=42, num_workers=0, in_memory=True,
    data_dir="data", feature_dir="features", ckpt_dir=None, results_dir=None,
    train_limit=None, val_limit=None, test_limit=None,
    cap_chunk=64, img_chunk=256, device="cuda" if torch.cuda.is_available() else "cpu",
    overfit=False, overfit_images=100, synthetic=False, config=None,
)

CSV_FIELDS = ["run_name", "scorer", "loss", "seed", "date", "split", "data_source", "best_epoch",
              "t2i_r1", "t2i_r5", "t2i_r10", "i2t_r1", "i2t_r5", "i2t_r10",
              "t2i_mean_rank", "t2i_median_rank", "i2t_mean_rank", "i2t_median_rank", "rsum"]


# ----------------------------------------------------------------------------- config
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                argument_default=argparse.SUPPRESS)
    p.add_argument("--config", help="YAML file with defaults for this run")
    p.add_argument("--run-name")
    p.add_argument("--model", choices=SCORERS, help="scorer: g, l1, l2 or l3")
    p.add_argument("--dim", type=int)
    p.add_argument("--loss", choices=["infonce", "vsepp"])
    p.add_argument("--temperature", type=float)
    p.add_argument("--margin", type=float)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--emb-lr-mult", type=float)
    p.add_argument("--weight-decay", type=float)
    p.add_argument("--grad-clip", type=float)
    p.add_argument("--dropout", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--in-memory", action=argparse.BooleanOptionalAction,
                   help="load features into RAM (default) or memory-map them")
    p.add_argument("--data-dir")
    p.add_argument("--feature-dir")
    p.add_argument("--ckpt-dir")
    p.add_argument("--results-dir")
    p.add_argument("--train-limit", type=int, help="use only the first N training images (and 5N captions)")
    p.add_argument("--val-limit", type=int)
    p.add_argument("--test-limit", type=int)
    p.add_argument("--cap-chunk", type=int, help="captions per scoring chunk")
    p.add_argument("--img-chunk", type=int, help="images per scoring chunk")
    p.add_argument("--device")
    p.add_argument("--overfit", action="store_true", help="debug: train on a few images, no validation")
    p.add_argument("--overfit-images", type=int)
    p.add_argument("--synthetic", action="store_true", help="fake data (pipeline testing only)")
    return p


def load_config(argv=None):
    cli = vars(build_parser().parse_args(argv))
    cfg = dict(DEFAULTS)
    path = cli.get("config")
    if path:
        import yaml  # only needed when a YAML config is used
        with open(path) as f:
            y = yaml.safe_load(f) or {}
        unknown = set(y) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown keys in {path}: {sorted(unknown)}")
        cfg.update(y)
    cfg.update(cli)
    cfg["data_source"] = "synthetic" if cfg["synthetic"] else "flickr30k"
    root = "synthetic_" if cfg["synthetic"] else ""
    cfg["ckpt_dir"] = cfg["ckpt_dir"] or f"{root}checkpoints"
    cfg["results_dir"] = cfg["results_dir"] or ("results_synthetic" if cfg["synthetic"] else "results")
    cfg["run_name"] = cfg["run_name"] or f"{cfg['model']}_{'synthetic_' if cfg['synthetic'] else ''}seed{cfg['seed']}"
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------- data
class TrainDataset(Dataset):
    """One item per IMAGE; each access picks one random caption of its 5.

    Because every batch holds each image at most once with exactly one caption, no batch
    contains two captions of the same image (no false negatives). Caption c <-> image c // 5.
    """

    def __init__(self, regions, ids, masks):
        assert len(ids) == 5 * len(regions) == len(masks), "need exactly 5 captions per image"
        self.regions, self.ids, self.masks = regions, ids, masks

    def __len__(self):
        return len(self.regions)

    def __getitem__(self, i):
        j = int(torch.randint(0, 5, (1,)))  # torch RNG: seeded, and differs per dataloader worker
        c = 5 * i + j
        return (torch.from_numpy(np.asarray(self.regions[i], dtype=np.float32)),
                torch.as_tensor(np.asarray(self.ids[c]), dtype=torch.long),
                torch.as_tensor(np.asarray(self.masks[c]), dtype=torch.bool),
                i)


def make_synthetic(n_train=2000, n_val=200, n_test=200, seed=0, n_concepts=100, vocab=300, T=32):
    """Fake data with a LOCAL signal: each image hides 3 concepts in random regions and every
    caption mentions them. Only for testing the pipeline, never a real result."""
    rng = np.random.RandomState(seed)
    concept_vec = rng.randn(n_concepts, 2048).astype(np.float32)

    def split(n):
        reg = (0.5 * rng.randn(n, 49, 2048)).astype(np.float32)
        ids = np.zeros((5 * n, T), dtype=np.int64)
        mask = np.zeros((5 * n, T), dtype=bool)
        for i in range(n):
            cons = rng.choice(n_concepts, 3, replace=False)
            for c, r in zip(cons, rng.choice(49, 3, replace=False)):
                reg[i, r] += concept_vec[c]
            for k in range(5):
                words = list(cons + 2) + list(rng.randint(n_concepts + 2, vocab, rng.randint(2, 9)))
                rng.shuffle(words)
                ids[5 * i + k, :len(words)] = words
                mask[5 * i + k, :len(words)] = True
        return reg.astype(np.float16), ids, mask

    return dict(train=split(n_train), val=split(n_val), test=split(n_test), vocab_size=vocab, glove=None)


def load_real(cfg):
    """Load Person A's files exactly as listed in docs/interfaces.md."""
    d, f = cfg["data_dir"], cfg["feature_dir"]
    mm = None if cfg["in_memory"] else "r"
    out = {}
    for split in ("train", "val", "test"):
        reg = np.load(f"{f}/{split}_regions.npy", mmap_mode=mm)
        ids = np.load(f"{d}/{split}_captions.npy")
        msk = np.load(f"{d}/{split}_masks.npy")
        out[split] = (reg, ids, msk)
    gpath = f"{d}/glove_matrix.npy"
    if os.path.exists(gpath):
        out["glove"] = np.load(gpath)
        out["vocab_size"] = len(out["glove"])
    else:
        print("WARNING: glove_matrix.npy missing -> random embedding init (worse results)")
        out["glove"] = None
        with open(f"{d}/vocab.json") as fh:
            out["vocab_size"] = len(json.load(fh))
    return out


def limit(split, n):
    """First n images and first 5n captions (never mix subsets)."""
    reg, ids, msk = split
    if n is None or n >= len(reg):
        return split
    return reg[:n], ids[:5 * n], msk[:5 * n]


# ----------------------------------------------------------------------------- training
def make_model(cfg, vocab_size, glove=None):
    return FineGrainedRetrievalModel(vocab_size, glove, dropout=cfg["dropout"], dim=cfg["dim"],
                                     cap_chunk=cfg["cap_chunk"], img_chunk=cfg["img_chunk"])


def make_optimizer(model, cfg):
    emb = [p for n, p in model.named_parameters() if n.startswith("embedding")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("embedding")]
    return torch.optim.AdamW(
        [{"params": rest, "lr": cfg["lr"]}, {"params": emb, "lr": cfg["lr"] * cfg["emb_lr_mult"]}],
        weight_decay=cfg["weight_decay"])


def loss_fn(cfg):
    if cfg["loss"] == "infonce":
        return lambda s: symmetric_infonce(s, cfg["temperature"])
    return lambda s: vsepp_hard_negative(s, cfg["margin"])


def append_rows(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def run(cfg, data=None):
    set_seed(cfg["seed"])
    device = torch.device(cfg["device"])
    data = data or (make_synthetic(seed=cfg["seed"]) if cfg["synthetic"] else load_real(cfg))
    train = limit(data["train"], cfg["overfit_images"] if cfg["overfit"] else cfg["train_limit"])
    val, test = limit(data["val"], cfg["val_limit"]), limit(data["test"], cfg["test_limit"])
    n_train = len(train[0])
    bs = min(cfg["batch_size"], n_train)
    print(f"run={cfg['run_name']} scorer={cfg['model']} data={cfg['data_source']} device={device} "
          f"train_imgs={n_train} val_imgs={len(val[0])} test_imgs={len(test[0])} batch={bs}")

    gen = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(TrainDataset(*train), batch_size=bs, shuffle=True, drop_last=True,
                        num_workers=cfg["num_workers"], generator=gen)
    model = make_model(cfg, data["vocab_size"], data["glove"]).to(device)
    opt = make_optimizer(model, cfg)
    total_steps = max(cfg["epochs"] * len(loader), 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    criterion = loss_fn(cfg)

    rdir, cdir = cfg["results_dir"], cfg["ckpt_dir"]
    for sub in ("logs", "ranks", "configs"):
        os.makedirs(f"{rdir}/{sub}", exist_ok=True)
    os.makedirs(cdir, exist_ok=True)
    with open(f"{rdir}/configs/{cfg['run_name']}.json", "w") as f:
        json.dump(cfg, f, indent=2)
    ckpt_path = f"{cdir}/{cfg['run_name']}_best.pt"
    log_path = f"{rdir}/logs/{cfg['run_name']}_log.csv"
    if not cfg["overfit"]:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_t2i_r1", "val_t2i_r10", "val_rsum", "seconds", "lr"])

    best, best_epoch = -1.0, 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, losses = time.time(), []
        for reg, ids, msk, _ in loader:
            reg, ids, msk = reg.to(device), ids.to(device), msk.to(device)
            # trim padding to the longest caption in the batch
            t_max = max(int(msk.sum(1).max()), 1)
            loss = criterion(model.similarity(ids[:, :t_max], msk[:, :t_max], reg, cfg["model"]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            sched.step()
            losses.append(loss.item())
        tr = float(np.mean(losses))
        if cfg["overfit"]:
            print(f"epoch {epoch}/{cfg['epochs']} loss={tr:.4f}")
            continue
        m, _ = evaluate(model, *val, cfg["model"], device, cfg["cap_chunk"], cfg["img_chunk"])
        sec = time.time() - t0
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{tr:.5f}", f"{m['t2i_r1']:.2f}", f"{m['t2i_r10']:.2f}",
                                    f"{m['rsum']:.2f}", f"{sec:.1f}", f"{sched.get_last_lr()[0]:.3g}"])
        flag = ""
        if m["rsum"] > best:  # best checkpoint by VALIDATION summed recall, never training loss
            best, best_epoch, flag = m["rsum"], epoch, " *saved"
            torch.save({"model": model.state_dict(), "config": cfg, "vocab_size": data["vocab_size"],
                        "epoch": epoch, "val_rsum": best}, ckpt_path)
        print(f"epoch {epoch}/{cfg['epochs']} loss={tr:.4f} val R@1={m['t2i_r1']:.2f} "
              f"R@10={m['t2i_r10']:.2f} rsum={m['rsum']:.2f} ({sec:.0f}s){flag}")

    if cfg["overfit"]:
        print(f"OVERFIT {'OK' if tr < 0.1 else 'NOT CONVERGED'}: final loss {tr:.4f}")
        return {"final_loss": tr}

    # reload best checkpoint, evaluate val + test, record everything
    ck = torch.load(ckpt_path, map_location=device)
    model = make_model(cfg, ck["vocab_size"]).to(device)
    model.load_state_dict(ck["model"])
    rows, results = [], {}
    for name, split in (("val", val), ("test", test)):
        m, ranks = evaluate(model, *split, cfg["model"], device, cfg["cap_chunk"], cfg["img_chunk"])
        results[name] = m
        rows.append({"run_name": cfg["run_name"], "scorer": cfg["model"], "loss": cfg["loss"],
                     "seed": cfg["seed"], "date": datetime.now().isoformat(timespec="seconds"),
                     "split": name, "data_source": cfg["data_source"], "best_epoch": ck["epoch"],
                     **{k: round(v, 4) for k, v in m.items()}})
        if name == "test":
            np.save(f"{rdir}/ranks/{cfg['run_name']}_test.npy", ranks)
    append_rows(f"{rdir}/results.csv", rows)
    t = results["test"]
    print(f"[{cfg['data_source']}] best epoch {ck['epoch']}  TEST t2i R@1={t['t2i_r1']:.2f} "
          f"R@5={t['t2i_r5']:.2f} R@10={t['t2i_r10']:.2f} mean rank={t['t2i_mean_rank']:.1f} "
          f"median={t['t2i_median_rank']:.0f}")
    return results


if __name__ == "__main__":
    run(load_config())
