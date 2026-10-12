import argparse
import subprocess
import sys
from pathlib import Path


def run(cfg, args):
    cmd = [sys.executable, "-m", "src.train", "--config", str(cfg),
           "--data_dir", args.data_dir, "--feat_dir", args.feat_dir,
           "--epochs", str(args.epochs), "--num_workers", str(args.num_workers)]
    if args.device == "cpu":
        # The trainer selects CUDA automatically when present; force CPU by hiding CUDA.
        cmd.extend(["--run_name", cfg.stem + "_cpu"])
    else:
        cmd.extend(["--run_name", cfg.stem])
    print("\n>>>", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--feat_dir", default="features")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--num_workers", type=int, default=2)
    args = ap.parse_args()

    # CUDA selection is automatic in src.train. If CPU is explicitly requested, set
    # CUDA_VISIBLE_DEVICES empty for child processes.
    if args.device == "cpu":
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    for name in ("g_global", "l2_weighted", "l1_maxsim"):
        run(Path("configs") / f"{name}.yaml", args)

    print("All required G/L2/L1 experiments completed.")


if __name__ == "__main__":
    main()
