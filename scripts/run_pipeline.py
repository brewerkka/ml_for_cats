from __future__ import annotations

import argparse
import os
import subprocess
import sys


def _run(cmd: list[str], cwd: str) -> None:
    print("[run]", " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd, env={**os.environ, "PYTHONPATH": cwd + os.pathsep + os.environ.get("PYTHONPATH", "")})
    if r.returncode != 0:
        sys.exit(r.returncode)


def main():
    p = argparse.ArgumentParser(description="Full pipeline: two CSVs → windows → merge → train → figures")
    p.add_argument("--csv10", default="data/data_10ms.csv", help="Path to high-freq CSV (e.g. 100 Hz)")
    p.add_argument("--csv500", default="data/data_500ms.csv", help="Path to low-freq CSV (e.g. 1 Hz, sep=;)")
    p.add_argument("--artifacts", default="artifacts", help="Base directory for artifacts")
    p.add_argument("--model", default="catboost", choices=["catboost", "rf"], help="Model to train")
    p.add_argument("--split", default="temporal", choices=["temporal", "temporal_cv", "stratified"], help="Train/test split strategy")
    p.add_argument("--balance", action="store_true", help="Balance classes in train (oversample/undersample)")
    p.add_argument("--augment", action="store_true", help="Augment training set with noise")
    p.add_argument("--S10", type=float, default=0.5, metavar="SEC", help="Hop for 10ms dataset (smaller = more windows, e.g. 0.25)")
    p.add_argument("--skip-figures", action="store_true", help="Do not run make_figures")
    p.add_argument("--skip-reports", action="store_true", help="Do not run data_quality_report for both CSVs")
    p.add_argument("--skip-demo", action="store_true", help="Do not run online_inference_demo")
    args = p.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    art = args.artifacts
    os.makedirs(art, exist_ok=True)

    w10 = os.path.join(art, "window_10ms.csv")
    _run([
        sys.executable, "scripts/make_dataset.py",
        "--csv", args.csv10,
        "--out", w10,
        "--fs", "100", "--T", "2", "--S", str(args.S10),
    ], root)

    w500 = os.path.join(art, "window_500ms.csv")
    _run([
        sys.executable, "scripts/make_dataset.py",
        "--csv", args.csv500,
        "--out", w500,
        "--sep", ";", "--fs", "1", "--T", "15", "--S", "5",
    ], root)

    merged = os.path.join(art, "window_merged.csv")
    _run([
        sys.executable, "scripts/merge_window_datasets.py",
        "--inputs", w10, w500,
        "--out", merged,
    ], root)

    model_dir = os.path.join(art, "model")
    train_cmd = [
        sys.executable, "scripts/train_model.py",
        "--dataset", merged,
        "--outdir", model_dir,
        "--model", args.model,
        "--split", args.split,
    ]
    if args.balance:
        train_cmd += ["--balance", "--balance-min", "15", "--balance-max", "40"]
    if args.augment:
        train_cmd += ["--augment", "--augment-noise-std", "0.05", "--augment-multiplier", "2"]
    _run(train_cmd, root)

    if not args.skip_figures:
        fig_dir = os.path.join(art, "figures")
        _run([
            sys.executable, "scripts/make_figures.py",
            "--rawcsv", args.csv10,
            "--dataset", merged,
            "--modeldir", model_dir,
            "--outdir", fig_dir,
        ], root)

    if not args.skip_reports:
        _run([
            sys.executable, "scripts/data_quality_report.py",
            "--csv", args.csv10,
            "--outdir", os.path.join(art, "quality_10ms"),
        ], root)
        _run([
            sys.executable, "scripts/data_quality_report.py",
            "--csv", args.csv500,
            "--outdir", os.path.join(art, "quality_500ms"),
            "--sep", ";", "--fs", "1", "--T", "15", "--S", "5",
        ], root)

    if not args.skip_demo:
        fig_dir = os.path.join(art, "figures")
        os.makedirs(fig_dir, exist_ok=True)
        _run([
            sys.executable, "scripts/online_inference_demo.py",
            "--csv", args.csv10,
            "--modeldir", model_dir,
            "--outdir", fig_dir,
        ], root)

    print("Done. Model:", model_dir, "| Merged dataset:", merged)


if __name__ == "__main__":
    main()
