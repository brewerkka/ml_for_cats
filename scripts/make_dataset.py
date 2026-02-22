from __future__ import annotations

import argparse
import os

from imu_ml.pipeline import WindowConfig, load_csv_standardized, make_window_dataset, export_dataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="Path to data_10ms.csv")
    p.add_argument("--out", required=True, help="Output dataset CSV (window features)")
    p.add_argument("--signal", default="Filtered", choices=["Filtered", "Raw"])
    p.add_argument("--fs", type=float, default=100.0)
    p.add_argument("--T", type=float, default=2.0)
    p.add_argument("--S", type=float, default=0.5)
    p.add_argument("--alpha", type=float, default=0.3, help="Ambiguity threshold (second class share)")
    p.add_argument("--sep", default=None, help="CSV separator (e.g. ';' for data_500ms.csv). Auto if not set.")
    args = p.parse_args()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    cfg = WindowConfig(fs_hz=args.fs, window_sec=args.T, hop_sec=args.S, signal_kind=args.signal)
    df = load_csv_standardized(args.csv, cfg, csv_sep=args.sep)
    X, y, meta = make_window_dataset(df, cfg, ambiguity_alpha=args.alpha)
    export_dataset(X, y, meta, args.out, cfg)

    print("Saved dataset:", args.out)
    print("Windows:", len(y), "Features:", X.shape[1])


if __name__ == "__main__":
    main()