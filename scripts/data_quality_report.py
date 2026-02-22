from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from imu_ml.pipeline import WindowConfig, load_csv_standardized, make_window_dataset
from imu_ml.viz import plot_class_distribution


def run_checks(df: pd.DataFrame, cfg: WindowConfig) -> dict:
    channels = ["Ax", "Ay", "Az", "Gx", "Gy", "Gz", "A_mag", "G_mag"]
    t_sec = df["t_sec"].to_numpy(np.float64)
    dt = np.diff(t_sec) if len(t_sec) > 1 else np.array([1.0 / cfg.fs_hz])
    effective_fs = float(1.0 / np.median(dt)) if np.median(dt) > 0 else cfg.fs_hz
    report = {
        "n_samples": len(df),
        "duration_sec": float(t_sec[-1] - t_sec[0]) if len(t_sec) > 1 else 0.0,
        "fs_hz": cfg.fs_hz,
        "effective_fs_hz": round(effective_fs, 2),
        "missing": {},
        "channel_stats": {},
        "class_balance": {},
        "duration_per_class_sec": {},
        "warnings": [],
    }

    for c in channels:
        if c not in df.columns:
            report["missing"][c] = "column_missing"
            continue
        n = df[c].isna().sum()
        report["missing"][c] = int(n)
        if n > 0:
            report["warnings"].append(f"NaN in {c}: {n}")

    for c in channels:
        if c not in df.columns:
            continue
        v = df[c].astype(np.float64)
        v = v.dropna()
        if len(v) == 0:
            report["channel_stats"][c] = {"mean": None, "std": None, "min": None, "max": None}
            continue
        report["channel_stats"][c] = {
            "mean": float(np.mean(v)),
            "std": float(np.std(v)),
            "min": float(np.min(v)),
            "max": float(np.max(v)),
        }
        if report["channel_stats"][c]["std"] < 1e-6 and len(v) > 100:
            report["warnings"].append(f"Possible sensor stick: {c} std very small")
    if abs(report["effective_fs_hz"] - report["fs_hz"]) > 1.0:
        report["warnings"].append(
            f"Effective fs ({report['effective_fs_hz']} Hz) differs from config fs_hz ({report['fs_hz']}); check sampling."
        )

    if "Activity" not in df.columns:
        report["warnings"].append("No Activity column")
        return report
    act = df["Activity"].astype(str)
    for label in act.unique():
        mask = act == label
        report["class_balance"][label] = int(mask.sum())
        t = df.loc[mask, "t_sec"]
        if len(t) > 0:
            report["duration_per_class_sec"][label] = float(t.max() - t.min()) + (1.0 / cfg.fs_hz)
        else:
            report["duration_per_class_sec"][label] = 0.0

    return report


def main():
    p = argparse.ArgumentParser(description="Data quality report for IMU CSV")
    p.add_argument("--csv", required=True, help="Path to data_10ms.csv")
    p.add_argument("--outdir", required=True, help="Directory for data_report.json and figure")
    p.add_argument("--signal", default="Filtered", choices=["Filtered", "Raw"])
    p.add_argument("--fs", type=float, default=100.0)
    p.add_argument("--T", type=float, default=2.0)
    p.add_argument("--S", type=float, default=0.5)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--sep", default=None, help="CSV separator (e.g. ';' for data_500ms.csv)")
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    cfg = WindowConfig(fs_hz=args.fs, window_sec=args.T, hop_sec=args.S, signal_kind=args.signal)
    df = load_csv_standardized(args.csv, cfg, csv_sep=args.sep)
    report = run_checks(df, cfg)
    attrs = getattr(df, "attrs", {})
    report["time_is_monotonic"] = bool(attrs.get("time_is_monotonic", True))
    report["time_source"] = str(attrs.get("time_source", "index_based"))

    X, y, meta = make_window_dataset(df, cfg, ambiguity_alpha=args.alpha)
    report["n_windows"] = len(y)
    report["class_balance_windows"] = {k: int(v) for k, v in y.astype(str).value_counts().items()}
    report["n_transition_windows"] = int(meta["is_transition"].sum())

    out_json = os.path.join(args.outdir, "data_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("Saved", out_json)

    try:
        fig_path = os.path.join(args.outdir, "fig_class_distribution.png")
        plot_class_distribution(y, fig_path)
        print("Saved", fig_path)
    except Exception as e:
        report["warnings"].append(f"Could not save figure: {e}")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
