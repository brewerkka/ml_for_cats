from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
from matplotlib.lines import Line2D

from imu_ml.pipeline import WindowConfig, load_csv_standardized
from imu_ml.train import load_feature_dataset
from imu_ml.viz import (
    plot_class_distribution,
    plot_example_signals,
    plot_confusion_matrix,
    plot_feature_importance,
)

try:
    from catboost import CatBoostClassifier
except Exception:
    CatBoostClassifier = None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rawcsv", required=True, help="Original data_10ms.csv (for signal figure)")
    p.add_argument("--dataset", required=True, help="Window dataset CSV (for class distribution)")
    p.add_argument("--modeldir", required=True, help="Output dir from training (report.json, confusion_matrix.npy, model)")
    p.add_argument("--outdir", required=True, help="Where to save figures")
    p.add_argument("--signal", default="Filtered", choices=["Filtered", "Raw"])
    p.add_argument("--fs", type=float, default=100.0)
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--sep", default=None, help="CSV separator (e.g. ';' for data_500ms.csv)")
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    cfg = WindowConfig(fs_hz=args.fs, signal_kind=args.signal)
    df = load_csv_standardized(args.rawcsv, cfg, csv_sep=args.sep)
    plot_example_signals(df, os.path.join(args.outdir, "fig_signal_magnitudes.png"), seconds=args.seconds)

    X, y, _, _ = load_feature_dataset(args.dataset)
    plot_class_distribution(y, os.path.join(args.outdir, "fig_class_distribution.png"))

    cm = np.load(os.path.join(args.modeldir, "confusion_matrix.npy"))
    with open(os.path.join(args.modeldir, "label_encoder.pkl"), "rb") as f:
        le = pickle.load(f)
    plot_confusion_matrix(cm, le.classes_, os.path.join(args.outdir, "fig_confusion_matrix.png"))

    model_path_cb = os.path.join(args.modeldir, "model.cbm")
    model_path_rf = os.path.join(args.modeldir, "model.pkl")

    importances = None
    model_label = None
    if os.path.exists(model_path_cb) and CatBoostClassifier is not None:
        m = CatBoostClassifier()
        m.load_model(model_path_cb)
        importances = m.get_feature_importance()
        model_label = "CatBoost"
    elif os.path.exists(model_path_rf):
        with open(model_path_rf, "rb") as f:
            m = pickle.load(f)
        importances = m.feature_importances_
        model_label = "RF"

    if importances is not None:
        plot_feature_importance(
            X.columns.to_list(), np.asarray(importances),
            os.path.join(args.outdir, "fig_feature_importance.png"),
            top_k=20, model_name=model_label,
        )

    print("Saved figures to:", args.outdir)


if __name__ == "__main__":
    main()
