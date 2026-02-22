from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay


def plot_class_distribution(y: pd.Series, out_path: str) -> None:
    labels, counts = np.unique(y.astype(str).to_numpy(), return_counts=True)
    plt.figure()
    plt.bar(labels, counts)
    plt.title("Class distribution (window-level)")
    plt.xlabel("Activity")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_example_signals(df: pd.DataFrame, out_path: str, seconds: float = 8.0) -> None:
    if "t_sec" not in df.columns:
        raise ValueError("df must contain 't_sec' column.")
    if "A_mag" not in df.columns or "G_mag" not in df.columns:
        raise ValueError("df must contain 'A_mag' and 'G_mag' columns.")

    diffs = np.diff(df["t_sec"].to_numpy()[:1000])
    pos_diffs = diffs[diffs > 0]
    med = np.median(pos_diffs) if len(pos_diffs) > 0 else 0.01
    if med <= 0:
        med = 0.01
    fs = 1.0 / float(med)
    n = int(round(seconds * fs))
    n = min(n, len(df))

    t = df["t_sec"].to_numpy()[:n]
    plt.figure()
    plt.plot(t, df["A_mag"].to_numpy()[:n], label="|a|")
    plt.plot(t, df["G_mag"].to_numpy()[:n], label="|ω|")
    plt.title("Example IMU magnitudes")
    plt.xlabel("Time, s")
    plt.ylabel("Magnitude")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray, class_names: Sequence[str], out_path: str
) -> None:
    fig = plt.figure()
    ax = fig.add_subplot(111)
    disp = ConfusionMatrixDisplay(cm, display_labels=list(class_names))
    disp.plot(ax=ax, values_format="d")
    plt.title("Confusion matrix (window-level)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_feature_importance(
    feature_names,
    importances: np.ndarray,
    out_path: str,
    top_k: int = 25,
    model_name: Optional[str] = None,
) -> None:
    idx = np.argsort(importances)[::-1][:top_k]
    names = np.array(feature_names)[idx][::-1]
    vals = importances[idx][::-1]

    plt.figure()
    plt.barh(names, vals)
    title = f"Top-{top_k} feature importances"
    if model_name:
        title = f"{model_name} feature importance (top {top_k})"
    plt.title(title)
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
