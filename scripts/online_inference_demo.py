from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from imu_ml.pipeline import (
    WindowConfig,
    load_csv_standardized,
    window_indices,
    extract_features,
)

try:
    from catboost import CatBoostClassifier
except Exception:
    CatBoostClassifier = None


def load_model_and_encoder(modeldir: str):
    with open(os.path.join(modeldir, "label_encoder.pkl"), "rb") as f:
        le = pickle.load(f)
    model_path_cb = os.path.join(modeldir, "model.cbm")
    model_path_rf = os.path.join(modeldir, "model.pkl")
    if os.path.exists(model_path_cb) and CatBoostClassifier is not None:
        model = CatBoostClassifier()
        model.load_model(model_path_cb)
    elif os.path.exists(model_path_rf):
        with open(model_path_rf, "rb") as f:
            model = pickle.load(f)
    else:
        raise FileNotFoundError(f"No model.cbm or model.pkl in {modeldir}")
    return model, le


def stabilize_majority(labels: list, M: int) -> list:
    out = []
    for i in range(len(labels)):
        start = max(0, i - M + 1)
        window = labels[start : i + 1]
        vals, counts = np.unique(window, return_counts=True)
        out.append(vals[int(np.argmax(counts))])
    return out


def stabilize_k_consecutive(labels: list, K: int) -> list:
    out = [labels[0]] if labels else []
    run_class = labels[0] if labels else None
    run_len = 1
    for i in range(1, len(labels)):
        if labels[i] == run_class:
            run_len += 1
            if run_len >= K:
                out.append(run_class)
            else:
                out.append(out[-1])
        else:
            run_class = labels[i]
            run_len = 1
            if K <= 1:
                out.append(run_class)
            else:
                out.append(out[-1])
    return out


def stabilize_exponential(proba: np.ndarray, classes: list, alpha: float) -> list:
    if len(proba) == 0:
        return []
    proba = np.asarray(proba, dtype=np.float64)
    n, ncls = proba.shape
    if ncls != len(classes):
        raise ValueError("proba columns must match len(classes)")
    out = []
    smooth = np.copy(proba[0])
    for i in range(n):
        smooth = alpha * smooth + (1.0 - alpha) * proba[i]
        out.append(classes[int(np.argmax(smooth))])
    return out


def _activity_group(label: str) -> str:
    c = str(label).strip().lower()
    if c in ("rest", "покой"):
        return "rest"
    if c in ("walk", "ходьба"):
        return "walk"
    if c in ("run", "бег"):
        return "run"
    return c


def stabilize_state_rules(labels: list) -> list:
    allowed = {("rest", "walk"), ("walk", "rest"), ("walk", "run"), ("run", "walk")}
    out = [labels[0]] if labels else []
    for i in range(1, len(labels)):
        prev_g = _activity_group(out[-1])
        curr_g = _activity_group(labels[i])
        if (prev_g, curr_g) in allowed:
            out.append(labels[i])
        else:
            out.append(out[-1])
    return out


def main():
    p = argparse.ArgumentParser(description="Online inference demo with stabilization")
    p.add_argument("--csv", required=True, help="Path to data_10ms.csv")
    p.add_argument("--modeldir", required=True, help="Directory with model.cbm and label_encoder.pkl")
    p.add_argument("--outdir", required=True, help="Where to save timeline figure")
    p.add_argument("--signal", default="Filtered", choices=["Filtered", "Raw"])
    p.add_argument("--fs", type=float, default=100.0)
    p.add_argument("--T", type=float, default=2.0)
    p.add_argument("--S", type=float, default=0.5)
    p.add_argument("--stabilize", default="majority",
                   choices=["majority", "k_consecutive", "exponential", "state_rules", "both"],
                   help="majority=M окон; k_consecutive=K подряд; exponential=сглаживание вероятностей; state_rules=покой↔бег только через ходьбу; both=majority")
    p.add_argument("--M", type=int, default=3, help="Majority window size")
    p.add_argument("--K", type=int, default=2, help="Consecutive windows to accept new class")
    p.add_argument("--alpha", type=float, default=0.3, help="Exponential smoothing factor (for --stabilize exponential)")
    p.add_argument("--max_sec", type=float, default=40.0, help="Plot at most this many seconds (0 = all)")
    p.add_argument("--sep", default=None, help="CSV separator (e.g. ';' for data_500ms.csv)")
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    cfg = WindowConfig(fs_hz=args.fs, window_sec=args.T, hop_sec=args.S, signal_kind=args.signal)
    df = load_csv_standardized(args.csv, cfg, csv_sep=args.sep)
    model, le = load_model_and_encoder(args.modeldir)

    win_len = int(round(cfg.window_sec * cfg.fs_hz))
    hop_len = int(round(cfg.hop_sec * cfg.fs_hz))
    idxs = window_indices(len(df), win_len, hop_len)

    feature_rows = []
    t_start_list = []
    t_end_list = []
    y_true_list = []

    for s, e in idxs:
        w = df.iloc[s:e]
        t_start_list.append(float(w["t_sec"].iloc[0]))
        t_end_list.append(float(w["t_sec"].iloc[-1]))
        labels = w["Activity"].to_numpy()
        vals, counts = np.unique(labels, return_counts=True)
        maj = str(vals[int(np.argmax(counts))])
        y_true_list.append(maj)
        feats = extract_features(w, cfg.fs_hz)
        feature_rows.append(feats)

    X = pd.DataFrame(feature_rows)
    y_pred_enc = model.predict(X)
    if hasattr(y_pred_enc, "ravel"):
        y_pred_enc = y_pred_enc.ravel()
    y_pred = list(le.inverse_transform(y_pred_enc.astype(int)))

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if hasattr(proba, "numpy"):
            proba = np.asarray(proba.numpy(), dtype=np.float64)
        else:
            proba = np.asarray(proba, dtype=np.float64)
    else:
        proba = None

    if args.stabilize == "majority" or args.stabilize == "both":
        y_stab = stabilize_majority(y_pred, args.M)
    elif args.stabilize == "k_consecutive":
        y_stab = stabilize_k_consecutive(y_pred, args.K)
    elif args.stabilize == "exponential" and proba is not None:
        classes_list = list(le.classes_)
        y_stab = stabilize_exponential(proba, classes_list, args.alpha)
    elif args.stabilize == "state_rules":
        y_stab = stabilize_state_rules(y_pred)
    else:
        if args.stabilize == "exponential":
            y_stab = y_pred
        else:
            y_stab = stabilize_k_consecutive(y_pred, args.K)

    duration_sec = t_end_list[-1] - t_start_list[0] if len(t_start_list) > 0 else 0.0
    duration_min = duration_sec / 60.0 if duration_sec > 0 else 1.0
    delays_sec = []
    for i in range(1, len(y_true_list)):
        if y_true_list[i] != y_true_list[i - 1]:
            new_class = y_true_list[i]
            for j in range(i, len(y_stab)):
                if y_stab[j] == new_class:
                    delays_sec.append((j - i) * args.S)
                    break
            else:
                delays_sec.append(float("nan"))
    time_to_detect_sec = float(np.nanmean(delays_sec)) if delays_sec else None
    time_to_detect_std = float(np.nanstd(delays_sec)) if len(delays_sec) > 1 else None
    n_transitions = len(delays_sec)
    false_switches = 0
    for i in range(len(y_stab) - 1):
        if y_stab[i] != y_stab[i + 1] and y_true_list[i] == y_true_list[i + 1]:
            false_switches += 1
    false_switch_rate_per_min = false_switches / duration_min if duration_min > 0 else 0.0
    online_metrics = {
        "duration_sec": round(duration_sec, 2),
        "duration_min": round(duration_min, 4),
        "time_to_detect_sec": round(time_to_detect_sec, 3) if time_to_detect_sec is not None else None,
        "time_to_detect_std": round(time_to_detect_std, 3) if time_to_detect_std is not None else None,
        "n_transitions_gt": n_transitions,
        "false_switch_count": false_switches,
        "false_switch_rate_per_min": round(false_switch_rate_per_min, 4),
        "stabilize": args.stabilize,
        "M": args.M,
        "K": args.K,
        "alpha": args.alpha,
        "hop_sec": args.S,
    }
    metrics_path = os.path.join(args.outdir, "online_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(online_metrics, f, indent=2, ensure_ascii=False)
    print("Saved", metrics_path)
    if time_to_detect_sec is not None:
        print(f"Time-to-detect: {time_to_detect_sec:.3f} s" + (f" (std {time_to_detect_std:.3f})" if time_to_detect_std is not None else ""))
    else:
        print("Time-to-detect: N/A (no GT transitions)")
    print(f"False switch rate: {false_switch_rate_per_min:.2f} / min")

    t_start = np.array(t_start_list)
    t_end = np.array(t_end_list)
    if args.max_sec > 0:
        mask = t_start < args.max_sec
        t_start = t_start[mask]
        t_end = t_end[mask]
        y_true_list = [y_true_list[i] for i in np.where(mask)[0]]
        y_pred = [y_pred[i] for i in np.where(mask)[0]]
        y_stab = [y_stab[i] for i in np.where(mask)[0]]

    classes = sorted(set(y_true_list) | set(y_pred) | set(y_stab))
    cmap = {c: i for i, c in enumerate(classes)}
    y_true_num = [cmap[c] for c in y_true_list]
    y_pred_num = [cmap.get(c, -1) for c in y_pred]
    y_stab_num = [cmap.get(c, -1) for c in y_stab]

    fig, ax = plt.subplots(figsize=(12, 3))
    for i in range(len(t_start)):
        ax.hlines(y_true_num[i], t_start[i], t_end[i], colors="green", linewidth=2, alpha=0.7)
        ax.hlines(y_pred_num[i], t_start[i], t_end[i], colors="blue", linewidth=1, alpha=0.5)
        ax.hlines(y_stab_num[i], t_start[i], t_end[i], colors="red", linewidth=1.5, alpha=0.8)
    ax.legend([
        Line2D([0], [0], color="green", lw=2, label="Ground truth"),
        Line2D([0], [0], color="blue", lw=1.5, label="Predicted"),
        Line2D([0], [0], color="red", lw=1.5, label="Stabilized"),
    ], ["Ground truth", "Predicted", "Stabilized"])
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    ax.set_xlabel("Time, s")
    ax.set_ylabel("Activity")
    title = "Timeline: GT vs predicted vs stabilized"
    if time_to_detect_sec is not None:
        title += f" | time-to-detect {time_to_detect_sec:.2f} s"
    title += f" | false switches {false_switch_rate_per_min:.2f}/min"
    ax.set_title(title)
    ax.set_ylim(-0.5, len(classes) - 0.5)
    plt.tight_layout()
    out_path = os.path.join(args.outdir, "fig_timeline_demo.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print("Saved", out_path)

    if args.stabilize == "k_consecutive":
        delay_sec = args.K * args.S
    elif args.stabilize in ("majority", "both"):
        delay_sec = (args.M - 1) * args.S * 0.5
    elif args.stabilize == "exponential":
        delay_sec = -np.log(0.5) / (1 - args.alpha) * args.S if args.alpha < 1 else 0
    else:
        delay_sec = 0
    print(f"Stabilization: {args.stabilize} (M={args.M}, K={args.K}, alpha={args.alpha}); approximate delay ~{delay_sec:.2f} s")


if __name__ == "__main__":
    main()
