from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WindowConfig:
    fs_hz: float = 100.0
    window_sec: float = 2.0
    hop_sec: float = 0.5
    signal_kind: str = "Filtered"
    drop_unknown: bool = True
    unknown_labels: Tuple[str, ...] = ("Unknown", "unknown", "UNK", "NaN", "", "None")


def _strip_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    return df


def _parse_time_to_sec(s: str) -> float:
    s = str(s).strip()
    parts = s.split(":")
    if len(parts) < 3:
        return 0.0
    h, m = int(parts[0]), int(parts[1])
    sec = float(parts[2])
    return h * 3600 + m * 60 + sec


def load_csv_standardized(
    csv_path: str, cfg: WindowConfig, csv_sep: Optional[str] = None
) -> pd.DataFrame:
    if csv_sep is None:
        df = pd.read_csv(csv_path)
        if len(df.columns) == 1 and df.columns[0].count(";") > 0:
            df = pd.read_csv(csv_path, sep=";")
    else:
        df = pd.read_csv(csv_path, sep=csv_sep)
    df = _strip_cols(df)

    req = [
        "Time",
        "Activity",
        f"{cfg.signal_kind} Ax",
        f"{cfg.signal_kind} Ay",
        f"{cfg.signal_kind} Az",
        f"{cfg.signal_kind} Gx",
        f"{cfg.signal_kind} Gy",
        f"{cfg.signal_kind} Gz",
    ]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns for signal_kind={cfg.signal_kind}: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    df = df.rename(
        columns={
            "Time": "Time",
            "Activity": "Activity",
            f"{cfg.signal_kind} Ax": "Ax",
            f"{cfg.signal_kind} Ay": "Ay",
            f"{cfg.signal_kind} Az": "Az",
            f"{cfg.signal_kind} Gx": "Gx",
            f"{cfg.signal_kind} Gy": "Gy",
            f"{cfg.signal_kind} Gz": "Gz",
        }
    )

    df = (
        df[["Time", "Ax", "Ay", "Az", "Gx", "Gy", "Gz", "Activity"]]
        .dropna()
        .reset_index(drop=True)
    )

    dt = 1.0 / float(cfg.fs_hz)
    parsed_sec = np.array([_parse_time_to_sec(t) for t in df["Time"]], dtype=np.float64)
    diffs = np.diff(parsed_sec)
    time_is_monotonic = bool(np.all(diffs >= -1e-9)) if len(diffs) > 0 else True
    if time_is_monotonic:
        df["t_sec"] = parsed_sec
        df.attrs["time_source"] = "parsed"
    else:
        df["t_sec"] = np.arange(len(df), dtype=np.float64) * dt
        df.attrs["time_source"] = "index_based"
    df.attrs["time_is_monotonic"] = time_is_monotonic

    df["Activity"] = df["Activity"].astype(str).str.strip()
    if cfg.drop_unknown:
        df = df[~df["Activity"].isin(set(cfg.unknown_labels))].reset_index(drop=True)

    a = df[["Ax", "Ay", "Az"]].to_numpy(np.float64)
    g = df[["Gx", "Gy", "Gz"]].to_numpy(np.float64)
    df["A_mag"] = np.linalg.norm(a, axis=1)
    df["G_mag"] = np.linalg.norm(g, axis=1)

    return df


def window_indices(n: int, win_len: int, hop_len: int) -> List[Tuple[int, int]]:
    idxs: List[Tuple[int, int]] = []
    s = 0
    while s + win_len <= n:
        idxs.append((s, s + win_len))
        s += hop_len
    return idxs


def dominant_frequency(x: np.ndarray, fs_hz: float) -> float:
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 16:
        return 0.0
    x = x - np.mean(x)
    spec = np.fft.rfft(x)
    mag = np.abs(spec)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs_hz)
    if len(mag) <= 1:
        return 0.0
    k = int(np.argmax(mag[1:])) + 1
    return float(freqs[k])


def extract_features(window_df: pd.DataFrame, fs_hz: float) -> Dict[str, float]:

    feats: Dict[str, float] = {}
    channels = ["Ax", "Ay", "Az", "Gx", "Gy", "Gz", "A_mag", "G_mag"]

    for c in channels:
        v = window_df[c].to_numpy(np.float64)
        feats[f"{c}_mean"] = float(np.mean(v))
        feats[f"{c}_std"] = float(np.std(v))
        feats[f"{c}_min"] = float(np.min(v))
        feats[f"{c}_max"] = float(np.max(v))
        feats[f"{c}_median"] = float(np.median(v))
        feats[f"{c}_rms"] = float(np.sqrt(np.mean(v * v)))
        feats[f"{c}_energy"] = float(np.mean(v * v))

    a_mag = window_df["A_mag"].to_numpy(np.float64)
    if len(a_mag) > 1:
        dt = 1.0 / fs_hz
        jerk = np.abs(np.diff(a_mag) / dt)
        feats["A_mag_jerk"] = float(np.mean(jerk))
    else:
        feats["A_mag_jerk"] = 0.0

    feats["A_mag_fdom"] = dominant_frequency(
        window_df["A_mag"].to_numpy(np.float64), fs_hz
    )
    feats["G_mag_fdom"] = dominant_frequency(
        window_df["G_mag"].to_numpy(np.float64), fs_hz
    )

    g_mag = window_df["G_mag"].to_numpy(np.float64)
    if len(a_mag) > 2:
        r = np.corrcoef(a_mag, g_mag)[0, 1]
        feats["A_mag_G_mag_corr"] = float(r) if not np.isnan(r) else 0.0
    else:
        feats["A_mag_G_mag_corr"] = 0.0

    return feats


def make_window_dataset(
    df: pd.DataFrame,
    cfg: WindowConfig,
    ambiguity_alpha: float = 0.3,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:

    fs = float(cfg.fs_hz)
    win_len = int(round(cfg.window_sec * fs))
    hop_len = int(round(cfg.hop_sec * fs))
    if win_len <= 0 or hop_len <= 0:
        raise ValueError("window_sec and hop_sec must be positive")
    if win_len < 10:
        raise ValueError("Window too short; increase window_sec")

    idxs = window_indices(len(df), win_len, hop_len)

    X_rows: List[Dict[str, float]] = []
    y_rows: List[str] = []
    meta_rows: List[Dict[str, float]] = []

    for s, e in idxs:
        w = df.iloc[s:e]
        labels = w["Activity"].to_numpy()
        vals, counts = np.unique(labels, return_counts=True)
        maj_idx = int(np.argmax(counts))
        maj = str(vals[maj_idx])
        maj_share = float(counts[maj_idx] / counts.sum())

        second_share = float(
            0.0 if len(counts) < 2 else (np.sort(counts)[-2] / counts.sum())
        )
        is_ambiguous = second_share > ambiguity_alpha

        feats = extract_features(w, fs)
        X_rows.append(feats)
        y_rows.append(maj)

        meta_rows.append(
            {
                "start_idx": float(s),
                "end_idx": float(e),
                "t_start": float(w["t_sec"].iloc[0]),
                "t_end": float(w["t_sec"].iloc[-1]),
                "label": maj,
                "majority_share": float(maj_share),
                "second_share": float(second_share),
                "is_ambiguous": float(is_ambiguous),
                "is_transition": float(is_ambiguous),
            }
        )

    X = pd.DataFrame(X_rows)
    y = pd.Series(y_rows, name="Activity")
    meta = pd.DataFrame(meta_rows)

    return X, y, meta


def export_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    out_path: str,
    cfg: WindowConfig,
) -> None:

    out = pd.concat([meta, y, X], axis=1)
    out.to_csv(out_path, index=False)

    cfg_path = os.path.splitext(out_path)[0] + "_config.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)
