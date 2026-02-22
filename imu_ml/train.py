from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass, asdict
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)
from sklearn.model_selection import train_test_split as tts

from sklearn.ensemble import RandomForestClassifier

try:
    from catboost import CatBoostClassifier

    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False


@dataclass(frozen=True)
class TrainConfig:
    model_name: str = "catboost"
    test_size: float = 0.25
    random_seed: int = 42
    split_strategy: str = "temporal"
    exclude_transition_windows: bool = False
    window_sec: float = 2.0
    hop_sec: float = 0.5
    min_test_count_per_class: int = 1
    n_folds_temporal_cv: int = 5

    cb_iterations: int = 600
    cb_depth: int = 6
    cb_lr: float = 0.08
    cb_l2: float = 6.0
    cb_early_stopping_rounds: Optional[int] = 50
    cb_class_weights: Optional[str] = "Balanced"

    rf_estimators: int = 400
    augment_train: bool = False
    augment_noise_std: float = 0.05
    augment_multiplier: int = 2

    balance_classes: bool = False
    balance_min_per_class: int = 10
    balance_max_per_class: Optional[int] = None


def _balance_train_set(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    min_per_class: int,
    max_per_class: Optional[int],
    seed: int,
) -> Tuple[pd.DataFrame, np.ndarray]:
    if min_per_class <= 0 and max_per_class is None:
        return X_train, y_train
    rng = np.random.RandomState(seed)
    indices = []
    for c in np.unique(y_train):
        idx_c = np.where(y_train == c)[0]
        n_c = len(idx_c)
        target = max(min_per_class, n_c) if min_per_class > 0 else n_c
        if max_per_class is not None:
            target = min(target, max_per_class)
        if n_c >= target:
            indices.extend(rng.choice(idx_c, size=int(target), replace=False).tolist())
        else:
            indices.extend(rng.choice(idx_c, size=int(target), replace=True).tolist())
    indices = np.array(indices)
    rng.shuffle(indices)
    return X_train.iloc[indices].reset_index(drop=True), y_train[indices]


def _augment_training_set(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    noise_std: float,
    multiplier: int,
    seed: int,
) -> Tuple[pd.DataFrame, np.ndarray]:
    if multiplier <= 1 or noise_std <= 0:
        return X_train, y_train
    rng = np.random.RandomState(seed)
    stds = X_train.std().replace(0, 1e-8)
    X_list = [X_train]
    y_list = [y_train]
    for _ in range(multiplier - 1):
        noise = rng.normal(0, noise_std, size=X_train.shape) * np.maximum(
            stds.to_numpy(), 1e-8
        )
        X_list.append(X_train + noise)
        y_list.append(y_train)
    return pd.concat(X_list, ignore_index=True), np.concatenate(y_list)


def load_feature_dataset(
    path: str,
    exclude_transition: bool = False,
    group_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, Optional[pd.Series]]:
    df = pd.read_csv(path)
    if "Activity" not in df.columns:
        raise ValueError("Dataset file must contain 'Activity' column.")

    meta_cols = [
        "start_idx",
        "end_idx",
        "t_start",
        "t_end",
        "label",
        "majority_share",
        "second_share",
        "is_ambiguous",
        "is_transition",
    ]
    meta_present = [c for c in meta_cols if c in df.columns]
    meta = df[meta_present].copy()

    y = df["Activity"].astype(str).copy()
    drop_cols = set(meta_present + ["Activity"])
    if group_col and group_col in df.columns:
        drop_cols.add(group_col)
        groups = df[group_col].copy()
    else:
        groups = None
    feat_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feat_cols].copy()

    if exclude_transition and "is_transition" in meta.columns:
        keep = (meta["is_transition"] == 0).to_numpy()
        X = X.loc[keep].reset_index(drop=True)
        y = y.loc[keep].reset_index(drop=True)
        meta = meta.loc[keep].reset_index(drop=True)
        if groups is not None:
            groups = groups.loc[keep].reset_index(drop=True)
    return X, y, meta, groups


def make_model(cfg: TrainConfig):
    if cfg.model_name.lower() == "catboost":
        if not HAS_CATBOOST:
            raise RuntimeError(
                "CatBoost is not installed. Install catboost or use model_name='rf'."
            )
        kw: Dict = dict(
            iterations=cfg.cb_iterations,
            depth=cfg.cb_depth,
            learning_rate=cfg.cb_lr,
            l2_leaf_reg=cfg.cb_l2,
            loss_function="MultiClass",
            random_seed=cfg.random_seed,
            verbose=False,
        )
        if getattr(cfg, "cb_class_weights", None) == "Balanced":
            kw["auto_class_weights"] = "Balanced"
        return CatBoostClassifier(**kw)
    elif cfg.model_name.lower() == "rf":
        return RandomForestClassifier(
            n_estimators=cfg.rf_estimators,
            random_state=cfg.random_seed,
            class_weight="balanced",
            n_jobs=-1,
        )
    else:
        raise ValueError("model_name must be 'catboost' or 'rf'")


def _fit_model(
    model, X_train: pd.DataFrame, y_train: np.ndarray, cfg: TrainConfig
) -> None:
    if (
        cfg.model_name.lower() == "catboost"
        and getattr(cfg, "cb_early_stopping_rounds", None)
        and len(X_train) >= 40
    ):
        X_tr, X_val, y_tr, y_val = tts(
            X_train,
            y_train,
            test_size=0.2,
            random_state=cfg.random_seed,
            stratify=y_train,
        )
        model.fit(
            X_tr,
            y_tr,
            eval_set=(X_val, y_val),
            early_stopping_rounds=cfg.cb_early_stopping_rounds,
            verbose=False,
        )
    else:
        model.fit(X_train, y_train)


def _get_proba(model, X: pd.DataFrame) -> Optional[np.ndarray]:
    if not hasattr(model, "predict_proba"):
        return None
    p = model.predict_proba(X)
    if hasattr(p, "numpy"):
        p = p.numpy()
    return np.asarray(p, dtype=np.float64)


def train_and_evaluate(
    X: pd.DataFrame,
    y: pd.Series,
    cfg: TrainConfig,
    groups: Optional[pd.Series] = None,
    n_splits_group: int = 5,
) -> Dict:
    le = LabelEncoder()
    y_enc = le.fit_transform(y.to_numpy())

    if groups is not None and hasattr(groups, "to_numpy"):
        group_ids = groups.to_numpy()
        gkf = GroupKFold(n_splits=n_splits_group)
        accs, macro_f1s, macro_recalls = [], [], []
        last_model = None
        last_te_idx = None
        last_cm = None
        for tr_idx, te_idx in gkf.split(X, y_enc, group_ids):
            X_train, X_test = X.iloc[tr_idx], X.iloc[te_idx]
            y_train, y_test = y_enc[tr_idx], y_enc[te_idx]
            if getattr(cfg, "balance_classes", False):
                X_train, y_train = _balance_train_set(
                    X_train,
                    y_train,
                    cfg.balance_min_per_class,
                    cfg.balance_max_per_class,
                    cfg.random_seed,
                )
            if getattr(cfg, "augment_train", False):
                X_train, y_train = _augment_training_set(
                    X_train,
                    y_train,
                    cfg.augment_noise_std,
                    cfg.augment_multiplier,
                    cfg.random_seed,
                )
            model = make_model(cfg)
            _fit_model(model, X_train, y_train, cfg)
            y_pred = model.predict(X_test)
            accs.append(float(accuracy_score(y_test, y_pred)))
            macro_f1s.append(
                float(f1_score(y_test, y_pred, average="macro", zero_division=0))
            )
            r = classification_report(
                y_test,
                y_pred,
                target_names=le.classes_,
                digits=3,
                output_dict=True,
                zero_division=0,
            )
            macro_recalls.append(float(r["macro avg"]["recall"]))
            last_model = model
            last_te_idx = te_idx
            last_cm = confusion_matrix(y_test, y_pred)
        X_te = X.iloc[last_te_idx]
        y_proba = _get_proba(last_model, X_te)
        report = classification_report(
            y_enc[last_te_idx],
            last_model.predict(X_te),
            target_names=le.classes_,
            digits=3,
            output_dict=True,
            zero_division=0,
        )
        report["_accuracy"] = float(np.mean(accs))
        report["_macro_f1"] = float(np.mean(macro_f1s))
        report["_macro_recall"] = float(np.mean(macro_recalls))
        return {
            "model": last_model,
            "label_encoder": le,
            "classes": le.classes_.tolist(),
            "confusion_matrix": last_cm,
            "report": report,
            "X_test": X_te,
            "y_test": y_enc[last_te_idx],
            "y_pred": last_model.predict(X_te),
            "y_proba": y_proba,
        }

    if getattr(cfg, "split_strategy", "temporal") == "temporal_cv":
        n = len(X)
        K = getattr(cfg, "n_folds_temporal_cv", 5)
        K = max(2, min(K, n // 4))
        gap_windows = max(1, int(np.ceil(cfg.window_sec / cfg.hop_sec)))
        accs, macro_f1s, macro_recalls = [], [], []
        cms = []
        split_info_cv = {
            "n_folds": K,
            "n_total": n,
            "n_gap": gap_windows,
            "fold_class_counts_test": [],
        }
        boundaries = [0] + [int(round((k + 1) * n / K)) for k in range(K - 1)] + [n]
        last_model = None
        last_te_idx = None
        for k in range(K):
            b_start, b_end = boundaries[k], boundaries[k + 1]
            test_idx = np.arange(b_start, b_end)
            train_left_end = max(0, b_start - gap_windows)
            train_right_start = min(n, b_end + gap_windows)
            train_idx = np.concatenate(
                [np.arange(0, train_left_end), np.arange(train_right_start, n)]
            )
            train_idx = train_idx[train_idx < n]
            if len(train_idx) < 2 or len(test_idx) < 1:
                continue
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y_enc[train_idx], y_enc[test_idx]
            if getattr(cfg, "balance_classes", False):
                X_train, y_train = _balance_train_set(
                    X_train,
                    y_train,
                    cfg.balance_min_per_class,
                    cfg.balance_max_per_class,
                    cfg.random_seed,
                )
            if getattr(cfg, "augment_train", False):
                X_train, y_train = _augment_training_set(
                    X_train,
                    y_train,
                    cfg.augment_noise_std,
                    cfg.augment_multiplier,
                    cfg.random_seed,
                )
            model = make_model(cfg)
            _fit_model(model, X_train, y_train, cfg)
            y_pred = model.predict(X_test)
            accs.append(float(accuracy_score(y_test, y_pred)))
            macro_f1s.append(
                float(f1_score(y_test, y_pred, average="macro", zero_division=0))
            )
            r = classification_report(
                y_test,
                y_pred,
                labels=np.arange(len(le.classes_)),
                target_names=le.classes_,
                digits=3,
                output_dict=True,
                zero_division=0,
            )
            macro_recalls.append(float(r["macro avg"]["recall"]))
            cms.append(
                confusion_matrix(y_test, y_pred, labels=np.arange(len(le.classes_)))
            )
            split_info_cv["fold_class_counts_test"].append(
                {c: int(np.sum(y_test == i)) for i, c in enumerate(le.classes_)}
            )
            last_model = model
            last_te_idx = test_idx
        if not accs:
            raise ValueError("temporal_cv: no valid folds")
        split_info_cv["macro_f1_mean"] = float(np.mean(macro_f1s))
        split_info_cv["macro_f1_std"] = float(np.std(macro_f1s))
        split_info_cv["accuracy_mean"] = float(np.mean(accs))
        split_info_cv["accuracy_std"] = float(np.std(accs))
        report = classification_report(
            y_enc[last_te_idx],
            last_model.predict(X.iloc[last_te_idx]),
            target_names=le.classes_,
            digits=3,
            output_dict=True,
            zero_division=0,
        )
        report["_accuracy"] = float(np.mean(accs))
        report["_macro_f1"] = float(np.mean(macro_f1s))
        report["_macro_recall"] = float(np.mean(macro_recalls))
        cm_avg = (
            np.mean(cms, axis=0)
            if cms
            else np.zeros((len(le.classes_), len(le.classes_)))
        )
        X_te = X.iloc[last_te_idx]
        y_proba = _get_proba(last_model, X_te)
        return {
            "model": last_model,
            "label_encoder": le,
            "classes": le.classes_.tolist(),
            "confusion_matrix": cm_avg.astype(int),
            "report": report,
            "split_info": split_info_cv,
            "X_test": X_te,
            "y_test": y_enc[last_te_idx],
            "y_pred": last_model.predict(X_te),
            "y_proba": y_proba,
        }

    split_info: Dict = {}
    if getattr(cfg, "split_strategy", "temporal") == "temporal":
        n = len(X)
        gap_windows = max(1, int(np.ceil(cfg.window_sec / cfg.hop_sec)))
        n_available = n - gap_windows
        min_count = getattr(cfg, "min_test_count_per_class", 1)
        if n_available < 2:
            n_train_final = max(1, n - 1)
            n_test_final = n - n_train_final
            gap_windows = 0
            n_available = n
            test_has_all_classes = False
        else:
            train_frac = 1.0 - cfg.test_size
            n_train_default = int(np.floor(train_frac * n_available))
            n_train_default = max(1, min(n_train_default, n_available - 1))
            n_test_default = n_available - n_train_default

            def _test_ok(nt: int) -> bool:
                ntst = n_available - nt
                if ntst < 1:
                    return False
                t_start = nt + gap_windows
                t_idx = np.arange(t_start, t_start + ntst)
                t_idx = t_idx[t_idx < n]
                if len(t_idx) < 1:
                    return False
                for i in range(len(le.classes_)):
                    if np.sum(y_enc[t_idx] == i) < min_count:
                        return False
                return True

            n_train_final = n_train_default
            test_has_all_classes = _test_ok(n_train_final)
            if not test_has_all_classes:
                for delta in range(1, n_available):
                    for n_train_cand in (
                        n_train_default - delta,
                        n_train_default + delta,
                    ):
                        if 1 <= n_train_cand < n_available and _test_ok(n_train_cand):
                            n_train_final = n_train_cand
                            test_has_all_classes = True
                            break
                    if test_has_all_classes:
                        break
            n_test_final = n_available - n_train_final
            n_test_final = max(1, n_test_final)

        train_idx = np.arange(0, n_train_final)
        test_start = n_train_final + gap_windows
        test_idx = np.arange(test_start, test_start + n_test_final)
        test_idx = test_idx[test_idx < n]
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y_enc[train_idx], y_enc[test_idx]
        split_info = {
            "n_total": n,
            "n_train": len(train_idx),
            "n_gap": gap_windows,
            "n_test": len(test_idx),
            "test_has_all_classes": test_has_all_classes,
        }
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_enc,
            test_size=cfg.test_size,
            random_state=cfg.random_seed,
            stratify=y_enc,
        )
        split_info = {
            "n_total": len(X),
            "n_train": len(X_train),
            "n_gap": 0,
            "n_test": len(X_test),
        }
    if getattr(cfg, "balance_classes", False):
        X_train, y_train = _balance_train_set(
            X_train,
            y_train,
            cfg.balance_min_per_class,
            cfg.balance_max_per_class,
            cfg.random_seed,
        )
    if getattr(cfg, "augment_train", False):
        X_train, y_train = _augment_training_set(
            X_train,
            y_train,
            cfg.augment_noise_std,
            cfg.augment_multiplier,
            cfg.random_seed,
        )
    model = make_model(cfg)
    _fit_model(model, X_train, y_train, cfg)
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=le.classes_,
        digits=3,
        output_dict=True,
        zero_division=0,
    )
    report["_accuracy"] = float(accuracy_score(y_test, y_pred))
    report["_macro_f1"] = float(
        f1_score(y_test, y_pred, average="macro", zero_division=0)
    )
    report["_macro_recall"] = float(report["macro avg"]["recall"])

    split_info["class_counts_train"] = {
        c: int(np.sum(y_train == i)) for i, c in enumerate(le.classes_)
    }
    split_info["class_counts_test"] = {
        c: int(np.sum(y_test == i)) for i, c in enumerate(le.classes_)
    }
    y_proba = _get_proba(model, X_test)
    return {
        "model": model,
        "label_encoder": le,
        "classes": le.classes_.tolist(),
        "confusion_matrix": cm,
        "report": report,
        "split_info": split_info,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_proba": y_proba,
    }


def save_artifacts(result: Dict, out_dir: str, cfg: TrainConfig) -> None:
    os.makedirs(out_dir, exist_ok=True)

    report = result["report"]
    macro_recall = report.get(
        "_macro_recall", report.get("macro avg", {}).get("recall", 0)
    )
    metrics = {
        "accuracy": report.get("_accuracy", report.get("accuracy", 0)),
        "macro_f1": report.get(
            "_macro_f1", report.get("macro avg", {}).get("f1-score", 0)
        ),
        "macro_recall": macro_recall,
        "balanced_accuracy": macro_recall,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    report_export = {k: v for k, v in report.items() if not k.startswith("_")}
    report_export["split"] = result.get("split_info", {})
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report_export, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "split_info.json"), "w", encoding="utf-8") as f:
        split_out = dict(result.get("split_info", {}))
        if "transition_coverage" in result:
            split_out["transition_coverage"] = result["transition_coverage"]
        if "n_total_windows_dataset" in result:
            split_out["n_total_windows_dataset"] = result["n_total_windows_dataset"]
        if "n_transition_windows_dataset" in result:
            split_out["n_transition_windows_dataset"] = result[
                "n_transition_windows_dataset"
            ]
        if "transition_windows_per_class" in result:
            split_out["transition_windows_per_class"] = result[
                "transition_windows_per_class"
            ]
        if "transition_ratio_per_class" in result:
            split_out["transition_ratio_per_class"] = result[
                "transition_ratio_per_class"
            ]
        json.dump(split_out, f, ensure_ascii=False, indent=2)

    np.save(os.path.join(out_dir, "confusion_matrix.npy"), result["confusion_matrix"])

    if result.get("y_proba") is not None:
        np.save(os.path.join(out_dir, "test_proba.npy"), result["y_proba"])
        with open(
            os.path.join(out_dir, "test_proba_classes.json"), "w", encoding="utf-8"
        ) as f:
            json.dump({"classes": result["classes"]}, f, ensure_ascii=False, indent=2)

    with open(os.path.join(out_dir, "train_config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    with open(os.path.join(out_dir, "label_encoder.pkl"), "wb") as f:
        pickle.dump(result["label_encoder"], f)

    model = result["model"]
    if cfg.model_name.lower() == "catboost":
        model.save_model(os.path.join(out_dir, "model.cbm"))
    else:
        with open(os.path.join(out_dir, "model.pkl"), "wb") as f:
            pickle.dump(model, f)
