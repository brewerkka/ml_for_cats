from __future__ import annotations

import argparse
import os
import pandas as pd

from imu_ml.train import TrainConfig, load_feature_dataset, train_and_evaluate, save_artifacts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, help="Window dataset CSV from make_dataset.py")
    p.add_argument("--outdir", required=True, help="Directory for trained model + metrics")
    p.add_argument("--model", default="catboost", choices=["catboost", "rf"])
    p.add_argument("--test", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split", default="temporal", choices=["temporal", "stratified", "temporal_cv"],
                   help="temporal = один разрез + gap; temporal_cv = K фолдов по времени + gap; stratified = случайный (оптимистично)")
    p.add_argument("--window-sec", type=float, default=2.0, help="T (для gap при temporal split)")
    p.add_argument("--hop-sec", type=float, default=0.5, help="S (для gap при temporal split)")
    p.add_argument("--min-test-count", type=int, default=1, help="При temporal: в test должно быть >= N окон каждого класса (иначе test_has_all_classes=false)")
    p.add_argument("--exclude-transition", action="store_true", help="Exclude transition windows from train/test")
    p.add_argument("--group-by", default=None, help="Column for GroupKFold (e.g. animal_id); if present, use group-wise split")
    p.add_argument("--n-splits", type=int, default=5, help="GroupKFold n_splits when --group-by is set")
    p.add_argument("--n-folds", type=int, default=5, help="При --split temporal_cv: число фолдов")
    p.add_argument("--augment", action="store_true", help="Аугментация обучающей выборки: копии с гауссовым шумом по признакам (для публикации описать в методике)")
    p.add_argument("--augment-noise-std", type=float, default=0.05, help="Доля от std признака при аугментации (типично 0.03–0.1)")
    p.add_argument("--augment-multiplier", type=int, default=2, help="Во сколько раз увеличить обучающую выборку (2 = original + 1 копия с шумом)")
    p.add_argument("--balance", action="store_true", help="Выровнять классы в train: oversample меньшинств, опционально undersample большинств (тест не трогаем)")
    p.add_argument("--balance-min", type=int, default=10, metavar="N", help="При --balance: довести классы с < N примеров в train до N (oversample)")
    p.add_argument("--balance-max", type=int, default=None, metavar="N", help="При --balance: обрезать классы с > N примеров до N (undersample); по умолч. не задано")
    p.add_argument("--cb-iterations", type=int, default=600, help="CatBoost: iterations")
    p.add_argument("--cb-depth", type=int, default=6, help="CatBoost: depth (при малой выборке можно 4)")
    p.add_argument("--cb-lr", type=float, default=0.08, help="CatBoost: learning_rate")
    p.add_argument("--cb-l2", type=float, default=6.0, help="CatBoost: l2_leaf_reg (при малой выборке можно 10+)")
    p.add_argument("--cb-early-stopping", type=int, default=50, metavar="N", help="CatBoost: early_stopping_rounds (0 = выкл)")
    args = p.parse_args()

    cb_early = args.cb_early_stopping if args.cb_early_stopping > 0 else None
    cfg = TrainConfig(
        model_name=args.model,
        test_size=args.test,
        random_seed=args.seed,
        split_strategy=args.split,
        exclude_transition_windows=args.exclude_transition,
        window_sec=args.window_sec,
        hop_sec=args.hop_sec,
        min_test_count_per_class=args.min_test_count,
        n_folds_temporal_cv=args.n_folds,
        augment_train=args.augment,
        augment_noise_std=args.augment_noise_std,
        augment_multiplier=args.augment_multiplier,
        balance_classes=args.balance,
        balance_min_per_class=args.balance_min,
        balance_max_per_class=args.balance_max,
        cb_iterations=args.cb_iterations,
        cb_depth=args.cb_depth,
        cb_lr=args.cb_lr,
        cb_l2=args.cb_l2,
        cb_early_stopping_rounds=cb_early,
    )
    X, y, meta, groups = load_feature_dataset(
        args.dataset,
        exclude_transition=args.exclude_transition,
        group_col=args.group_by,
    )
    df_full = pd.read_csv(args.dataset)
    n_total_windows = len(df_full)
    n_transition = int(df_full["is_transition"].sum()) if "is_transition" in df_full.columns else 0
    transition_coverage = float(n_transition / n_total_windows) if n_total_windows else 0.0
    transition_windows_per_class = {}
    transition_ratio_per_class = {}
    if "Activity" in df_full.columns and "is_transition" in df_full.columns:
        for c in df_full["Activity"].astype(str).unique():
            mask = df_full["Activity"].astype(str) == c
            total_c = int(mask.sum())
            trans_c = int((df_full.loc[mask, "is_transition"] == 1).sum())
            transition_windows_per_class[c] = trans_c
            transition_ratio_per_class[c] = round(trans_c / total_c, 4) if total_c else 0.0

    result = train_and_evaluate(X, y, cfg, groups=groups, n_splits_group=args.n_splits if groups is not None else 5)
    result["transition_coverage"] = transition_coverage
    result["n_total_windows_dataset"] = n_total_windows
    result["n_transition_windows_dataset"] = n_transition
    result["transition_windows_per_class"] = transition_windows_per_class
    result["transition_ratio_per_class"] = transition_ratio_per_class
    save_artifacts(result, args.outdir, cfg)

    report = result["report"]
    print("Saved artifacts to:", args.outdir)
    print("Split:", args.split)
    if args.split == "temporal_cv" and "split_info" in result and "macro_f1_mean" in result.get("split_info", {}):
        si = result["split_info"]
        print(f"CV macro-F1: {si['macro_f1_mean']:.3f} ± {si.get('macro_f1_std', 0):.3f}")
        print(f"CV accuracy:  {si['accuracy_mean']:.3f} ± {si.get('accuracy_std', 0):.3f}")
    for cls_name in result["classes"]:
        if cls_name in report:
            print(f"{cls_name}: F1={report[cls_name]['f1-score']:.3f}  P={report[cls_name]['precision']:.3f}  R={report[cls_name]['recall']:.3f}")
    print(f"Accuracy: {report.get('_accuracy', report.get('accuracy', 0)):.3f}")
    print(f"Macro-F1: {report.get('_macro_f1', report['macro avg']['f1-score']):.3f}")
    print(f"Macro-Recall: {report.get('_macro_recall', report['macro avg']['recall']):.3f}")


if __name__ == "__main__":
    main()
