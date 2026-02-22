from __future__ import annotations

import argparse
import pandas as pd


def _normalize_activity(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()


def main():
    p = argparse.ArgumentParser(description="Merge window dataset CSVs (same columns)")
    p.add_argument("--inputs", nargs="+", required=True, help="Paths to windowed dataset CSV files (same columns)")
    p.add_argument("--out", required=True, help="Output merged CSV path")
    p.add_argument("--no-normalize", action="store_true", help="Do not normalize Activity to lowercase")
    args = p.parse_args()

    dfs = []
    for path in args.inputs:
        df = pd.read_csv(path)
        if not args.no_normalize and "Activity" in df.columns:
            df = df.copy()
            df["Activity"] = _normalize_activity(df["Activity"])
        dfs.append(df)

    out = pd.concat(dfs, ignore_index=True)
    out.to_csv(args.out, index=False)
    print("Merged", len(args.inputs), "files ->", args.out)
    print("Total windows:", len(out))
    if "Activity" in out.columns:
        print("Class counts:", out["Activity"].value_counts().to_dict())


if __name__ == "__main__":
    main()
