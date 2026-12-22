#!/usr/bin/env python3
"""Engineer per-class ARG features for machine learning."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Engineer per-class ARG features from arg_class_features.tsv."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=root,
        help="Project root directory (default: directory containing this script).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input TSV (default: <root>/output/arg_class_features.tsv).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output TSV (default: <root>/output/arg_class_features_engineered.tsv).",
    )
    return parser.parse_args()


def dominant_class(row: pd.Series, class_cols: list[str]) -> str:
    counts = {col: float(row[col]) for col in class_cols}
    max_count = max(counts.values())
    if max_count == 0:
        return "none"
    return max(counts, key=counts.get)


def shannon(row: pd.Series, class_cols: list[str]) -> float:
    vals = row[class_cols].astype(float).values
    total = vals.sum()
    if total == 0:
        return 0.0
    proportions = vals / total
    proportions = proportions[proportions > 0]
    return float(-(proportions * np.log(proportions)).sum())


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    input_path = (args.input or root / "output" / "arg_class_features.tsv").resolve()
    out_path = (args.out or root / "output" / "arg_class_features_engineered.tsv").resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path, sep="\t")
    if "sample_id" not in df.columns:
        raise ValueError("Input file must contain a 'sample_id' column.")
    if "total_ARG_hits" not in df.columns:
        raise ValueError("Input file must contain a 'total_ARG_hits' column.")

    class_cols = sorted(col for col in df.columns if col.startswith("class_") and col.endswith("_count"))
    if not class_cols:
        raise ValueError("No class_*_count columns found in input file.")

    for col in class_cols:
        ratio_name = col.replace("_count", "_ratio")
        df[ratio_name] = (df[col] / df["total_ARG_hits"]).fillna(0.0)

    df["class_richness"] = df[class_cols].gt(0).sum(axis=1)
    df["shannon_diversity"] = df.apply(lambda row: shannon(row, class_cols), axis=1)

    dominant_labels = df.apply(lambda row: dominant_class(row, class_cols), axis=1)
    df["dominant_class"] = dominant_labels.str.replace("class_", "", regex=False).str.replace("_count", "", regex=False)

    efflux_col = "class_efflux_count"
    if efflux_col in df.columns:
        df["efflux_to_others_ratio"] = df[efflux_col] / (
            df["total_ARG_hits"] - df[efflux_col] + 1e-9
        )
        df["efflux_to_others_ratio"] = df["efflux_to_others_ratio"].replace(
            [np.inf, -np.inf], 0.0
        )
    else:
        df["efflux_to_others_ratio"] = 0.0

    dominant_dummies = pd.get_dummies(df["dominant_class"], prefix="dominant")
    df = pd.concat([df.drop(columns=["dominant_class"]), dominant_dummies], axis=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, sep="\t", index=False)

    print(f"\nEngineered feature table saved to:\n  {out_path}")
    print(f"Shape: {df.shape}")


if __name__ == "__main__":
    main()
