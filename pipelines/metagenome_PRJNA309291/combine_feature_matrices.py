#!/usr/bin/env python3
"""Horizontally combine two per-sample feature matrices on sample_id."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combine two feature matrices by sample_id.")
    parser.add_argument("--matrix_a", type=Path, required=True, help="First feature matrix TSV.")
    parser.add_argument("--matrix_b", type=Path, required=True, help="Second feature matrix TSV.")
    parser.add_argument("--out", type=Path, required=True, help="Combined output TSV.")
    parser.add_argument(
        "--prefix_a",
        default="",
        help="Optional prefix for columns from matrix_a (excluding sample_id).",
    )
    parser.add_argument(
        "--prefix_b",
        default="",
        help="Optional prefix for columns from matrix_b (excluding sample_id).",
    )
    return parser.parse_args()


def load_matrix(path: Path, prefix: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    if "sample_id" not in df.columns:
        raise ValueError(f"{path} must contain sample_id column.")
    df["sample_id"] = df["sample_id"].astype(str).str.strip()
    if prefix:
        rename = {
            col: f"{prefix}{col}"
            for col in df.columns
            if col != "sample_id"
        }
        df = df.rename(columns=rename)
    return df


def main() -> None:
    args = parse_args()
    a = load_matrix(args.matrix_a, args.prefix_a)
    b = load_matrix(args.matrix_b, args.prefix_b)

    combined = a.merge(b, on="sample_id", how="inner")
    if combined.empty:
        raise ValueError("No overlapping sample_id values between matrices.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.out, sep="\t", index=False)
    print(f"Combined {len(combined)} samples, {combined.shape[1] - 1} features -> {args.out}")


if __name__ == "__main__":
    main()
