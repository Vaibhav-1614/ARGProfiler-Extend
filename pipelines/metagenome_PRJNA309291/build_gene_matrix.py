#!/usr/bin/env python3
"""Build per-sample gene relative-abundance matrix from gene summaries."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Build gene-level feature matrix from gene summaries.")
    parser.add_argument(
        "--root",
        type=Path,
        default=root,
        help="Project root (default: directory containing this script).",
    )
    parser.add_argument(
        "--gene_summaries",
        type=Path,
        default=None,
        help="Directory with <sample>/gene_summary.tsv (default: <root>/output/gene_summaries).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output TSV (default: <root>/output/gene_features_raw.tsv).",
    )
    parser.add_argument(
        "--log_transform",
        action="store_true",
        default=True,
        help="Apply log1p to relative abundances (default: True).",
    )
    parser.add_argument(
        "--no_log_transform",
        action="store_false",
        dest="log_transform",
        help="Disable log1p transform.",
    )
    return parser.parse_args()


def load_sample_gene_counts(path: Path) -> pd.Series:
    if not path.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(path, sep="\t")
    if df.empty or "Gene_ID" not in df.columns or "Read_Count" not in df.columns:
        return pd.Series(dtype=float)
    df["Gene_ID"] = df["Gene_ID"].astype(str).str.strip()
    df["Read_Count"] = pd.to_numeric(df["Read_Count"], errors="coerce").fillna(0.0)
    return df.groupby("Gene_ID")["Read_Count"].sum()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    summaries_dir = (args.gene_summaries or root / "output" / "gene_summaries").resolve()
    out_path = (args.out or root / "output" / "gene_features_raw.tsv").resolve()

    if not summaries_dir.exists():
        raise FileNotFoundError(f"Gene summaries directory not found: {summaries_dir}")

    sample_dirs = sorted(p for p in summaries_dir.iterdir() if p.is_dir())
    if not sample_dirs:
        raise FileNotFoundError(f"No sample folders under: {summaries_dir}")

    per_sample: dict[str, pd.Series] = {}
    for sample_dir in sample_dirs:
        counts = load_sample_gene_counts(sample_dir / "gene_summary.tsv")
        if counts.empty:
            per_sample[sample_dir.name] = counts
            continue
        total = counts.sum()
        if total > 0:
            rel = counts / total
        else:
            rel = counts
        if args.log_transform:
            rel = np.log1p(rel)
        per_sample[sample_dir.name] = rel

    # Reindex explicitly: from_dict drops keys whose Series is empty, which would
    # silently delete samples with no ARG detected at the coverage threshold and
    # desync this matrix from the class-level matrix. Keep them as all-zero rows.
    matrix = (pd.DataFrame.from_dict(per_sample, orient="index")
              .reindex(list(per_sample.keys()))
              .fillna(0.0))
    matrix.index.name = "sample_id"
    matrix = matrix.reset_index().sort_values("sample_id").reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(out_path, sep="\t", index=False)

    print(f"Wrote gene matrix for {len(matrix)} samples to:\n  {out_path}")
    print(f"Shape: {matrix.shape[0]} samples x {matrix.shape[1] - 1} genes")


if __name__ == "__main__":
    main()
