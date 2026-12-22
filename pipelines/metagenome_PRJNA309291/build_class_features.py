#!/usr/bin/env python3
"""Aggregate per-gene summaries into per-sample drug-class count features."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DRUG_CLASSES = [
    "beta_lactam",
    "tetracycline",
    "macrolide",
    "aminoglycoside",
    "fluoroquinolone",
    "glycopeptide",
    "sulfonamide",
    "trimethoprim",
    "phenicol",
    "efflux",
    "other_or_unknown",
]


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Build per-sample ARG drug-class count table from gene summaries."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=root,
        help="Project root directory (default: directory containing this script).",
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
        help="Output TSV path (default: <root>/output/arg_class_features.tsv).",
    )
    return parser.parse_args()


def load_gene_summary(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["Gene_ID", "Class", "Read_Count"])
    df = pd.read_csv(path, sep="\t")
    required = {"Class", "Read_Count"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path} must contain columns: {required}")
    df["Read_Count"] = pd.to_numeric(df["Read_Count"], errors="coerce").fillna(0.0)
    df["Class"] = df["Class"].astype(str)
    return df


def summarize_sample(sample_id: str, gene_summary: pd.DataFrame) -> dict[str, float | str]:
    row: dict[str, float | str] = {"sample_id": sample_id}
    class_counts = gene_summary.groupby("Class")["Read_Count"].sum()

    total = 0.0
    for drug_class in DRUG_CLASSES:
        count = float(class_counts.get(drug_class, 0.0))
        row[f"class_{drug_class}_count"] = count
        total += count

    row["total_ARG_hits"] = total
    return row


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    gene_summaries_dir = (args.gene_summaries or root / "output" / "gene_summaries").resolve()
    out_path = (args.out or root / "output" / "arg_class_features.tsv").resolve()

    if not gene_summaries_dir.exists():
        raise FileNotFoundError(f"Gene summaries directory not found: {gene_summaries_dir}")

    sample_dirs = sorted(p for p in gene_summaries_dir.iterdir() if p.is_dir())
    if not sample_dirs:
        raise FileNotFoundError(f"No sample folders found under: {gene_summaries_dir}")

    rows = []
    for sample_dir in sample_dirs:
        summary_path = sample_dir / "gene_summary.tsv"
        gene_summary = load_gene_summary(summary_path)
        rows.append(summarize_sample(sample_dir.name, gene_summary))

    df = pd.DataFrame(rows).sort_values("sample_id").reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, sep="\t", index=False)

    print(f"Wrote class-level features for {len(df)} samples to:\n  {out_path}")
    print(f"Shape: {df.shape}")


if __name__ == "__main__":
    main()
