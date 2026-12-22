#!/usr/bin/env python3
"""Build paired pre/post delta feature matrix at animal level."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Compute post-minus-pre delta features per animal.")
    parser.add_argument(
        "--features",
        type=Path,
        required=True,
        help="Per-sample feature matrix TSV with sample_id column.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="metadata_samples.csv (default: <root>/output/metadata_samples.csv).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output delta feature matrix TSV.",
    )
    parser.add_argument(
        "--labels_out",
        type=Path,
        required=True,
        help="Output labels CSV for animal-level targets.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=root,
        help="Project root for default metadata path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    metadata_path = (args.metadata or root / "output" / "metadata_samples.csv").resolve()

    features = pd.read_csv(args.features, sep="\t")
    metadata = pd.read_csv(metadata_path)

    if "sample_id" not in features.columns:
        raise ValueError("Feature matrix must contain sample_id column.")

    features["sample_id"] = features["sample_id"].astype(str).str.strip()
    metadata["sample_id"] = metadata["sample_id"].astype(str).str.strip()

    merged = metadata.merge(features, on="sample_id", how="inner")
    if merged.empty:
        raise ValueError("No overlap between metadata and feature matrix sample_id values.")

    meta_cols = {"sample_id", "animal_id", "timepoint", "group", "sample_name"}
    feature_cols = [c for c in features.columns if c != "sample_id"]

    delta_rows = []
    label_rows = []

    for animal_id, group_df in merged.groupby("animal_id"):
        group_df = group_df.set_index("timepoint")
        if "pre" not in group_df.index or "post" not in group_df.index:
            continue

        pre_row = group_df.loc["pre"]
        post_row = group_df.loc["post"]
        group = str(pre_row["group"])
        if str(post_row["group"]) != group:
            raise ValueError(f"Group mismatch for animal {animal_id}")

        pre_vals = pre_row[feature_cols].astype(float)
        post_vals = post_row[feature_cols].astype(float)
        delta = post_vals - pre_vals

        sample_key = f"animal_{animal_id}"
        row = {"sample_id": sample_key}
        row.update(delta.to_dict())
        delta_rows.append(row)
        label_rows.append({"sample_id": sample_key, "target": group})

    if not delta_rows:
        raise ValueError("No paired delta features were produced.")

    delta_df = pd.DataFrame(delta_rows).sort_values("sample_id").reset_index(drop=True)
    labels_df = pd.DataFrame(label_rows).sort_values("sample_id").reset_index(drop=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.labels_out.parent.mkdir(parents=True, exist_ok=True)
    delta_df.to_csv(args.out, sep="\t", index=False)
    labels_df.to_csv(args.labels_out, index=False)

    print(f"Wrote delta features for {len(delta_df)} animals to:\n  {args.out}")
    print(f"Labels: {labels_df['target'].value_counts().to_dict()}")
    print(f"Feature columns: {len(feature_cols)}")


if __name__ == "__main__":
    main()
