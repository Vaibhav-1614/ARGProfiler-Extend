#!/usr/bin/env python3
"""Parse SRA metadata into sample-level and animal-pairing tables."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

DUPLICATE_RUNS = {"SRR3185498"}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Build metadata and label files from SraRunTable.csv.")
    parser.add_argument(
        "--root",
        type=Path,
        default=root,
        help="Project root (default: directory containing this script).",
    )
    parser.add_argument(
        "--sra_table",
        type=Path,
        default=None,
        help="Path to SraRunTable.csv (default: <root>/SraRunTable.csv).",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=None,
        help="Output directory (default: <root>/output).",
    )
    return parser.parse_args()


def parse_sample_name(sample_name: str) -> tuple[str, str]:
    """Return (timepoint, group) from strings like 11_Pre_Treatment or 11p2_Post_Control."""
    parts = sample_name.split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected Sample Name format: {sample_name}")
    timepoint = parts[1].lower()
    group = parts[2].lower()
    if timepoint not in {"pre", "post"}:
        raise ValueError(f"Unexpected timepoint in Sample Name: {sample_name}")
    if group not in {"treatment", "control"}:
        raise ValueError(f"Unexpected group in Sample Name: {sample_name}")
    return timepoint, group


def animal_id_from_source(source_material_id: str) -> str:
    return re.sub(r"p2$", "", str(source_material_id).strip())


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    sra_path = (args.sra_table or root / "SraRunTable.csv").resolve()
    out_dir = (args.out_dir or root / "output").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(sra_path)
    required = {"Run", "Sample Name", "source_material_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"SraRunTable.csv missing columns: {missing}")

    rows = []
    for _, row in df.iterrows():
        sample_id = str(row["Run"]).strip()
        if sample_id in DUPLICATE_RUNS:
            continue
        sample_name = str(row["Sample Name"]).strip()
        timepoint, group = parse_sample_name(sample_name)
        animal_id = animal_id_from_source(row["source_material_id"])
        rows.append(
            {
                "sample_id": sample_id,
                "animal_id": animal_id,
                "timepoint": timepoint,
                "group": group,
                "sample_name": sample_name,
            }
        )

    metadata = pd.DataFrame(rows).sort_values(["animal_id", "timepoint"]).reset_index(drop=True)
    metadata_path = out_dir / "metadata_samples.csv"
    metadata.to_csv(metadata_path, index=False)

    labels_all = metadata.assign(target=metadata["group"])[["sample_id", "target"]]
    labels_all.to_csv(out_dir / "labels_all_samples.csv", index=False)

    post_only = metadata[metadata["timepoint"] == "post"].copy()
    labels_post = post_only.assign(target=post_only["group"])[["sample_id", "target"]]
    labels_post.to_csv(out_dir / "labels_post_only.csv", index=False)

    print(f"Wrote metadata for {len(metadata)} samples to:\n  {metadata_path}")
    print(f"Animals: {metadata['animal_id'].nunique()}")
    print(f"Pre/Post per animal check:")
    counts = metadata.groupby("animal_id")["timepoint"].nunique()
    if not (counts == 2).all():
        bad = counts[counts != 2].index.tolist()
        raise ValueError(f"Animals without exactly one pre and one post: {bad[:10]}")
    print(f"  All {len(counts)} animals have pre + post samples.")
    print(f"Post-only labels: {len(labels_post)} samples ({labels_post['target'].value_counts().to_dict()})")


if __name__ == "__main__":
    main()
