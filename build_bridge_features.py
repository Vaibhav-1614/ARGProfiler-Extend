#!/usr/bin/env python3
"""Parse KMA PanRes .res files and produce per-sample gene_summary.tsv files."""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd

RES_COLUMNS = [
    "Template",
    "Score",
    "Expected",
    "Template_length",
    "Template_Identity",
    "Template_Coverage",
    "Query_Identity",
    "Query_Coverage",
    "Depth",
    "q_value",
    "p_value",
]

SUMMARY_COLUMNS = [
    "Gene_ID",
    "Class",
    "Read_Count",
    "Mean_Depth",
    "Coverage_Percent",
]


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Build per-sample gene_summary.tsv files from KMA PanRes .res outputs."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=root,
        help="Project root directory (default: directory containing this script).",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=None,
        help="Path to panres_annotations.tsv (default: <root>/panres_annotations.tsv).",
    )
    parser.add_argument(
        "--res_glob",
        default=None,
        help="Glob for .res files (default: <root>/kma_panres/*/*/*.res).",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=None,
        help="Output directory for gene summaries (default: <root>/output/gene_summaries).",
    )
    parser.add_argument(
        "--min_coverage",
        type=float,
        default=95.0,
        help="Minimum Template_Coverage percent to keep a hit (default: 95).",
    )
    parser.add_argument(
        "--min_identity",
        type=float,
        default=0.0,
        help="Minimum Template_Identity percent to keep a hit (default: 0, no filter).",
    )
    parser.add_argument(
        "--min_depth",
        type=float,
        default=0.0,
        help="Minimum KMA Depth to keep a hit (default: 0, no filter).",
    )
    parser.add_argument(
        "--max_p_value",
        type=float,
        default=1.0,
        help="Maximum KMA p_value to keep a hit (default: 1, no filter).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing gene_summary.tsv files.",
    )
    return parser.parse_args()


def infer_class(text: str) -> str:
    """Assign each gene to a broad antibiotic drug class from annotation text."""
    txt = (text or "").lower()
    if any(k in txt for k in ["beta-lactam", "bla", "penicillin", "carbapenem"]):
        return "beta_lactam"
    if "tetracyclin" in txt:
        return "tetracycline"
    if any(k in txt for k in ["macrolide", "erm("]):
        return "macrolide"
    if any(k in txt for k in ["aminoglycoside", "aac(", "aph(", "aad("]):
        return "aminoglycoside"
    if any(k in txt for k in ["quinolone", "qnr"]):
        return "fluoroquinolone"
    if "vancomycin" in txt:
        return "glycopeptide"
    if any(k in txt for k in ["sulfonamide", "sul1", "sul2"]):
        return "sulfonamide"
    if any(k in txt for k in ["trimethoprim", "dfr"]):
        return "trimethoprim"
    if any(k in txt for k in ["chloramphenicol", "cat("]):
        return "phenicol"
    if "efflux" in txt:
        return "efflux"
    return "other_or_unknown"


def load_panres_annotations(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"PanRes annotation file not found: {path}")

    print(f"Loading PanRes annotations from: {path}")
    ann = pd.read_csv(path, sep="\t", comment="#", dtype=str)
    required = {"gene", "variable", "value"}
    if not required.issubset(ann.columns):
        raise ValueError(f"Annotations must contain columns: {required}")

    agg = (
        ann.groupby("gene")["value"]
        .apply(lambda s: "|".join(x for x in s.dropna()))
        .reset_index()
        .rename(columns={"value": "all_text"})
    )
    agg["drug_class"] = agg["all_text"].apply(infer_class)
    return agg[["gene", "drug_class"]]


def parse_panres_res(res_path: Path) -> pd.DataFrame:
    print(f"  Reading: {res_path}")
    rows = []
    with res_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) < len(RES_COLUMNS):
                continue
            rows.append(parts[: len(RES_COLUMNS)])

    if not rows:
        print("  WARNING: no data rows found in this .res file.")
        return pd.DataFrame(columns=RES_COLUMNS)

    df = pd.DataFrame(rows, columns=RES_COLUMNS)
    for col in ["Score", "Template_Identity", "Template_Coverage", "Query_Identity", "Depth",
                "q_value", "p_value"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def parse_panres_mapstat(mapstat_path: Path) -> pd.DataFrame:
    if not mapstat_path.exists():
        print(f"  WARNING: mapstat file not found: {mapstat_path}")
        return pd.DataFrame(columns=["refSequence", "fragmentCount"])

    rows = []
    header = None
    with mapstat_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("# refSequence"):
                header = line.lstrip("#").strip().split("\t")
                continue
            if line.startswith("#") or not line.strip() or header is None:
                continue
            parts = line.strip().split("\t")
            if len(parts) < len(header):
                continue
            rows.append(dict(zip(header, parts)))

    if not rows:
        return pd.DataFrame(columns=["refSequence", "fragmentCount"])

    df = pd.DataFrame(rows)
    df["fragmentCount"] = pd.to_numeric(df["fragmentCount"], errors="coerce").fillna(0)
    return df[["refSequence", "fragmentCount"]]


def mapstat_path_for_res(res_path: Path) -> Path:
    return res_path.with_suffix(".mapstat")


def empty_summary() -> pd.DataFrame:
    return pd.DataFrame(columns=SUMMARY_COLUMNS)


def build_gene_summary(
    res_df: pd.DataFrame,
    mapstat_df: pd.DataFrame,
    ann_df: pd.DataFrame,
    min_coverage: float,
    min_identity: float = 0.0,
    min_depth: float = 0.0,
    max_p_value: float = 1.0,
) -> pd.DataFrame:
    keep = res_df["Template_Coverage"] >= min_coverage
    # Optional stricter detection criteria; the defaults leave the coverage rule as the only filter.
    if min_identity > 0:
        keep &= res_df["Template_Identity"] >= min_identity
    if min_depth > 0:
        keep &= res_df["Depth"] >= min_depth
    if max_p_value < 1:
        keep &= res_df["p_value"] <= max_p_value
    filtered = res_df[keep].copy()
    if filtered.empty:
        return empty_summary()

    merged = filtered.merge(
        ann_df,
        left_on="Template",
        right_on="gene",
        how="left",
    )
    merged["drug_class"] = merged["drug_class"].fillna("other_or_unknown")

    if not mapstat_df.empty:
        merged = merged.merge(
            mapstat_df,
            left_on="Template",
            right_on="refSequence",
            how="left",
        )
        merged["fragmentCount"] = merged["fragmentCount"].fillna(0)
        read_count_col = "fragmentCount"
    else:
        read_count_col = "Score"

    summary = merged[
        ["Template", "drug_class", read_count_col, "Depth", "Template_Coverage"]
    ].copy()
    summary.columns = [
        "Gene_ID",
        "Class",
        "Read_Count",
        "Mean_Depth",
        "Coverage_Percent",
    ]

    summary = summary.groupby(["Gene_ID", "Class"], as_index=False).agg(
        Read_Count=("Read_Count", "sum"),
        Mean_Depth=("Mean_Depth", "mean"),
        Coverage_Percent=("Coverage_Percent", "mean"),
    )
    return summary.sort_values("Gene_ID").reset_index(drop=True)


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    annotations = (args.annotations or root / "panres_annotations.tsv").resolve()
    res_glob = args.res_glob or str(root / "kma_panres" / "*" / "*" / "*.res")
    out_dir = (args.out_dir or root / "output" / "gene_summaries").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ann_df = load_panres_annotations(annotations)
    res_files = sorted(glob.glob(res_glob))
    if not res_files:
        raise FileNotFoundError(f"No .res files found with pattern:\n  {res_glob}")

    print(f"\nFound {len(res_files)} .res file(s).\n")

    for res_path_str in res_files:
        res_path = Path(res_path_str)
        sample_id = res_path.parent.name
        out_path = out_dir / sample_id / "gene_summary.tsv"
        print(f"Processing sample: {sample_id}")

        if out_path.exists() and not args.force:
            print("  Skipping — gene_summary.tsv already exists.\n")
            continue

        res_df = parse_panres_res(res_path)
        mapstat_df = parse_panres_mapstat(mapstat_path_for_res(res_path))

        if res_df.empty:
            print("  No data — writing empty gene_summary.tsv.\n")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            empty_summary().to_csv(out_path, sep="\t", index=False)
            continue

        summary = build_gene_summary(
            res_df=res_df,
            mapstat_df=mapstat_df,
            ann_df=ann_df,
            min_coverage=args.min_coverage,
            min_identity=args.min_identity,
            min_depth=args.min_depth,
            max_p_value=args.max_p_value,
        )

        if summary.empty:
            print("  No high-confidence hits — writing empty gene_summary.tsv.\n")
        else:
            print(f"  Written {len(summary)} gene rows.")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out_path, sep="\t", index=False)
        print(f"  Output: {out_path}\n")

    print("=" * 60)
    print(f"Done. Per-sample gene_summary.tsv files are in:\n  {out_dir}")
    print("\nNext steps:")
    print(f"  python build_class_features.py --root {root}")
    print(f"  python engineered_features.py --root {root}")
    print(
        f"  python runner.py --feature_matrix {root / 'output' / 'arg_class_features_engineered.tsv'} "
        f"--labels {root / 'labels.csv'} --out {root / 'output' / 'ml_results'}"
    )


if __name__ == "__main__":
    main()
