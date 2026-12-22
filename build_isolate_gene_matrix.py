#!/usr/bin/env python3
"""Build a per-isolate gene PRESENCE/ABSENCE matrix from gene summaries.

For bacterial isolates (single genomes), ARG abundance is not meaningful (reads
come from one genome, and assembled contigs contribute once each), so every gene
is encoded as 1 (detected at the upstream coverage threshold) or 0 (absent).

Supports merging several sources -- e.g. read-derived samples keyed by SRA run
accession and assembly-derived samples keyed by genome_id -- into a single
matrix, remapping folder names to a stable genome_id so rows align with the AST
label files. A provenance table records which source each sample came from, so
read- vs assembly-derived batch effects can be checked downstream.

Usage:
  # single source (read-derived)
  python build_isolate_gene_matrix.py \
      --gene_summaries reads=output/isolate_gene_summaries \
      --samplesheet cattle_ecoli_ast/samplesheet.csv \
      --out output/isolate_gene_presence.tsv

  # merged read + assembly sources
  python build_isolate_gene_matrix.py \
      --gene_summaries reads=output/isolate_gene_summaries \
                       assembly=output/assembly_gene_summaries \
      --samplesheet cattle_ecoli_ast/samplesheet.csv \
      --out output/isolate_gene_presence_all.tsv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build isolate gene presence/absence matrix.")
    p.add_argument("--gene_summaries", nargs="+",
                   default=[f"reads={ROOT / 'output' / 'isolate_gene_summaries'}"],
                   help="One or more gene-summary dirs as LABEL=PATH (or bare PATH). "
                        "Each contains <sample>/gene_summary.tsv.")
    p.add_argument("--out", type=Path,
                   default=ROOT / "output" / "isolate_gene_presence.tsv")
    p.add_argument("--provenance", type=Path, default=None,
                   help="Where to write the sample provenance table "
                        "(default: alongside --out as *_provenance.csv).")
    p.add_argument("--samplesheet", type=Path, default=None,
                   help="Optional CSV mapping folder id to a target id (e.g. samplesheet.csv).")
    p.add_argument("--id_from", default="sra_accession",
                   help="Samplesheet column matching the gene_summary folder name.")
    p.add_argument("--id_to", default="genome_id",
                   help="Samplesheet column to use as the output sample_id.")
    return p.parse_args()


def parse_source(spec: str) -> tuple[str, Path]:
    """Parse 'label=path' or bare 'path' into (label, path)."""
    if "=" in spec:
        label, _, raw = spec.partition("=")
        return label.strip(), Path(raw.strip())
    path = Path(spec)
    return path.name, path


def load_present_genes(path: Path) -> list[str]:
    if not path.exists():
        return []
    df = pd.read_csv(path, sep="\t")
    if df.empty or "Gene_ID" not in df.columns:
        return []
    return df["Gene_ID"].astype(str).unique().tolist()


def main() -> None:
    args = parse_args()

    sources = [parse_source(s) for s in args.gene_summaries]
    per_sample: dict[str, dict[str, int]] = {}
    provenance: list[dict[str, object]] = []

    for label, raw_dir in sources:
        summaries_dir = raw_dir.resolve()
        if not summaries_dir.exists():
            raise SystemExit(f"Gene summaries directory not found: {summaries_dir}")
        sample_dirs = sorted(p for p in summaries_dir.iterdir() if p.is_dir())
        if not sample_dirs:
            raise SystemExit(f"No sample folders under: {summaries_dir}")

        for sample_dir in sample_dirs:
            folder = sample_dir.name
            if folder in per_sample:
                print(f"  WARNING: {folder} seen in more than one source; "
                      f"keeping the first occurrence and skipping '{label}'.")
                continue
            genes = load_present_genes(sample_dir / "gene_summary.tsv")
            per_sample[folder] = {g: 1 for g in genes}
            provenance.append({"folder_name": folder, "source": label,
                               "n_genes_detected": len(genes)})
        print(f"Source '{label}': {len(sample_dirs)} samples from {summaries_dir}")

    # Reindex explicitly: from_dict drops keys whose dict is empty, which would
    # silently delete isolates with no ARG detected at the coverage threshold
    # (a real outcome for fully susceptible isolates). They must stay as 0-rows.
    matrix = (pd.DataFrame.from_dict(per_sample, orient="index")
              .reindex(list(per_sample.keys()))
              .fillna(0)
              .astype(int))
    matrix.index.name = "folder_name"
    matrix = matrix.reset_index()

    n_empty = int((matrix.drop(columns=["folder_name"]).sum(axis=1) == 0).sum())
    if n_empty:
        print(f"  NOTE: {n_empty} sample(s) had no ARG detected; "
              f"retained as all-zero rows.")

    prov = pd.DataFrame(provenance)

    # Optional id remap (folder name -> genome_id) so labels line up.
    if args.samplesheet:
        ss = pd.read_csv(args.samplesheet, dtype=str).fillna("")
        if args.id_from not in ss.columns or args.id_to not in ss.columns:
            raise SystemExit(f"Samplesheet missing {args.id_from} or {args.id_to}.")
        id_map = {k: v for k, v in zip(ss[args.id_from], ss[args.id_to]) if k}
        valid_targets = set(ss[args.id_to])
        # Assembly-derived folders are already genome_ids, so pass them through.
        matrix["sample_id"] = matrix["folder_name"].map(lambda x: id_map.get(x, x))
        prov["sample_id"] = prov["folder_name"].map(lambda x: id_map.get(x, x))
        recognized = matrix["sample_id"].isin(valid_targets).sum()
        print(f"ID remap {args.id_from}->{args.id_to}: "
              f"{recognized}/{len(matrix)} samples resolve to a known {args.id_to}.")
        unknown = matrix.loc[~matrix["sample_id"].isin(valid_targets), "sample_id"].tolist()
        if unknown:
            print(f"  WARNING: {len(unknown)} sample(s) not in samplesheet: {unknown[:5]}")
    else:
        matrix["sample_id"] = matrix["folder_name"]
        prov["sample_id"] = prov["folder_name"]

    dups = matrix["sample_id"].duplicated(keep=False)
    if dups.any():
        print(f"  WARNING: duplicate sample_id after remap: "
              f"{sorted(matrix.loc[dups, 'sample_id'].unique())[:5]}")

    gene_cols = [c for c in matrix.columns if c not in ("folder_name", "sample_id")]
    matrix = matrix[["sample_id"] + gene_cols].sort_values("sample_id").reset_index(drop=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(args.out, sep="\t", index=False)

    prov_path = args.provenance or args.out.with_name(args.out.stem + "_provenance.csv")
    prov[["sample_id", "folder_name", "source", "n_genes_detected"]].to_csv(prov_path, index=False)

    print(f"\nWrote presence/absence matrix: {matrix.shape[0]} isolates x {len(gene_cols)} genes")
    print(f"  {args.out}")
    print(f"  provenance: {prov_path}")
    if prov["source"].nunique() > 1:
        summary = prov.groupby("source")["n_genes_detected"].agg(["count", "mean"]).round(1)
        summary.columns = ["n_samples", "mean_genes_detected"]
        print("\nPer-source gene detection (check for batch effects):")
        print(summary.to_string())


if __name__ == "__main__":
    main()
