#!/usr/bin/env python3
"""Detect and remove duplicate isolate records before machine learning.

Public genome databases frequently hold more than one record for the same
physical isolate (e.g. BV-BRC carries a GenBank-derived assembly record and a
separate SRA-linked record for the same NARMS strain, under different
genome_ids and with slightly different naming: "CVM N33429PS" vs
"strain N33429PS"). If both records enter a cross-validated model, the same
organism can sit in a training fold and the matching test fold, and the
resulting performance is inflated by near-duplicate leakage.

This script:
  1. extracts a normalised strain identifier from each genome name,
  2. groups the samples in the merged presence/absence matrix by strain,
  3. verifies that duplicates carry identical AST phenotypes and
     near-identical ARG profiles (a sanity check that they really are the
     same isolate, not merely a naming collision),
  4. keeps one record per strain (preferring the read-derived record, whose
     KMA parameters match the metagenomic branch of the pipeline), and
  5. writes a deduplicated matrix + provenance table + a duplicate report.

Usage:
  python deduplicate_isolates.py
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Deduplicate isolate records by strain.")
    p.add_argument("--matrix", type=Path, default=OUT / "isolate_gene_presence_all.tsv")
    p.add_argument("--provenance", type=Path,
                   default=OUT / "isolate_gene_presence_all_provenance.csv")
    p.add_argument("--genomes", type=Path, default=ROOT / "cattle_ecoli_ast" / "genomes.csv")
    p.add_argument("--phenotypes", type=Path,
                   default=ROOT / "cattle_ecoli_ast" / "phenotype_matrix.csv")
    p.add_argument("--out", type=Path, default=OUT / "isolate_gene_presence_dedup.tsv")
    p.add_argument("--report", type=Path, default=OUT / "isolate_duplicates.csv")
    p.add_argument("--prefer", default="reads",
                   help="Source label to keep when a strain has several records.")
    p.add_argument("--strain_regex", default=r"(N\d+PS)",
                   help="Regex capturing the strain identifier inside genome_name.")
    p.add_argument("--gene_prevalence", type=Path,
                   default=OUT / "isolate_eval" / "gene_prevalence_by_source.csv",
                   help="Optional per-gene source-prevalence table; genes with "
                        "p_fdr<0.05 are excluded from a second, pipeline-neutral "
                        "Hamming comparison.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    X = pd.read_csv(args.matrix, sep="\t", dtype={"sample_id": str}).set_index("sample_id")
    prov = pd.read_csv(args.provenance, dtype=str)
    genomes = pd.read_csv(args.genomes, dtype=str).fillna("")
    pheno = pd.read_csv(args.phenotypes, dtype=str).set_index("genome_id")

    meta = prov.merge(genomes[["genome_id", "genome_name", "biosample_accession",
                               "sra_accession"]],
                      left_on="sample_id", right_on="genome_id", how="left")
    meta["strain"] = meta["genome_name"].str.extract(args.strain_regex, expand=False)
    unresolved = meta["strain"].isna().sum()
    if unresolved:
        print(f"WARNING: {unresolved} sample(s) had no strain id; kept as unique.")
        meta["strain"] = meta["strain"].fillna(meta["sample_id"])

    gene_cols = list(X.columns)
    rows, keep = [], []
    for strain, grp in meta.groupby("strain", sort=True):
        if len(grp) == 1:
            keep.append(grp["sample_id"].iloc[0])
            continue
        preferred = grp[grp["source"] == args.prefer]
        kept = (preferred if not preferred.empty else grp)["sample_id"].iloc[0]
        keep.append(kept)
        ids = grp["sample_id"].tolist()
        # Sanity checks: same phenotype row, near-identical gene profile.
        ph = pheno.reindex(ids).fillna("missing")
        same_pheno = bool((ph.nunique(axis=0) <= 1).all())
        hamming = int((X.loc[ids[0], gene_cols] != X.loc[ids[1], gene_cols]).sum())
        for _, r in grp.iterrows():
            rows.append({
                "strain": strain, "sample_id": r["sample_id"], "source": r["source"],
                "genome_name": r["genome_name"], "sra_accession": r["sra_accession"],
                "biosample_accession": r["biosample_accession"],
                "kept": r["sample_id"] == kept,
                "n_records_for_strain": len(grp),
                "identical_ast_phenotype": same_pheno,
                "gene_profile_hamming_vs_pair": hamming,
            })

    report = pd.DataFrame(rows)
    dedup = X.loc[sorted(keep)]
    dedup_prov = prov[prov["sample_id"].isin(keep)].copy()

    # Reference distance between genuinely distinct isolates, for context.
    rng = np.random.default_rng(0)
    src = prov.set_index("sample_id")["source"]
    reads = X[src.reindex(X.index).to_numpy() == args.prefer]
    ref = [int((reads.iloc[i] != reads.iloc[j]).sum())
           for i, j in rng.integers(0, len(reads), (300, 2)) if i != j]

    dedup.to_csv(args.out, sep="\t")
    dedup_prov.to_csv(args.out.with_name(args.out.stem + "_provenance.csv"), index=False)
    report.to_csv(args.report, index=False)

    n_dup_strains = report["strain"].nunique() if not report.empty else 0
    n_removed = len(X) - len(dedup)
    print(f"Input records:          {len(X)}")
    print(f"Unique strains:         {meta['strain'].nunique()}")
    print(f"Strains with >1 record: {n_dup_strains}")
    print(f"Records removed:        {n_removed}")
    print(f"Deduplicated cohort:    {len(dedup)}  "
          f"({dedup_prov['source'].value_counts().to_dict()})")
    if not report.empty:
        k = report.drop_duplicates("strain")
        print(f"Duplicate pairs with identical AST phenotype: "
              f"{int(k['identical_ast_phenotype'].sum())}/{len(k)}")
        print(f"Gene-profile Hamming within duplicate pairs: "
              f"mean {k['gene_profile_hamming_vs_pair'].mean():.1f} "
              f"(min {k['gene_profile_hamming_vs_pair'].min()}, "
              f"max {k['gene_profile_hamming_vs_pair'].max()})")
    print(f"Hamming between random distinct {args.prefer}-derived isolates: "
          f"mean {np.mean(ref):.1f}")

    # The two pipelines (reads with -1t1, assemblies without) call a known set
    # of genes differently; on the remaining genes duplicates should be nearly
    # identical, whereas distinct isolates should not.
    if args.gene_prevalence.exists() and not report.empty:
        gp = pd.read_csv(args.gene_prevalence)
        neutral = [g for g in gene_cols if g not in set(gp.loc[gp.p_fdr < 0.05, "gene"])]
        pair_ids = report.groupby("strain")["sample_id"].apply(list)
        within = [int((X.loc[i[0], neutral] != X.loc[i[1], neutral]).sum())
                  for i in pair_ids if len(i) == 2]
        ref_n = [int((reads.iloc[i][neutral] != reads.iloc[j][neutral]).sum())
                 for i, j in rng.integers(0, len(reads), (300, 2)) if i != j]
        print(f"On {len(neutral)} pipeline-neutral genes: within-pair Hamming "
              f"mean {np.mean(within):.1f} vs {np.mean(ref_n):.1f} between distinct isolates")
    print(f"\nWrote {args.out}\n      {args.report}")


if __name__ == "__main__":
    main()
