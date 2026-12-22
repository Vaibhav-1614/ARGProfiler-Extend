#!/usr/bin/env python3
"""Bridge all cattle E. coli isolates (read- and assembly-derived) into one dataset.

Runs the whole pre-ML chain in one command:
  1. build_bridge_features.py on the read-derived .res files   -> gene summaries
  2. build_bridge_features.py on the assembly-derived .res files -> gene summaries
  3. build_isolate_gene_matrix.py merging both                 -> presence/absence matrix
  4. filters the AST label files to the samples actually present
  5. writes a readiness report (counts, per-source stats, label balance)

The assembly step is skipped with a clear notice if the assembly .res files do not
exist yet (they must be produced by run_kma_assemblies.sh on a machine with KMA),
so this script is safe to run at any stage.

Usage:
  # read-derived only (current state)
  python prepare_isolate_dataset.py

  # once assembly .res files exist
  python prepare_isolate_dataset.py --assembly_res_dir kma_assemblies/cattle_ecoli
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
AST_DIR = ROOT / "cattle_ecoli_ast"
MIN_PER_CLASS = 15


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bridge read- and assembly-derived isolates.")
    p.add_argument("--read_res_dir", type=Path, default=ROOT / "E coli",
                   help="Directory of read-derived per-sample .res folders.")
    p.add_argument("--assembly_res_dir", type=Path,
                   default=ROOT / "kma_assemblies" / "cattle_ecoli",
                   help="Directory of assembly-derived per-sample .res folders.")
    p.add_argument("--out_dir", type=Path, default=ROOT / "output",
                   help="Base output directory.")
    p.add_argument("--annotations", type=Path, default=ROOT / "panres_annotations.tsv")
    p.add_argument("--samplesheet", type=Path, default=AST_DIR / "samplesheet.csv")
    p.add_argument("--min_coverage", type=float, default=95.0)
    p.add_argument("--force", action="store_true",
                   help="Rebuild gene summaries even if they exist.")
    return p.parse_args()


def run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(str(c) for c in cmd)}")
    result = subprocess.run([sys.executable] + [str(c) for c in cmd], cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(f"Step failed with exit code {result.returncode}")


def count_res(res_dir: Path) -> int:
    if not res_dir.exists():
        return 0
    return len(list(res_dir.glob("*/*.res")))


def bridge(res_dir: Path, out_dir: Path, annotations: Path,
           min_coverage: float, force: bool) -> None:
    cmd = ["build_bridge_features.py",
           "--res_glob", f"{res_dir}/*/*.res",
           "--out_dir", out_dir,
           "--annotations", annotations,
           "--min_coverage", min_coverage]
    if force:
        cmd.append("--force")
    run(cmd)


def main() -> None:
    args = parse_args()
    read_summaries = args.out_dir / "isolate_gene_summaries"
    asm_summaries = args.out_dir / "assembly_gene_summaries"

    n_read = count_res(args.read_res_dir)
    n_asm = count_res(args.assembly_res_dir)
    print("=" * 64)
    print("Isolate dataset preparation")
    print(f"  read-derived .res files:     {n_read}  ({args.read_res_dir})")
    print(f"  assembly-derived .res files: {n_asm}  ({args.assembly_res_dir})")
    print("=" * 64)

    if n_read == 0 and n_asm == 0:
        raise SystemExit("No .res files found in either source.")

    sources = []
    if n_read:
        bridge(args.read_res_dir, read_summaries, args.annotations,
               args.min_coverage, args.force)
        sources.append(f"reads={read_summaries}")
    if n_asm:
        bridge(args.assembly_res_dir, asm_summaries, args.annotations,
               args.min_coverage, args.force)
        sources.append(f"assembly={asm_summaries}")
    else:
        print("\nNOTE: no assembly-derived .res files found. The 47 downloaded "
              "assemblies still need KMA genotyping:")
        print("  bash run_kma_assemblies.sh -d <panres_db_prefix>")
        print("Re-run this script afterwards to build the full dataset.")

    matrix_path = args.out_dir / "isolate_gene_presence_all.tsv"
    run(["build_isolate_gene_matrix.py",
         "--gene_summaries", *sources,
         "--samplesheet", args.samplesheet,
         "--id_from", "sra_accession", "--id_to", "genome_id",
         "--out", matrix_path])

    # ---- Filter labels to available samples and report readiness ----
    # sample_id must stay textual: genome_ids like '562.5420' lose their trailing
    # zero if pandas infers a float, which silently breaks the join to labels.
    matrix = pd.read_csv(matrix_path, sep="\t", dtype={"sample_id": str})
    available = set(matrix["sample_id"])
    labels_dir = args.out_dir / "isolate_labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for lf in sorted(AST_DIR.glob("labels_*.csv")):
        lab = pd.read_csv(lf, dtype=str)
        sub = lab[lab["sample_id"].isin(available)].copy()
        counts = sub["target"].value_counts().to_dict()
        r, s = counts.get("Resistant", 0), counts.get("Susceptible", 0)
        usable = min(r, s) >= MIN_PER_CLASS
        if usable:
            sub.to_csv(labels_dir / lf.name, index=False)
        rows.append({"antibiotic": lf.stem.replace("labels_", ""),
                     "n_labelled": len(sub), "Resistant": r, "Susceptible": s,
                     "minority_class": min(r, s), "usable": usable})

    report = pd.DataFrame(rows).sort_values("minority_class", ascending=False)
    report_path = args.out_dir / "isolate_dataset_readiness.csv"
    report.to_csv(report_path, index=False)

    prov = pd.read_csv(matrix_path.with_name(matrix_path.stem + "_provenance.csv"))
    n_genes = matrix.shape[1] - 1

    print("\n" + "=" * 64)
    print("DATASET READY")
    print(f"  samples: {matrix.shape[0]}   genes: {n_genes}")
    print(f"  matrix:  {matrix_path}")
    print(f"  labels:  {labels_dir} (targets with >= {MIN_PER_CLASS}/class)")
    print(f"  report:  {report_path}")
    print("\nSamples by source:")
    print(prov["source"].value_counts().to_string())
    print("\nLabel availability:")
    print(report.to_string(index=False))
    print("\nNext: run the ML pipeline on any usable target, e.g.")
    example = report[report["usable"]].head(1)
    if not example.empty:
        ab = example.iloc[0]["antibiotic"]
        print(f"  python runner.py --feature_matrix {matrix_path} "
              f"--labels {labels_dir / f'labels_{ab}.csv'} "
              f"--out {args.out_dir / 'isolate_ml_all' / ab} --folds 5 --repeats 10")


if __name__ == "__main__":
    main()
