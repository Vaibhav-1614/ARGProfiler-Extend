#!/usr/bin/env python3
"""Build reproducible sample-to-phenotype AST label tables for cattle E. coli.

Source: BV-BRC (PATRIC) `genome` + `genome_amr` cores, restricted to
laboratory-method MIC measurements (NOT computational predictions, which would
leak the label). Each MIC is interpreted to Resistant/Susceptible using CLSI
M100 / NARMS breakpoints for Enterobacterales.

Outputs (in cattle_ecoli_ast/):
  - genomes.csv                         genome metadata + assembly URL
  - ast_long.csv                        genome x antibiotic: MIC + interpretation
  - phenotype_matrix.csv                wide genome x drug R/S matrix
  - balance.csv                         per-antibiotic R/S/I counts
  - labels_<antibiotic>.csv             sample_id,target for usable drugs
  - samplesheet.csv                     genome_id, assembly_url, sra_accession...

Why MIC->breakpoint (not the categorical field): for cattle E. coli the BV-BRC
categorical `resistant_phenotype` is overwhelmingly 'Computational Method'
(genotype-predicted); using it as an ML label against genomic features is
circular. Laboratory MICs are independent measurements, so deriving R/S from
them with published breakpoints yields honest labels.

Reproducible: single command; pulls live data and applies a fixed breakpoint
table defined below.
"""

from __future__ import annotations

import io
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "cattle_ecoli_ast"
API = "https://www.bv-brc.org/api"
SPECIES, HOST = "Escherichia coli", "Cattle"
BATCH = 40
MIN_PER_CLASS = 15  # minimum isolates in the minority class to emit a label file

# CLSI M100 / NARMS MIC breakpoints for Enterobacterales (mg/L).
# Susceptible if MIC <= s_max; Resistant if MIC >= r_min; else Intermediate.
BREAKPOINTS: dict[str, dict[str, float]] = {
    "ampicillin": {"s_max": 8, "r_min": 32},
    "amoxicillin/clavulanic acid": {"s_max": 8, "r_min": 32},
    "cefoxitin": {"s_max": 8, "r_min": 32},
    "ceftriaxone": {"s_max": 1, "r_min": 4},
    "cefotaxime": {"s_max": 1, "r_min": 4},
    "ceftazidime": {"s_max": 4, "r_min": 16},
    "ceftiofur": {"s_max": 2, "r_min": 8},          # NARMS/CLSI VET
    "ciprofloxacin": {"s_max": 0.25, "r_min": 1},   # current CLSI Enterobacterales
    "nalidixic acid": {"s_max": 16, "r_min": 32},
    "gentamicin": {"s_max": 4, "r_min": 16},
    "kanamycin": {"s_max": 16, "r_min": 64},
    "streptomycin": {"s_max": 16, "r_min": 32},     # NARMS
    "tetracycline": {"s_max": 4, "r_min": 16},
    "chloramphenicol": {"s_max": 8, "r_min": 32},
    "trimethoprim/sulfamethoxazole": {"s_max": 2, "r_min": 4},
    "sulfisoxazole": {"s_max": 256, "r_min": 512},  # NARMS
    "azithromycin": {"s_max": 16, "r_min": 32},     # NARMS
    "imipenem": {"s_max": 1, "r_min": 4},
    "meropenem": {"s_max": 1, "r_min": 4},
    "colistin": {"s_max": 2, "r_min": 4},           # EUCAST
}


def bvbrc_get(core: str, rql: str) -> pd.DataFrame:
    req = urllib.request.Request(f"{API}/{core}/?{rql}", headers={"Accept": "text/tsv"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                text = resp.read().decode("utf-8", "replace")
            return pd.read_csv(io.StringIO(text), sep="\t", dtype=str).fillna("") if text.strip() else pd.DataFrame()
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    return pd.DataFrame()


def fetch_genomes() -> pd.DataFrame:
    fields = ["genome_id", "genome_name", "strain", "host_common_name", "isolation_source",
              "isolation_country", "geographic_group", "collection_year", "genome_status",
              "genome_quality", "sra_accession", "biosample_accession"]
    q = (f"and(eq(species,%22{SPECIES.replace(' ', '%20')}%22),"
         f"eq(host_common_name,%22{HOST}%22))&select({','.join(fields)})&limit(5000)")
    return bvbrc_get("genome", q)


def fetch_lab_mic(genome_ids: list[str]) -> pd.DataFrame:
    fields = ["genome_id", "antibiotic", "measurement", "measurement_value",
              "measurement_unit", "testing_standard", "evidence"]
    frames = []
    for i in range(0, len(genome_ids), BATCH):
        ids = ",".join(f"%22{g}%22" for g in genome_ids[i:i + BATCH])
        q = (f"and(in(genome_id,({ids})),eq(evidence,%22Laboratory%20Method%22))"
             f"&select({','.join(fields)})&limit(25000)")
        part = bvbrc_get("genome_amr", q)
        if not part.empty:
            frames.append(part)
        time.sleep(0.3)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def parse_mic(measurement: str, value: str) -> tuple[float, str] | None:
    raw = (measurement or "").strip() or (value or "").strip()
    m = re.match(r"^\s*(<=|>=|<|>|=)?\s*([0-9]*\.?[0-9]+)\s*$", raw)
    if not m:
        return None
    sign = m.group(1) or "="
    return float(m.group(2)), sign


def interpret(antibiotic: str, mic: float, sign: str) -> str:
    bp = BREAKPOINTS.get(antibiotic)
    if not bp:
        return ""
    s_max, r_min = bp["s_max"], bp["r_min"]
    # Censored values from dilution panels map cleanly to the extremes.
    if sign in ("<=", "<"):
        return "Susceptible" if mic <= s_max else ("Resistant" if mic >= r_min else "Intermediate")
    if sign in (">=", ">"):
        return "Resistant" if mic >= s_max else "Intermediate"
    if mic <= s_max:
        return "Susceptible"
    if mic >= r_min:
        return "Resistant"
    return "Intermediate"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    genomes = fetch_genomes()
    if genomes.empty:
        raise SystemExit("No cattle E. coli genomes returned.")
    genomes["assembly_url"] = (
        "ftp://ftp.bvbrc.org/genomes/" + genomes["genome_id"] + "/" + genomes["genome_id"] + ".fna"
    )
    genomes.to_csv(OUT / "genomes.csv", index=False)
    print(f"Cattle E. coli genomes: {len(genomes)}")

    mic = fetch_lab_mic(genomes["genome_id"].tolist())
    if mic.empty:
        raise SystemExit("No laboratory MIC rows returned.")
    print(f"Laboratory MIC rows: {len(mic)} across {mic['genome_id'].nunique()} genomes")

    mic["antibiotic"] = mic["antibiotic"].str.strip().str.lower()
    rows = []
    for _, r in mic.iterrows():
        parsed = parse_mic(r["measurement"], r["measurement_value"])
        if parsed is None:
            continue
        val, sign = parsed
        rows.append({
            "genome_id": r["genome_id"],
            "antibiotic": r["antibiotic"],
            "mic_sign": sign,
            "mic_value": val,
            "unit": r["measurement_unit"],
            "testing_standard": r["testing_standard"],
            "phenotype": interpret(r["antibiotic"], val, sign),
        })
    ast = pd.DataFrame(rows)
    ast = ast[ast["phenotype"] != ""]  # drop drugs without breakpoints
    ast.to_csv(OUT / "ast_long.csv", index=False)

    # Wide R/S matrix (binary only).
    binary = ast[ast["phenotype"].isin(["Resistant", "Susceptible"])]
    matrix = binary.pivot_table(index="genome_id", columns="antibiotic",
                                values="phenotype", aggfunc="first")
    matrix.to_csv(OUT / "phenotype_matrix.csv")

    # Balance per antibiotic.
    bal = (ast.groupby(["antibiotic", "phenotype"])["genome_id"].nunique()
              .unstack(fill_value=0))
    for c in ("Resistant", "Susceptible", "Intermediate"):
        if c not in bal.columns:
            bal[c] = 0
    bal["minority_RS"] = bal[["Resistant", "Susceptible"]].min(axis=1)
    bal = bal.sort_values("minority_RS", ascending=False)
    bal.to_csv(OUT / "balance.csv")
    print("\n=== Per-antibiotic phenotype balance ===")
    print(bal[["Resistant", "Susceptible", "Intermediate", "minority_RS"]].to_string())

    # Sample sheet for the pipeline.
    samplesheet = genomes[["genome_id", "assembly_url", "sra_accession",
                           "biosample_accession", "collection_year",
                           "isolation_country", "isolation_source", "genome_quality"]]
    samplesheet.to_csv(OUT / "samplesheet.csv", index=False)

    # Emit label files for usable drugs.
    usable = bal[bal["minority_RS"] >= MIN_PER_CLASS].index.tolist()
    print(f"\nUsable targets (>= {MIN_PER_CLASS}/class): {usable}")
    for ab in usable:
        sub = binary[binary["antibiotic"] == ab].drop_duplicates("genome_id")
        labels = (sub[["genome_id", "phenotype"]]
                  .rename(columns={"genome_id": "sample_id", "phenotype": "target"})
                  .sort_values("sample_id"))
        safe = re.sub(r"[^A-Za-z0-9]+", "_", ab).strip("_")
        labels.to_csv(OUT / f"labels_{safe}.csv", index=False)
        print(f"  labels_{safe}.csv -> {labels['target'].value_counts().to_dict()}")

    print(f"\nDone. Outputs in: {OUT}")


if __name__ == "__main__":
    main()
