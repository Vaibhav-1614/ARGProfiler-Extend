# ARGProfiler-Extend

Code, intermediate data, and results for the manuscript *Integrating Metagenomic
Resistome Profiling and Machine Learning for Antimicrobial Resistance Surveillance in
Beef Cattle* (Puthiyedth N., Sharma V.; under review).

ARGProfiler-Extend takes the KMA/PanRes output of [ARGProfiler](https://github.com/genomicepidemiology/ARGprofiler)
and turns it into design-aware feature matrices and labels, then evaluates classifiers
with leakage-safe cross-validation. Two public cattle cohorts are analysed:

* **Metagenomes** - BioProject PRJNA309291: 60 fecal metagenomes from 30 feedlot steers
  sampled on day 1 and day 11 (Doster et al., 2018). One pen received tulathromycin and
  one did not, so group and pen cannot be separated.
* **Isolates** - BioProject PRJNA266657: cattle *E. coli* with laboratory MICs from
  BV-BRC; 122 records that collapse to 76 unique strains.

Every number, table, and figure in the manuscript can be regenerated from the files
here with the commands below.

| What | Where |
|---|---|
| Metagenome branch | `pipelines/metagenome_PRJNA309291/` |
| Isolate branch | scripts in this folder, data in `cattle_ecoli_ast/`, `E coli/`, `kma_assemblies/`, results in `output/` |
| Analyses added in revision | `revision_analyses.py`, results in `output/revision/` |
| Figures (300 dpi) | `frontiers_manuscript/figures/` (`*_R1.png` are the revised versions) |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

Tested with Python 3.11.9 on Windows 11. All analyses run on a laptop;
only the KMA alignment step (not needed to reproduce, see below) requires a server.

## What is and is not included

The pipeline starts from KMA/PanRes alignment output. Raw reads and assemblies are
public and are **not** included (about 1 GB):

* `pipelines/metagenome_PRJNA309291/kma_panres/` - `.res` and `.mapstat` for the
  60 metagenomes (plus the excluded technical replicate), produced with ARGProfiler.
* `E coli/<SRR>/` - `.res` and `.mapstat` for the 75 read-derived isolates
  (KMA flags `-ipe R1 R2 -i singleton -ef -1t1 -nf -vcf -sam -matrix -t 2`).
* `kma_assemblies/cattle_ecoli/<genome_id>/` - `.res` and `.mapstat` for the 47
  assembly-only BV-BRC records (`run_kma_assemblies.sh`: `kma -i <assembly>.fna -ef -nf`).

Only these two KMA file types are read by the pipeline; BAM/VCF/matrix files were
omitted to keep the repository small. To regenerate them from raw data, use
`download_cattle_ecoli_sra.py`, `download_bvbrc_assemblies.py`, ARGProfiler, and
`run_kma_assemblies.sh` with PanRes v1.0.1 (doi:10.5281/zenodo.10091602).

## Reproducing the results

Run all commands from this folder. Each step overwrites its outputs in place, so
`git diff` afterwards shows whether anything changed.

### Branch A: longitudinal metagenomes

```bash
# 1) KMA .res/.mapstat -> per-sample gene summaries (95% template coverage)
python build_bridge_features.py --res_glob "pipelines/metagenome_PRJNA309291/kma_panres/*/*/*.res" \
    --out_dir pipelines/metagenome_PRJNA309291/output/gene_summaries \
    --annotations panres_annotations.tsv --min_coverage 95 --force

# 2) labels and feature matrices (these scripts resolve paths relative to their folder)
cd pipelines/metagenome_PRJNA309291
python build_metadata_labels.py --sra_table "SraRunTable(metadata).csv"
python build_class_features.py
python build_gene_matrix.py
python engineered_features.py
python build_delta_features.py
python combine_feature_matrices.py
cd ../..

# 3) evaluation of all five labeling schemes: 5-fold x 20 repeats, in-fold
#    preprocessing, 1,000-permutation test, 95% intervals
python evaluate_corrected.py
#    -> pipelines/metagenome_PRJNA309291/output/corrected_eval/metrics_best.csv
```

### Branch B: phenotyped *E. coli* isolates

```bash
# 1) laboratory AST labels from BV-BRC (needs internet; outputs are already in cattle_ecoli_ast/)
python build_cattle_ecoli_ast_labels.py

# 2) KMA output -> 122-record x 434-gene presence/absence matrix
python prepare_isolate_dataset.py --assembly_res_dir kma_assemblies/cattle_ecoli --force

# 3) duplicate-record audit: 122 records -> 76 unique strains
python deduplicate_isolates.py
#    -> output/isolate_duplicates.csv, output/isolate_gene_presence_dedup.tsv

# 4) evaluation on the deduplicated 76-isolate cohort (5-fold x 10 repeats)
python analyze_isolate_results.py --matrix output/isolate_gene_presence_dedup.tsv \
    --provenance output/isolate_gene_presence_dedup_provenance.csv \
    --out output/isolate_eval_dedup --mode single

# 5) evaluation and batch-effect diagnostics on the 122-record matrix (with duplicates)
python analyze_isolate_results.py

# 6) feature importances of the best model per antimicrobial
for ab in amoxicillin_clavulanic_acid ceftriaxone cefoxitin ceftiofur chloramphenicol ampicillin nalidixic_acid; do
  python runner.py --feature_matrix output/isolate_gene_presence_dedup.tsv \
      --labels cattle_ecoli_ast/labels_$ab.csv --out output/isolate_ml_dedup/$ab --folds 5 --repeats 10
done
```

### Analyses added in revision

```bash
python revision_analyses.py                  # all blocks; about 30-60 min on a laptop
python revision_analyses.py --only M1 I5     # selected blocks
```

| Block | Question | Output in `output/revision/` |
|---|---|---|
| M1 | Sequencing depth per run and time point; ARG fragments per million fragments | `M1_depth_per_run.csv`, `M1_depth_summary.csv`, `M1_depth_tests.csv` |
| M2 | Identity, depth, and KMA *p* value of the hits kept by the 95% coverage filter | `M2_hit_quality.csv` |
| M3 | All-run, day-1, day-11, and paired models with the same classifier and the same held-out animals; animal-level permutation test | `M3_scheme_folds.csv`, `M3_scheme_summary.csv`, `M3_scheme_differences.csv` |
| M4 | Nested cross-validation (classifier chosen inside training folds), metagenomes | `M4_metagenome_nested_cv.csv` |
| M5 | Models that use sequencing depth or ARG richness only | `M5_depth_only_models.csv` |
| I1 | Intermediate MICs per antimicrobial and their effect on the results | `I1_intermediate_counts.csv`, `I1_intermediate_sensitivity.csv` |
| I2 | Nested cross-validation, isolates | `I2_isolate_nested_cv.csv`, `I2_nested_folds_<drug>.csv` |
| I3 | All 122 records split by record versus by strain, one weight per test strain | `I3_record_vs_strain_split.csv`, `I3_record_split_by_twin_status.csv`, `I3_record_vs_strain_difference.csv` |
| I4 | Cross-source transfer with no strain shared between training and test | `I4_cross_source_strain_disjoint.csv` |
| I5 | *bla*CMY templates, coverage, and carriage among true positives | `I5_cmy_*.csv` |

### Figures

```bash
python build_frontiers_figures.py            # -> frontiers_manuscript/figures/figure1-7.png
python build_revision_figures.py             # -> figure1_R1, 2_R1, 3_R1, 4_R1, 6_R1, 7_R1
```

## Notes

* The animal-identifier leakage value (0.967 accuracy) is the result of an earlier
  version of this work in which the identifier was inadvertently included as a
  feature; it is entered as a constant in `build_frontiers_figures.py`.
* Intermediate MICs are excluded from the labels of the antimicrobial concerned
  (`I1_intermediate_counts.csv` gives the counts).
* `build_cattle_ecoli_ast_labels.py` interprets the censored streptomycin value
  `<=32` as resistant. Streptomycin is not modelled or reported anywhere, so no
  result depends on it, but do not use that label file as is.

## Data sources

* Metagenomes: NCBI BioProject PRJNA309291 (Doster et al., 2018, *Front. Microbiol.* 9:1715,
  doi:10.3389/fmicb.2018.01715).
* Isolates: NCBI BioProject PRJNA266657 (Tyson et al., 2015, *J Antimicrob Chemother*);
  laboratory MICs from BV-BRC (https://www.bv-brc.org).
* Resistance genes: PanRes v1.0.1 (doi:10.5281/zenodo.10091602); `panres_annotations.tsv`
  is the annotation table distributed with PanRes.
