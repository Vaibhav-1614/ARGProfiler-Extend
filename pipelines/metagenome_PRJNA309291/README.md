# Metagenome pipeline — PRJNA309291 (gut metagenome, paired pre/post)

This is the **previous** dataset: shotgun gut metagenomes (SRR3181xxx), analyzed
with a paired **delta-feature** design (post − pre). It has been separated from
the current isolate work so the two datasets don't collide.

## What lives here
- `kma_panres/` — KMA/PanRes `.res` + `.mapstat` outputs (paired_end/ + single_end/)
- `SraRunTable(metadata).csv` — run metadata for this BioProject
- `labels.csv` — sample labels for this dataset
- `output/` — all feature matrices and ML results for this dataset
  (gene_summaries, arg_class_features*, *_delta*, ml_results*)
- Metagenome-specific scripts:
  `build_metadata_labels.py`, `build_class_features.py`, `build_gene_matrix.py`,
  `build_delta_features.py`, `combine_feature_matrices.py`, `engineered_features.py`

## Shared tools (kept at the repo root)
- `build_bridge_features.py` — parse `.res` (+ `.mapstat`) → per-sample `gene_summary.tsv`
- `runner.py` — ML training / cross-validation
- `panres_annotations.tsv` — PanRes gene→class annotations
- `requirements.txt`

## How to run (from the repo root)
Paths are relative to the repo root; `<PIPE>` = `pipelines/metagenome_PRJNA309291`.

```powershell
# 1) .res -> gene_summary.tsv (shared bridge; point it at this pipeline's data)
python build_bridge_features.py `
  --res_glob "<PIPE>/kma_panres/*/*/*.res" `
  --out_dir  "<PIPE>/output/gene_summaries" `
  --annotations panres_annotations.tsv `
  --min_coverage 95 --force

# 2) metadata + labels (run from inside the pipeline folder so <root> resolves here)
cd <PIPE>
python build_metadata_labels.py --sra_table "SraRunTable(metadata).csv"

# 3) feature matrices (class-level + gene-level relative abundance)
python build_class_features.py
python build_gene_matrix.py
python engineered_features.py

# 4) paired delta features (post - pre) and combine
python build_delta_features.py
python combine_feature_matrices.py

# 5) ML (shared runner lives at the repo root)
cd ..\..
python runner.py `
  --feature_matrix "<PIPE>/output/combined_features_delta.tsv" `
  --labels "<PIPE>/output/labels_delta.csv" `
  --out "<PIPE>/output/ml_results_combined_delta" `
  --folds 5 --repeats 10
```

> Note: the metagenome scripts resolve their `<root>` as *their own folder*, so
> run them from inside `<PIPE>`. The shared `build_bridge_features.py` and
> `runner.py` stay at the repo root and take explicit paths via flags.
