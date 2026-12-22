#!/usr/bin/env python3
"""Additional analyses requested in peer review (revision 1).

Every block writes CSV files to output/revision/ and prints a short summary.

Metagenome branch (PRJNA309291; Doster et al., 2018)
  M1  Sequencing depth per time point / group and ARG burden expressed per
      million sequenced fragments.
  M2  Quality of the hits kept by the 95% template-coverage filter
      (template identity, query identity, depth, KMA p-value).
  M3  Like-for-like comparison of labelling schemes: the SAME classifier, the
      SAME gene-level features and the SAME held-out animals for the all-run,
      day-1-only, day-11-only and paired (day 11 - day 1) models. Both samples
      of an animal always stay in one fold.
  M4  Nested cross-validation: the classifier is chosen inside the training
      folds, so the reported score is independent of model selection.
  M5  Sequencing depth and the number of detected ARGs as the only features,
      and the paired model after regressing out the change in depth.

Isolate branch (PRJNA266657; Tyson et al., 2015)
  I1  Number of intermediate MICs per antimicrobial, and a sensitivity
      analysis in which they are grouped with susceptible.
  I2  Nested cross-validation on the 76 deduplicated strains.
  I3  Leakage test that holds records, classifier and source composition
      constant: all 122 records, split by record versus split by strain, with
      every test strain given equal weight.
  I4  Strain-disjoint cross-source transfer with the classifier chosen inside
      the training data.
  I5  Carriage of blaCMY templates among the resistant isolates that the
      beta-lactam models call correctly.

Usage
  python revision_analyses.py                 # everything
  python revision_analyses.py --only M3 I3    # selected blocks
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import warnings

# One BLAS/OpenMP thread per worker process; parallelism comes from joblib.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedGroupKFold,
                                     StratifiedKFold)

from analyze_isolate_results import make_pipeline

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
META = ROOT / "pipelines" / "metagenome_PRJNA309291"
MOUT = META / "output"
OUT = ROOT / "output" / "revision"
AST = ROOT / "cattle_ecoli_ast"
SEED = 42
MODELS = ["sklearn", "xgb", "lgbm"]
MODEL_LABEL = {"sklearn": "Logistic regression", "xgb": "XGBoost", "lgbm": "LightGBM"}
ISOLATE_DRUGS = ["amoxicillin_clavulanic_acid", "ceftriaxone", "cefoxitin", "ceftiofur",
                 "chloramphenicol", "ampicillin", "nalidixic_acid"]
BETA_LACTAMS = ["amoxicillin_clavulanic_acid", "ceftriaxone", "cefoxitin", "ceftiofur"]
RES_COLS = ["Template", "Score", "Expected", "Template_length", "Template_Identity",
            "Template_Coverage", "Query_Identity", "Query_Coverage", "Depth",
            "q_value", "p_value"]
N_JOBS = -1


# ------------------------------------------------------------------ helpers
def fit_predict(model, Xtr, ytr, Xte, seed=SEED):
    pipe = make_pipeline(model, seed, False, float(np.mean(ytr)))
    pipe.fit(Xtr, ytr)
    return pipe.predict_proba(Xte)[:, 1]


def scores(y, proba, w=None):
    """Binary metrics at the 0.5 threshold; class 1 is the positive class."""
    pred = (proba >= 0.5).astype(int)
    two = len(np.unique(y)) > 1
    return {
        "accuracy": accuracy_score(y, pred, sample_weight=w),
        "balanced_accuracy": balanced_accuracy_score(y, pred, sample_weight=w) if two else np.nan,
        "macro_f1": f1_score(y, pred, average="macro", sample_weight=w, zero_division=0),
        "sensitivity": recall_score(y, pred, pos_label=1, sample_weight=w, zero_division=0),
        "specificity": recall_score(y, pred, pos_label=0, sample_weight=w, zero_division=0),
        "roc_auc": roc_auc_score(y, proba, sample_weight=w) if two else np.nan,
    }


def summarise(df, by, metrics):
    """Mean, SD and 2.5-97.5 percentile of fold scores."""
    rows = []
    for key, g in df.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        row["n_folds"] = len(g)
        for m in metrics:
            v = g[m].dropna()
            row[f"{m}_mean"] = v.mean()
            row[f"{m}_sd"] = v.std(ddof=0)
            row[f"{m}_p2.5"] = np.percentile(v, 2.5) if len(v) else np.nan
            row[f"{m}_p97.5"] = np.percentile(v, 97.5) if len(v) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def select_model_inner(X, y, seed, groups=None, folds=5):
    """Choose a classifier by inner-CV macro-F1 (ties: accuracy) on training data only."""
    n_min = int(min(y.sum(), len(y) - y.sum()))
    k = max(2, min(folds, n_min))
    if groups is None:
        splits = list(StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y))
    else:
        splits = list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(X, y, groups))
    best, best_key = None, None
    for m in MODELS:
        f1s, accs = [], []
        for tr, te in splits:
            if len(np.unique(y[tr])) < 2:
                continue
            p = fit_predict(m, X[tr], y[tr], X[te], seed)
            s = scores(y[te], p)
            f1s.append(s["macro_f1"])
            accs.append(s["accuracy"])
        key = (np.mean(f1s), np.mean(accs))
        if best_key is None or key > best_key:
            best, best_key = m, key
    return best


def read_res(path):
    df = pd.read_csv(path, sep="\t", comment=None, header=0, dtype=str)
    df.columns = [c.lstrip("#").strip() for c in df.columns]
    for c in RES_COLS[1:]:
        df[c] = pd.to_numeric(df[c].str.strip(), errors="coerce")
    df["Template"] = df["Template"].str.strip()
    return df


def mapstat_total(path):
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("## fragmentCount"):
                return int(line.split("\t")[1])
            if not line.startswith("##"):
                break
    return np.nan


# ================================================================ METAGENOME
def meta_tables():
    md = pd.read_csv(MOUT / "metadata_samples.csv", dtype={"sample_id": str, "animal_id": str})
    md["day"] = md["timepoint"].map({"pre": "day1", "post": "day11"})
    return md


def m1_depth():
    md = meta_tables()
    sra = pd.read_csv(META / "SraRunTable(metadata).csv", dtype=str).set_index("Run")
    rows = []
    for _, r in md.iterrows():
        run = r["sample_id"]
        res = glob.glob(str(META / "kma_panres" / "*" / run / f"{run}.res"))[0]
        total = mapstat_total(res[:-4] + ".mapstat")
        gs = pd.read_csv(MOUT / "gene_summaries" / run / "gene_summary.tsv", sep="\t")
        rows.append({
            "run": run, "animal_id": r["animal_id"], "day": r["day"], "group": r["group"],
            "sra_bases_gb": float(sra.loc[run, "Bases"]) / 1e9,
            "fragments_total": total,
            "arg_fragments": float(gs["Read_Count"].sum()),
            "n_args": int(len(gs)),
        })
    d = pd.DataFrame(rows)
    d["arg_per_million"] = d["arg_fragments"] / d["fragments_total"] * 1e6
    d.to_csv(OUT / "M1_depth_per_run.csv", index=False)

    def med_iqr(s):
        return f"{s.median():.4g} ({s.quantile(.25):.4g}-{s.quantile(.75):.4g})"

    summ = []
    for (grp, day), g in d.groupby(["group", "day"]):
        summ.append({"group": grp, "day": day, "n": len(g),
                     **{c: med_iqr(g[c]) for c in ["fragments_total", "sra_bases_gb", "arg_fragments",
                                                   "arg_per_million", "n_args"]}})
    for day, g in d.groupby("day"):
        summ.append({"group": "all", "day": day, "n": len(g),
                     **{c: med_iqr(g[c]) for c in ["fragments_total", "sra_bases_gb", "arg_fragments",
                                                   "arg_per_million", "n_args"]}})
    pd.DataFrame(summ).to_csv(OUT / "M1_depth_summary.csv", index=False)

    wide = d.pivot(index="animal_id", columns="day")
    grp = d.drop_duplicates("animal_id").set_index("animal_id")["group"].reindex(wide.index)
    tests = []
    for var in ["fragments_total", "arg_fragments", "arg_per_million", "n_args"]:
        for who in ["all", "treatment", "control"]:
            w = wide[var] if who == "all" else wide[var][grp == who]
            diff = w["day11"] - w["day1"]
            stat, p = stats.wilcoxon(w["day11"], w["day1"])
            tests.append({"variable": var, "animals": who, "n": len(w),
                          "median_day1": w["day1"].median(), "median_day11": w["day11"].median(),
                          "median_ratio_day11_over_day1": (w["day11"] / w["day1"]).median(),
                          "n_increased": int((diff > 0).sum()), "wilcoxon_p": p})
    # Group difference in depth at each day, and in the change in depth.
    for day in ["day1", "day11"]:
        a = wide["fragments_total"][day][grp == "treatment"]
        b = wide["fragments_total"][day][grp == "control"]
        tests.append({"variable": f"fragments_total treatment vs control ({day})", "animals": "between groups",
                      "n": len(a) + len(b), "median_day1": a.median(), "median_day11": b.median(),
                      "wilcoxon_p": stats.mannwhitneyu(a, b).pvalue})
    rho, p = stats.spearmanr(d["fragments_total"], d["arg_fragments"])
    tests.append({"variable": "Spearman depth vs ARG fragments (60 runs)", "animals": "all", "n": len(d),
                  "median_ratio_day11_over_day1": rho, "wilcoxon_p": p})
    rho, p = stats.spearmanr(d["fragments_total"], d["n_args"])
    tests.append({"variable": "Spearman depth vs number of ARGs (60 runs)", "animals": "all", "n": len(d),
                  "median_ratio_day11_over_day1": rho, "wilcoxon_p": p})
    t = pd.DataFrame(tests)
    t.to_csv(OUT / "M1_depth_tests.csv", index=False)
    print("\n[M1] depth summary (median (IQR))")
    print(pd.DataFrame(summ).to_string(index=False))
    print(t.to_string(index=False))


def m2_hit_quality():
    rows = []
    sets = {
        "metagenomes (60 runs)": [glob.glob(str(META / "kma_panres" / "*" / r / f"{r}.res"))[0]
                                  for r in meta_tables()["sample_id"]],
        "isolates, reads": glob.glob(str(ROOT / "E coli" / "*" / "**" / "*.res"), recursive=True),
        "isolates, assemblies": glob.glob(str(ROOT / "kma_assemblies" / "cattle_ecoli" / "*" / "**" / "*.res"),
                                          recursive=True),
    }
    for name, files in sets.items():
        allhits = pd.concat([read_res(f) for f in files], ignore_index=True)
        kept = allhits[allhits["Template_Coverage"] >= 95]
        q = lambda s, p: float(np.percentile(s, p))
        rows.append({
            "dataset": name, "n_files": len(files), "hits_reported_by_kma": len(allhits),
            "hits_kept_cov95": len(kept),
            "template_identity_median": kept["Template_Identity"].median(),
            "template_identity_p5": q(kept["Template_Identity"], 5),
            "template_identity_min": kept["Template_Identity"].min(),
            "pct_kept_template_identity_ge90": 100 * (kept["Template_Identity"] >= 90).mean(),
            "pct_kept_template_identity_ge95": 100 * (kept["Template_Identity"] >= 95).mean(),
            "query_identity_median": kept["Query_Identity"].median(),
            "query_identity_p5": q(kept["Query_Identity"], 5),
            "query_identity_min": kept["Query_Identity"].min(),
            "pct_kept_query_identity_ge90": 100 * (kept["Query_Identity"] >= 90).mean(),
            "depth_median": kept["Depth"].median(), "depth_p5": q(kept["Depth"], 5),
            "depth_min": kept["Depth"].min(),
            "max_p_value": kept["p_value"].max(),
        })
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "M2_hit_quality.csv", index=False)
    print("\n[M2] quality of hits kept by the coverage filter")
    print(d.T.to_string())


def meta_design():
    """Per-animal matrices in the animal order used by the original delta model."""
    md = meta_tables()
    lab = pd.read_csv(MOUT / "labels_delta.csv")
    animals = lab["sample_id"].str.replace("animal_", "", regex=False).tolist()
    y = (lab["target"] == "treatment").astype(int).to_numpy()
    run = {d: md[md.day == d].set_index("animal_id")["sample_id"].reindex(animals) for d in ["day1", "day11"]}

    def per_day(file):
        f = pd.read_csv(MOUT / file, sep="\t", dtype={"sample_id": str}).set_index("sample_id")
        f = f.apply(pd.to_numeric, errors="coerce").fillna(0.0)
        return {d: f.loc[run[d].values].to_numpy(float) for d in ["day1", "day11"]}, list(f.columns)

    gene, gcols = per_day("gene_features_raw.tsv")
    cls, ccols = per_day("arg_class_features_engineered.tsv")
    # The paired matrix rebuilt here must equal the one used in the submitted paper.
    ref = pd.read_csv(MOUT / "gene_features_delta.tsv", sep="\t").set_index("sample_id")
    assert np.allclose(gene["day11"] - gene["day1"], ref.loc[lab["sample_id"], gcols].to_numpy(float))
    return animals, y, gene, cls


def meta_schemes(gene, cls):
    """Each scheme maps (train animals, test animals) -> Xtr, animal index of rows, Xte, ..."""
    def single(X):
        return lambda a: (X[a], a)

    def both(d):
        return lambda a: (np.vstack([d["day1"][a], d["day11"][a]]), np.concatenate([a, a]))

    return {
        "Gene-level | all runs (day 1 + day 11), 60 runs": both(gene),
        "Gene-level | day 1 only (before treatment)": single(gene["day1"]),
        "Gene-level | day 11 only": single(gene["day11"]),
        "Gene-level | paired change (day 11 - day 1)": single(gene["day11"] - gene["day1"]),
        "Gene-level | day 1 and day 11 side by side": single(np.hstack([gene["day1"], gene["day11"]])),
        "Class-level | all runs (day 1 + day 11), 60 runs": both(cls),
        "Class-level | day 1 only (before treatment)": single(cls["day1"]),
        "Class-level | day 11 only": single(cls["day11"]),
        "Class-level | paired change (day 11 - day 1)": single(cls["day11"] - cls["day1"]),
    }


def _meta_fold(build, y, tr, te, model):
    Xtr, atr = build(tr)
    Xte, ate = build(te)
    p = fit_predict(model, Xtr, y[atr], Xte)
    s = scores(y[ate], p)
    return {k: s[k] for k in ["accuracy", "macro_f1", "roc_auc"]}


def _meta_perm(build, y, n_animals, seeds):
    out = []
    for seed in seeds:
        yp = np.random.RandomState(seed).permutation(y)
        accs = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(n_animals), yp):
            accs.append(_meta_fold(build, yp, tr, te, "sklearn")["accuracy"])
        out.append(float(np.mean(accs)))
    return out


def m3_schemes(n_perm=1000):
    animals, y, gene, cls = meta_design()
    n = len(animals)
    # Identical to the splits of the submitted paired model (same order, labels and seed).
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=SEED).split(np.zeros(n), y))
    schemes = meta_schemes(gene, cls)
    fold_rows = []
    for sname, build in schemes.items():
        for model in MODELS:
            res = Parallel(n_jobs=N_JOBS)(delayed(_meta_fold)(build, y, tr, te, model) for tr, te in splits)
            for i, r in enumerate(res):
                fold_rows.append({"scheme": sname, "model": MODEL_LABEL[model], "split": i, **r})
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(OUT / "M3_scheme_folds.csv", index=False)
    summ = summarise(folds, ["scheme", "model"], ["accuracy", "macro_f1", "roc_auc"])

    # Label-permutation test (logistic regression, labels permuted between animals).
    perm_rows = []
    for sname, build in schemes.items():
        obs = np.mean([_meta_fold(build, y, tr, te, "sklearn")["accuracy"]
                       for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(n), y)])
        chunks = np.array_split(np.arange(n_perm), 32)
        null = np.concatenate(Parallel(n_jobs=N_JOBS)(delayed(_meta_perm)(build, y, n, c) for c in chunks))
        print(f"  [M3] permutation done: {sname}", flush=True)
        perm_rows.append({"scheme": sname, "model": "Logistic regression", "perm_observed_accuracy": obs,
                          "perm_null_mean": null.mean(),
                          "perm_p": (np.sum(null >= obs) + 1) / (n_perm + 1)})
    summ = summ.merge(pd.DataFrame(perm_rows), on=["scheme", "model"], how="left")
    summ.to_csv(OUT / "M3_scheme_summary.csv", index=False)

    # Fold-by-fold differences against the paired model (same held-out animals).
    lr = folds[folds.model == "Logistic regression"].pivot(index="split", columns="scheme")
    ref = "Gene-level | paired change (day 11 - day 1)"
    diff_rows = []
    for other in [s for s in schemes if s != ref]:
        for m in ["accuracy", "roc_auc"]:
            dlt = lr[m][ref] - lr[m][other]
            rep = dlt.groupby(dlt.index // 5).mean()          # one value per repeat
            diff_rows.append({"paired_minus": other, "metric": m, "mean_difference": dlt.mean(),
                              "sd_over_folds": dlt.std(ddof=0),
                              "repeats_paired_better_of_20": int((rep > 0).sum()),
                              "min_repeat_difference": rep.min(), "max_repeat_difference": rep.max()})
    diffs = pd.DataFrame(diff_rows)
    diffs.to_csv(OUT / "M3_scheme_differences.csv", index=False)
    cols = ["scheme", "model", "accuracy_mean", "accuracy_sd", "macro_f1_mean", "roc_auc_mean", "roc_auc_sd",
            "roc_auc_p2.5", "roc_auc_p97.5", "perm_observed_accuracy", "perm_p"]
    print("\n[M3] same classifier, same held-out animals")
    print(summ[cols].round(3).to_string(index=False))
    print(diffs.round(3).to_string(index=False))


def _meta_nested(X, y, tr, te, seed):
    m = select_model_inner(X[tr], y[tr], seed)
    p = fit_predict(m, X[tr], y[tr], X[te])
    s = scores(y[te], p)
    return {"selected": MODEL_LABEL[m], **{k: s[k] for k in ["accuracy", "macro_f1", "roc_auc"]}}


def m4_meta_nested():
    animals, y, gene, cls = meta_design()
    n = len(animals)
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=SEED).split(np.zeros(n), y))
    rows = []
    for sname, X in {"Gene-level | paired change (day 11 - day 1)": gene["day11"] - gene["day1"],
                     "Gene-level | day 11 only": gene["day11"],
                     "Gene-level | day 1 only (before treatment)": gene["day1"]}.items():
        res = Parallel(n_jobs=N_JOBS)(delayed(_meta_nested)(X, y, tr, te, SEED + i)
                                      for i, (tr, te) in enumerate(splits))
        d = pd.DataFrame(res)
        row = {"scheme": sname, "n_folds": len(d)}
        for m in ["accuracy", "macro_f1", "roc_auc"]:
            row[f"{m}_mean"], row[f"{m}_sd"] = d[m].mean(), d[m].std(ddof=0)
            row[f"{m}_p2.5"], row[f"{m}_p97.5"] = np.percentile(d[m], 2.5), np.percentile(d[m], 97.5)
        for m in MODEL_LABEL.values():
            row[f"selected_{m}"] = int((d.selected == m).sum())
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "M4_metagenome_nested_cv.csv", index=False)
    print("\n[M4] nested CV, metagenome")
    print(out.round(3).T.to_string())


def m5_depth_only():
    """Can sequencing depth or the number of detected ARGs alone separate the two groups?"""
    animals, y, gene, cls = meta_design()
    d = pd.read_csv(OUT / "M1_depth_per_run.csv", dtype={"animal_id": str})
    w = d.pivot(index="animal_id", columns="day").reindex(animals)
    lf1, lf11 = np.log(w["fragments_total"]["day1"]), np.log(w["fragments_total"]["day11"])
    feats = {
        "log depth, day 1": lf1.to_numpy()[:, None],
        "log depth, day 11": lf11.to_numpy()[:, None],
        "change in log depth": (lf11 - lf1).to_numpy()[:, None],
        "number of ARGs detected, day 1": w["n_args"]["day1"].to_numpy(float)[:, None],
        "number of ARGs detected, day 11": w["n_args"]["day11"].to_numpy(float)[:, None],
        "change in number of ARGs detected": (w["n_args"]["day11"] - w["n_args"]["day1"]).to_numpy(float)[:, None],
        "change in ARG fragments per million": (w["arg_per_million"]["day11"] - w["arg_per_million"]["day1"]).to_numpy(float)[:, None],
        "change in log depth + change in number of ARGs": np.column_stack([(lf11 - lf1), (w["n_args"]["day11"] - w["n_args"]["day1"])]).astype(float),
    }
    n = len(animals)
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=SEED).split(np.zeros(n), y))
    rows = []
    for name, X in feats.items():
        res = pd.DataFrame([scores(y[te], fit_predict("sklearn", X[tr], y[tr], X[te])) for tr, te in splits])
        u = stats.mannwhitneyu(X[y == 1, 0], X[y == 0, 0]).pvalue
        rows.append({"feature": name, "model": "Logistic regression",
                     "treated_median": float(np.median(X[y == 1, 0])), "control_median": float(np.median(X[y == 0, 0])),
                     "mann_whitney_p_first_feature": u,
                     "accuracy_mean": res["accuracy"].mean(), "accuracy_sd": res["accuracy"].std(ddof=0),
                     "roc_auc_mean": res["roc_auc"].mean(), "roc_auc_sd": res["roc_auc"].std(ddof=0)})
    # Is the paired gene-level signal still there after removing what depth explains?
    G = gene["day11"] - gene["day1"]
    dd = (lf11 - lf1).to_numpy()
    def resid_fold(tr, te):
        A = np.column_stack([np.ones(len(tr)), dd[tr]])
        beta = np.linalg.lstsq(A, G[tr], rcond=None)[0]
        Rtr = G[tr] - A @ beta
        Rte = G[te] - np.column_stack([np.ones(len(te)), dd[te]]) @ beta
        return scores(y[te], fit_predict("sklearn", Rtr, y[tr], Rte))
    res = pd.DataFrame([resid_fold(tr, te) for tr, te in splits])
    rows.append({"feature": "gene-level paired change, residual after regressing out change in log depth (fit in training folds)",
                 "model": "Logistic regression", "accuracy_mean": res["accuracy"].mean(),
                 "accuracy_sd": res["accuracy"].std(ddof=0), "roc_auc_mean": res["roc_auc"].mean(),
                 "roc_auc_sd": res["roc_auc"].std(ddof=0)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "M5_depth_only_models.csv", index=False)
    print("\n[M5] depth / detection count as the only features")
    print(out.round(3).to_string(index=False))


# ================================================================== ISOLATES
def iso_data():
    m = pd.read_csv(ROOT / "output" / "isolate_gene_presence_all.tsv", sep="\t",
                    dtype={"sample_id": str}).set_index("sample_id").sort_index()
    prov = pd.read_csv(ROOT / "output" / "isolate_gene_presence_all_provenance.csv",
                       dtype={"sample_id": str}).set_index("sample_id").reindex(m.index)
    g = pd.read_csv(AST / "genomes.csv", dtype=str).set_index("genome_id")
    strain = g["genome_name"].str.extract(r"(N\d+PS)")[0].reindex(m.index)
    assert strain.notna().all()
    dedup = pd.read_csv(ROOT / "output" / "isolate_gene_presence_dedup.tsv", sep="\t",
                        dtype={"sample_id": str}).set_index("sample_id").sort_index()
    return m, prov, strain, dedup


def iso_labels(drug, intermediate="exclude"):
    """R = 1, S = 0. Intermediate MICs are excluded (as in the submitted analysis) or set to S."""
    ast = pd.read_csv(AST / "ast_long.csv", dtype={"genome_id": str})
    name = {"amoxicillin_clavulanic_acid": "amoxicillin/clavulanic acid",
            "nalidixic_acid": "nalidixic acid"}.get(drug, drug)
    a = ast[ast.antibiotic == name].drop_duplicates("genome_id").set_index("genome_id")["phenotype"]
    if intermediate == "exclude":
        a = a[a.isin(["Resistant", "Susceptible"])]
    return (a == "Resistant").astype(int)


def i1_intermediate():
    m, prov, strain, dedup = iso_data()
    ast = pd.read_csv(AST / "ast_long.csv", dtype={"genome_id": str})
    a = ast[ast.genome_id.isin(dedup.index)]
    tab = a.groupby(["antibiotic", "phenotype"])["genome_id"].nunique().unstack(fill_value=0)
    for c in ["Resistant", "Intermediate", "Susceptible"]:
        if c not in tab:
            tab[c] = 0
    tab = tab[["Resistant", "Intermediate", "Susceptible"]]
    inter = (a[a.phenotype == "Intermediate"].groupby("antibiotic")["mic_value"]
             .apply(lambda s: ", ".join(f"{v:g}" for v in sorted(s))))
    tab["intermediate_MIC_values_mg_per_L"] = inter.reindex(tab.index).fillna("")
    tab.to_csv(OUT / "I1_intermediate_counts.csv")
    print("\n[I1] phenotype categories among the 76 strains")
    print(tab.to_string())

    # Sensitivity: group intermediate with susceptible (the four affected modelled drugs).
    rows = []
    for drug in BETA_LACTAMS:
        for mode in ["exclude", "susceptible"]:
            lab = iso_labels(drug, mode)
            ids = [i for i in dedup.index if i in lab.index]
            X, y = dedup.loc[ids].to_numpy(float), lab.reindex(ids).to_numpy()
            splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED).split(X, y))
            res = Parallel(n_jobs=N_JOBS)(delayed(lambda tr, te: scores(y[te], fit_predict("xgb", X[tr], y[tr], X[te])))(tr, te)
                                          for tr, te in splits)
            d = pd.DataFrame(res)
            rows.append({"antibiotic": drug, "intermediate": mode, "n": len(y), "resistant": int(y.sum()),
                         "model": "XGBoost", **{f"{k}_mean": d[k].mean() for k in d.columns}})
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "I1_intermediate_sensitivity.csv", index=False)
    print(s.round(3).to_string(index=False))


def _iso_nested(X, y, tr, te, seed):
    m = select_model_inner(X[tr], y[tr], seed)
    p = fit_predict(m, X[tr], y[tr], X[te])
    pred = (p >= 0.5).astype(int)
    return {"selected": MODEL_LABEL[m], **scores(y[te], p),
            "TP": int(((y[te] == 1) & (pred == 1)).sum()), "FN": int(((y[te] == 1) & (pred == 0)).sum()),
            "FP": int(((y[te] == 0) & (pred == 1)).sum()), "TN": int(((y[te] == 0) & (pred == 0)).sum())}


def i2_iso_nested():
    m, prov, strain, dedup = iso_data()
    rows = []
    for drug in ISOLATE_DRUGS:
        lab = iso_labels(drug)
        ids = [i for i in dedup.index if i in lab.index]
        X, y = dedup.loc[ids].to_numpy(float), lab.reindex(ids).to_numpy()
        splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED).split(X, y))
        res = Parallel(n_jobs=N_JOBS)(delayed(_iso_nested)(X, y, tr, te, SEED + i)
                                      for i, (tr, te) in enumerate(splits))
        d = pd.DataFrame(res)
        d.insert(0, "antibiotic", drug)
        d.to_csv(OUT / f"I2_nested_folds_{drug}.csv", index=False)
        row = {"antibiotic": drug, "n": len(y), "resistant": int(y.sum())}
        for k in ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "macro_f1", "roc_auc"]:
            row[f"{k}_mean"], row[f"{k}_sd"] = d[k].mean(), d[k].std(ddof=0)
        for k in ["TP", "FN", "FP", "TN"]:
            row[k] = d[k].sum() / 10
        for ml in MODEL_LABEL.values():
            row[f"selected_{ml}"] = int((d.selected == ml).sum())
        rows.append(row)
        print(f"  [I2] {drug}: BA {row['balanced_accuracy_mean']:.3f}  AUC {row['roc_auc_mean']:.3f}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "I2_isolate_nested_cv.csv", index=False)
    print("\n[I2] nested CV, 76 strains")
    print(out.round(3).to_string(index=False))


def _i3_fold(X, y, strain_codes, tr, te, model):
    p = fit_predict(model, X[tr], y[tr], X[te])
    # Equal weight per test strain: a strain with two records in the test fold counts once.
    cnt = pd.Series(strain_codes[te]).map(pd.Series(strain_codes[te]).value_counts()).to_numpy()
    w = 1.0 / cnt
    twin_in_train = np.isin(strain_codes[te], strain_codes[tr])
    out = {f"{k}": v for k, v in scores(y[te], p, w).items()}
    out["n_test_records"] = len(te)
    out["n_test_strains"] = len(np.unique(strain_codes[te]))
    out["pct_test_records_with_twin_in_training"] = 100 * twin_in_train.mean()
    pred = (p >= 0.5).astype(int)
    rec = pd.DataFrame({"correct": (pred == y[te]).astype(int), "twin_in_train": twin_in_train,
                        "y": y[te], "p": p})
    return out, rec


def i3_record_vs_strain(repeats=10):
    m, prov, strain, dedup = iso_data()
    rows, rec_rows = [], []
    for drug in ISOLATE_DRUGS:
        lab = iso_labels(drug)
        ids = [i for i in m.index if i in lab.index]
        X, y = m.loc[ids].to_numpy(float), lab.reindex(ids).to_numpy()
        sc = pd.factorize(strain.reindex(ids))[0]
        src = prov["source"].reindex(ids).to_numpy()
        plans = {"by record": [], "by strain": []}
        for r in range(repeats):
            plans["by record"] += list(StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(X, y))
            plans["by strain"] += list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED + r).split(X, y, sc))
        for split_name, splits in plans.items():
            for model in MODELS:
                res = Parallel(n_jobs=N_JOBS)(delayed(_i3_fold)(X, y, sc, tr, te, model) for tr, te in splits)
                d = pd.DataFrame([r[0] for r in res])
                row = {"antibiotic": drug, "split": split_name, "model": MODEL_LABEL[model],
                       "n_records": len(y), "n_strains": len(np.unique(sc)),
                       "n_reads": int((src == "reads").sum()), "n_assembly": int((src == "assembly").sum())}
                for k in ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "macro_f1", "roc_auc"]:
                    row[f"{k}_mean"], row[f"{k}_sd"] = d[k].mean(), d[k].std(ddof=0)
                row["pct_test_records_with_twin_in_training"] = d["pct_test_records_with_twin_in_training"].mean()
                rows.append(row)
                if split_name == "by record":
                    rec = pd.concat([r[1] for r in res])
                    for flag, g in rec.groupby("twin_in_train"):
                        rec_rows.append({"antibiotic": drug, "model": MODEL_LABEL[model],
                                         "test_record_has_twin_in_training": bool(flag),
                                         "n_predictions": len(g), "accuracy": g["correct"].mean(),
                                         "sensitivity": g.loc[g.y == 1, "correct"].mean(),
                                         "specificity": g.loc[g.y == 0, "correct"].mean()})
        print(f"  [I3] {drug} done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "I3_record_vs_strain_split.csv", index=False)
    pd.DataFrame(rec_rows).to_csv(OUT / "I3_record_split_by_twin_status.csv", index=False)
    piv = out.pivot_table(index=["antibiotic", "model"], columns="split",
                          values=["balanced_accuracy_mean", "roc_auc_mean", "accuracy_mean"])
    for k in ["balanced_accuracy_mean", "roc_auc_mean", "accuracy_mean"]:
        piv[(k, "difference")] = piv[(k, "by record")] - piv[(k, "by strain")]
    piv = piv.sort_index(axis=1)
    piv.to_csv(OUT / "I3_record_vs_strain_difference.csv")
    print("\n[I3] all 122 records, split by record vs by strain (strain-weighted test metrics)")
    print(piv.round(3).to_string())
    print(pd.DataFrame(rec_rows).round(3).to_string(index=False))


def _i4_fold(Xs, y, tr, te, seed):
    """Xs: {'reads': matrix, 'assembly': matrix} over the same paired strains (rows aligned)."""
    out = []
    for train_src in ["reads", "assembly"]:
        model = select_model_inner(Xs[train_src][tr], y[tr], seed)
        pipe = make_pipeline(model, SEED, False, float(np.mean(y[tr])))
        pipe.fit(Xs[train_src][tr], y[tr])
        for test_src in ["reads", "assembly"]:
            p = pipe.predict_proba(Xs[test_src][te])[:, 1]
            out.append(pd.DataFrame({"train": train_src, "test": test_src, "selected": MODEL_LABEL[model],
                                     "row": te, "y": y[te], "p": p}))
    return pd.concat(out)


def i4_cross_source(repeats=10):
    m, prov, strain, dedup = iso_data()
    src = prov["source"]
    paired = [s for s, g in strain.groupby(strain) if set(src.reindex(g.index)) == {"reads", "assembly"}]
    rid = {s: strain[(strain == s) & (src == "reads")].index[0] for s in paired}
    aid = {s: strain[(strain == s) & (src == "assembly")].index[0] for s in paired}
    rows = []
    for drug in ISOLATE_DRUGS:
        lab = iso_labels(drug)
        strains = [s for s in paired if rid[s] in lab.index and aid[s] in lab.index]
        y = np.array([lab[rid[s]] for s in strains])
        assert all(lab[rid[s]] == lab[aid[s]] for s in strains)
        Xs = {"reads": m.loc[[rid[s] for s in strains]].to_numpy(float),
              "assembly": m.loc[[aid[s] for s in strains]].to_numpy(float)}
        jobs = []
        for r in range(repeats):
            for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(Xs["reads"], y)):
                jobs.append((r, tr, te, SEED + 100 * r + f))
        res = Parallel(n_jobs=N_JOBS)(delayed(_i4_fold)(Xs, y, tr, te, sd) for _, tr, te, sd in jobs)
        for (r, *_), d in zip(jobs, res):
            d["repeat"] = r
        allp = pd.concat(res)
        for (tr_s, te_s), g in allp.groupby(["train", "test"], sort=False):
            per = [scores(h["y"].to_numpy(), h["p"].to_numpy()) for _, h in g.groupby("repeat")]
            d = pd.DataFrame(per)
            sel = g.drop_duplicates(["repeat", "row"])["selected"].value_counts(normalize=True)
            rows.append({"antibiotic": drug, "n_strains": len(y), "resistant": int(y.sum()),
                         "train_source": tr_s, "test_source": te_s,
                         **{f"{k}_mean": d[k].mean() for k in d.columns},
                         **{f"{k}_sd": d[k].std(ddof=0) for k in ["balanced_accuracy", "roc_auc"]},
                         "most_selected_model": sel.index[0], "most_selected_share": sel.iloc[0]})
        print(f"  [I4] {drug} done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "I4_cross_source_strain_disjoint.csv", index=False)
    print("\n[I4] strain-disjoint transfer on the paired strains (test strains never in training)")
    print(out[["antibiotic", "n_strains", "resistant", "train_source", "test_source", "balanced_accuracy_mean",
               "sensitivity_mean", "specificity_mean", "roc_auc_mean", "most_selected_model"]].round(3).to_string(index=False))


def cmy_templates():
    """PanRes templates whose source-database name identifies a CMY-type class C beta-lactamase."""
    names = {}
    with open(ROOT / "panres_annotations.tsv", "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3 and parts[1] == "fa_name":
                names.setdefault(parts[0], []).append(parts[2])
    names = {k: "|".join(v) for k, v in names.items()}
    cmy = {k: v for k, v in names.items() if re.search(r"cmy", v, re.I)}
    return cmy, names


def _oof(X, y, model, repeats=10):
    """Out-of-fold predictions under the protocol of the submitted Table 3."""
    rows = []
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=SEED)
    splits = list(cv.split(X, y))
    res = Parallel(n_jobs=N_JOBS)(delayed(fit_predict)(model, X[tr], y[tr], X[te]) for tr, te in splits)
    for i, ((tr, te), p) in enumerate(zip(splits, res)):
        rows.append(pd.DataFrame({"row": te, "repeat": i // 5, "y": y[te], "pred": (p >= 0.5).astype(int)}))
    return pd.concat(rows)


def i5_cmy_carriage():
    m, prov, strain, dedup = iso_data()
    cmy, names = cmy_templates()
    key = lambda c: c if c in names else c.replace("_v1.0.1", "")
    cmy_cols = [c for c in m.columns if key(c) in cmy]
    src = prov["source"]
    prev = pd.DataFrame({
        "template": cmy_cols,
        "annotation": [cmy[key(c)][:110] for c in cmy_cols],
        "reads_76_strain_cohort": [int(dedup.loc[src.reindex(dedup.index) == "reads", c].sum()) for c in cmy_cols],
        "reads_all_75": [int(m.loc[src == "reads", c].sum()) for c in cmy_cols],
        "assembly_all_47": [int(m.loc[src == "assembly", c].sum()) for c in cmy_cols],
    })
    prev.to_csv(OUT / "I5_cmy_template_prevalence.csv", index=False)
    print("\n[I5] CMY templates in the matrix (>=95% coverage)")
    print(prev.to_string(index=False))

    # Any CMY-annotated template reported by KMA at ANY coverage, per record.
    folder = prov["folder_name"]
    res_files = {Path(f).parent.name: f for f in
                 glob.glob(str(ROOT / "E coli" / "*" / "**" / "*.res"), recursive=True)
                 + glob.glob(str(ROOT / "kma_assemblies" / "cattle_ecoli" / "*" / "**" / "*.res"), recursive=True)}
    for f in list(res_files.values()):
        res_files.setdefault(Path(f).stem, f)
    any_rows = []
    for sid in m.index:
        f = res_files.get(str(folder[sid])) or res_files.get(sid)
        if f is None:
            any_rows.append({"sample_id": sid, "res_found": False})
            continue
        r = read_res(f)
        r = r[r["Template"].map(lambda t: key(t) in cmy)]
        best = r.sort_values("Template_Coverage", ascending=False).head(1)
        any_rows.append({"sample_id": sid, "res_found": True, "source": src[sid],
                         "n_cmy_templates_any_coverage": len(r),
                         "best_cmy_template": best["Template"].iloc[0] if len(best) else "",
                         "best_cmy_coverage": best["Template_Coverage"].iloc[0] if len(best) else np.nan,
                         "best_cmy_template_identity": best["Template_Identity"].iloc[0] if len(best) else np.nan,
                         "best_cmy_depth": best["Depth"].iloc[0] if len(best) else np.nan})
    anyc = pd.DataFrame(any_rows).set_index("sample_id")
    anyc.to_csv(OUT / "I5_cmy_any_coverage_per_record.csv")
    print("records with .res found:", int(anyc.res_found.sum()), "of", len(anyc))

    top = "pan_12468_v1.0.1"
    carr_top = dedup[top].astype(int)
    carr_any = (dedup[cmy_cols].sum(axis=1) > 0).astype(int)
    carr_relaxed = (anyc["n_cmy_templates_any_coverage"].reindex(dedup.index).fillna(0) > 0).astype(int)
    rows = []
    for drug in BETA_LACTAMS:
        lab = iso_labels(drug)
        ids = [i for i in dedup.index if i in lab.index]
        X, y = dedup.loc[ids].to_numpy(float), lab.reindex(ids).to_numpy()
        oof = _oof(X, y, "xgb")
        oof["id"] = np.array(ids)[oof["row"].to_numpy()]
        for cname, carr in [("top template pan_12468 (>=95% coverage)", carr_top),
                            ("any CMY template (>=95% coverage)", carr_any),
                            ("any CMY template reported by KMA (any coverage)", carr_relaxed)]:
            c = carr.reindex(ids).to_numpy()
            oof["carrier"] = carr.reindex(oof["id"]).to_numpy()
            R = oof[oof.y == 1]
            S = oof[oof.y == 0]
            tp = R[R.pred == 1]
            rows.append({
                "antibiotic": drug, "carriage_definition": cname,
                "resistant_strains": int(y.sum()), "resistant_carriers": int(((y == 1) & (c == 1)).sum()),
                "susceptible_strains": int((y == 0).sum()), "susceptible_carriers": int(((y == 0) & (c == 1)).sum()),
                "mean_TP_per_repeat": len(tp) / 10,
                "mean_TP_carriers": int(tp.carrier.sum()) / 10,
                "mean_TP_non_carriers": int((tp.carrier == 0).sum()) / 10,
                "sensitivity_in_carriers": R.loc[R.carrier == 1, "pred"].mean(),
                "sensitivity_in_non_carriers": R.loc[R.carrier == 0, "pred"].mean(),
                "false_positive_rate_in_carriers": S.loc[S.carrier == 1, "pred"].mean() if (S.carrier == 1).any() else np.nan,
                "false_positive_rate_in_non_carriers": S.loc[S.carrier == 0, "pred"].mean(),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "I5_cmy_carriage_true_positives.csv", index=False)
    print(out.round(3).T.to_string())

    # How CMY is called in the two records of the same strain (reads vs assembly).
    pair_rows = []
    for s, g in strain.groupby(strain):
        if len(g) != 2:
            continue
        r_id = [i for i in g.index if src[i] == "reads"][0]
        a_id = [i for i in g.index if src[i] == "assembly"][0]
        pair_rows.append({"strain": s,
                          "reads_templates": ";".join(c for c in cmy_cols if m.loc[r_id, c] == 1),
                          "assembly_templates": ";".join(c for c in cmy_cols if m.loc[a_id, c] == 1)})
    pr = pd.DataFrame(pair_rows)
    pr.to_csv(OUT / "I5_cmy_calls_in_paired_records.csv", index=False)
    print(pr.groupby(["reads_templates", "assembly_templates"]).size().to_string())


BLOCKS = {"M1": m1_depth, "M2": m2_hit_quality, "M3": m3_schemes, "M4": m4_meta_nested, "M5": m5_depth_only,
          "I1": i1_intermediate, "I2": i2_iso_nested, "I3": i3_record_vs_strain,
          "I4": i4_cross_source, "I5": i5_cmy_carriage}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=list(BLOCKS), choices=list(BLOCKS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 260, "display.max_columns", 60, "display.max_rows", 400,
                  "display.max_colwidth", 80)
    for b in args.only:
        print(f"\n{'=' * 20} {b} {'=' * 20}", flush=True)
        BLOCKS[b]()


if __name__ == "__main__":
    main()
