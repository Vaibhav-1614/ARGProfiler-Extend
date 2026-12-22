#!/usr/bin/env python3
"""Corrected evaluation for the ARGProfiler-Extend paper (reviewer response).

Fixes three issues raised in review:
  (1) Preprocessing leakage: zero-variance filtering + standardization are now
      fitted INSIDE each CV fold via an sklearn Pipeline, so no held-out
      information is used.
  (2) Uneven CV protocol: every labelling/feature scheme uses ONE common
      protocol (RepeatedStratifiedKFold, 5 folds x 20 repeats, fixed seed).
  (3) Uncertainty: reports ROC-AUC, 95% descriptive CIs (percentiles of fold
      scores), and a label-permutation test (p-value) for each scheme's best
      model, so readers can judge separation from chance.

Outputs -> pipelines/metagenome_PRJNA309291/output/corrected_eval/
  metrics_all_models.csv   every model x scheme with acc/macro-F1/AUC (mean, sd, CI)
  metrics_best.csv         best model per scheme + permutation p-value
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_validate, permutation_test_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
OUTBASE = ROOT / "pipelines" / "metagenome_PRJNA309291" / "output"
OUT = OUTBASE / "corrected_eval"
SEED, FOLDS, REPEATS = 42, 5, 20
N_PERM = 1000

SCHEMES = [
    ("Flat labels + engineered", "arg_class_features_engineered.tsv", "labels_all_samples.csv"),
    ("Post-only + engineered", "arg_class_features_engineered.tsv", "labels_post_only.csv"),
    ("Delta + class-level", "arg_class_features_delta.tsv", "labels_delta.csv"),
    ("Delta + gene-level", "gene_features_delta.tsv", "labels_delta.csv"),
    ("Combined class+gene delta", "combined_features_delta.tsv", "labels_delta.csv"),
]
ID_COLS = {"sample_id", "animal_id"}


def load_scheme(feat_file: str, label_file: str):
    feats = pd.read_csv(OUTBASE / feat_file, sep="\t")
    labels = pd.read_csv(OUTBASE / label_file)
    feats = feats.set_index("sample_id")
    labels = labels.set_index("sample_id")["target"]
    common = feats.index.intersection(labels.index)
    feats = feats.loc[common]
    drop = [c for c in feats.columns if c in ID_COLS]
    feats = feats.drop(columns=drop, errors="ignore")
    x = feats.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = LabelEncoder().fit_transform(labels.loc[common].values)
    return x, y, len(common)


def make_pipe(model):
    # Fold-internal: variance filter + scaling refit on each training split.
    return Pipeline([
        ("var", VarianceThreshold(threshold=0.0)),
        ("scale", StandardScaler()),
        ("clf", model),
    ])


def models():
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    return {
        "Logistic regression": LogisticRegression(max_iter=2000, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                                 subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                                 random_state=SEED, n_jobs=1,
                                 objective="binary:logistic", eval_metric="logloss"),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, subsample=0.9,
                                   colsample_bytree=0.9, random_state=SEED, n_jobs=1,
                                   verbosity=-1, objective="binary"),
    }


def ci95(scores):
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cv = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED)
    scoring = {"accuracy": "accuracy",
               "macro_f1": make_scorer(f1_score, average="macro"),
               "roc_auc": "roc_auc"}

    all_rows, best_rows = [], []
    for name, ff, lf in SCHEMES:
        x, y, n = load_scheme(ff, lf)
        print(f"\n=== {name} | n={n}, features={x.shape[1]} ===")
        scheme_scores = {}
        for mname, model in models().items():
            s = cross_validate(make_pipe(model), x, y, cv=cv, scoring=scoring,
                               n_jobs=-1, error_score="raise")
            acc, f1, auc = s["test_accuracy"], s["test_macro_f1"], s["test_roc_auc"]
            row = {
                "scheme": name, "n": n, "model": mname,
                "accuracy_mean": acc.mean(), "accuracy_sd": acc.std(),
                "acc_ci_lo": ci95(acc)[0], "acc_ci_hi": ci95(acc)[1],
                "macro_f1_mean": f1.mean(), "macro_f1_sd": f1.std(),
                "roc_auc_mean": auc.mean(), "roc_auc_sd": auc.std(),
                "auc_ci_lo": ci95(auc)[0], "auc_ci_hi": ci95(auc)[1],
            }
            all_rows.append(row)
            scheme_scores[mname] = row
            print(f"  {mname:20s} acc={acc.mean():.3f}+/-{acc.std():.3f}  "
                  f"F1={f1.mean():.3f}  AUC={auc.mean():.3f} "
                  f"[{ci95(auc)[0]:.2f},{ci95(auc)[1]:.2f}]")

        best = max(scheme_scores.values(), key=lambda r: r["macro_f1_mean"])
        # Permutation test on the best model (lighter CV for speed).
        perm_cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
        best_model = models()[best["model"]]
        obs, perm_scores, pval = permutation_test_score(
            make_pipe(best_model), x, y, scoring="accuracy", cv=perm_cv,
            n_permutations=N_PERM, random_state=SEED, n_jobs=-1)
        best_rows.append({
            "scheme": name, "n": n, "best_model": best["model"],
            "accuracy_mean": round(best["accuracy_mean"], 3),
            "accuracy_sd": round(best["accuracy_sd"], 3),
            "macro_f1_mean": round(best["macro_f1_mean"], 3),
            "roc_auc_mean": round(best["roc_auc_mean"], 3),
            "auc_ci95": f"[{best['auc_ci_lo']:.2f}, {best['auc_ci_hi']:.2f}]",
            "perm_observed_acc": round(float(obs), 3),
            "perm_null_mean_acc": round(float(perm_scores.mean()), 3),
            "perm_pvalue": round(float(pval), 4),
        })
        print(f"  -> BEST {best['model']}: permutation p={pval:.4f} "
              f"(observed {obs:.3f} vs null {perm_scores.mean():.3f})")

    pd.DataFrame(all_rows).to_csv(OUT / "metrics_all_models.csv", index=False)
    best_df = pd.DataFrame(best_rows)
    best_df.to_csv(OUT / "metrics_best.csv", index=False)
    print("\n================ CORRECTED TABLE 1 (best model per scheme) ================")
    print(best_df.to_string(index=False))
    print(f"\nWrote: {OUT}")


if __name__ == "__main__":
    main()
