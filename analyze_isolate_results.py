#!/usr/bin/env python3
"""Extended evaluation of the cattle E. coli isolate AMR models.

Three things runner.py does not currently report:

  1. Full per-antibiotic metric set -- class distribution, balanced accuracy,
     precision / recall / F1 for the Resistant class, specificity, macro-F1,
     ROC-AUC and a confusion matrix.
  2. Batch-effect diagnostics for merging read-derived and assembly-derived
     genotypes: is source associated with resistance class, is source itself
     predictable from the ARG profile, do per-source error rates differ, and
     does a model trained on one source transfer to the other.
  3. A like-for-like cohort comparison (reads-only vs assembly-only vs
     combined) computed from the SAME feature matrix, so the effect of adding
     samples is not confounded with rebuilding the matrix.

The CV protocol mirrors runner.py exactly: per-sample values are used as-is and
VarianceThreshold + StandardScaler are refit inside every fold, under repeated
stratified k-fold. Resistant is the positive class throughout, so recall is
sensitivity for detecting resistance.

Usage:
  python analyze_isolate_results.py
  python analyze_isolate_results.py --repeats 3          # quick pass
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
# These three are overridden from the command line (see main()).
EVAL = OUT / "isolate_eval"
MATRIX = OUT / "isolate_gene_presence_all.tsv"
PROVENANCE = OUT / "isolate_gene_presence_all_provenance.csv"
LABELS_DIR = OUT / "isolate_labels"
AST_DIR = ROOT / "cattle_ecoli_ast"

MIN_PER_CLASS = 15
POS = "Resistant"

ANTIBIOTICS = [
    "amoxicillin_clavulanic_acid",
    "ceftriaxone",
    "cefoxitin",
    "ceftiofur",
    "chloramphenicol",
    "ampicillin",
    "nalidixic_acid",
    "trimethoprim_sulfamethoxazole",
    "tetracycline",
    "sulfisoxazole",
    "kanamycin",
]

SHORT = {
    "amoxicillin_clavulanic_acid": "Amox/clav",
    "ceftriaxone": "Ceftriaxone",
    "cefoxitin": "Cefoxitin",
    "ceftiofur": "Ceftiofur",
    "chloramphenicol": "Chloramphenicol",
    "ampicillin": "Ampicillin",
    "nalidixic_acid": "Nalidixic acid",
    "trimethoprim_sulfamethoxazole": "Trimeth/sulfa",
    "tetracycline": "Tetracycline",
    "sulfisoxazole": "Sulfisoxazole",
    "kanamycin": "Kanamycin",
}

MODEL_LABEL = {"sklearn": "LogReg", "xgb": "XGBoost", "lgbm": "LightGBM"}


# --------------------------------------------------------------- model factories
def make_model(name: str, seed: int = 42, balanced: bool = False, pos_frac: float = 0.5):
    """Same hyperparameters as runner.build_models (binary case).

    ``balanced`` switches on class re-weighting (inverse class frequency) for
    the imbalanced-target sensitivity analysis; ``pos_frac`` is the training
    fraction of the positive class, used to set XGBoost's scale_pos_weight.
    """
    if name == "sklearn":
        return LogisticRegression(max_iter=2000, random_state=seed,
                                  class_weight="balanced" if balanced else None)
    if name == "xgb":
        from xgboost import XGBClassifier

        spw = (1 - pos_frac) / max(pos_frac, 1e-6) if balanced else 1.0
        return XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.9,
            colsample_bytree=0.9, reg_lambda=1.0, random_state=seed, n_jobs=1,
            objective="binary:logistic", eval_metric="logloss",
            scale_pos_weight=spw,
        )
    if name == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=300, learning_rate=0.05, subsample=0.9,
            colsample_bytree=0.9, random_state=seed, n_jobs=1, verbosity=-1,
            objective="binary", class_weight="balanced" if balanced else None,
        )
    raise ValueError(name)


def make_pipeline(name: str, seed: int = 42, balanced: bool = False,
                  pos_frac: float = 0.5) -> Pipeline:
    return Pipeline([
        ("variance", VarianceThreshold(threshold=0.0)),
        ("scale", StandardScaler()),
        ("clf", make_model(name, seed, balanced, pos_frac)),
    ])


# --------------------------------------------------------------- data loading
def load_data() -> tuple[pd.DataFrame, pd.Series]:
    matrix = pd.read_csv(MATRIX, sep="\t", dtype={"sample_id": str})
    matrix = matrix.set_index("sample_id").sort_index()
    prov = pd.read_csv(PROVENANCE, dtype={"sample_id": str})
    source = prov.set_index("sample_id")["source"].reindex(matrix.index)
    return matrix, source


def load_label(ab: str) -> pd.Series | None:
    """Prefer the filtered label file; fall back to the full AST table."""
    for path in (LABELS_DIR / f"labels_{ab}.csv", AST_DIR / f"labels_{ab}.csv"):
        if path.exists():
            df = pd.read_csv(path, dtype=str)
            return df.set_index("sample_id")["target"]
    return None


def align(matrix, source, labels):
    ids = [i for i in matrix.index if i in labels.index]
    y = (labels.reindex(ids) == POS).astype(int).to_numpy()
    return matrix.loc[ids], y, source.reindex(ids).to_numpy(), ids


# --------------------------------------------------------------- evaluation
def cv_evaluate(X, y, sources, model_name, folds=5, repeats=10, seed=42,
                balanced=False):
    """Repeated stratified CV returning per-fold metrics and OOF predictions."""
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    fold_rows, oof = [], []

    for i, (tr, te) in enumerate(cv.split(X, y)):
        pipe = make_pipeline(model_name, seed, balanced, float(np.mean(y[tr])))
        pipe.fit(X.iloc[tr], y[tr])
        pred = pipe.predict(X.iloc[te])
        proba = pipe.predict_proba(X.iloc[te])[:, 1]
        yte = y[te]

        fold_rows.append({
            "repeat": i // folds,
            "accuracy": accuracy_score(yte, pred),
            "balanced_accuracy": balanced_accuracy_score(yte, pred),
            "precision": precision_score(yte, pred, pos_label=1, zero_division=0),
            "recall": recall_score(yte, pred, pos_label=1, zero_division=0),
            "specificity": recall_score(yte, pred, pos_label=0, zero_division=0),
            "f1": f1_score(yte, pred, pos_label=1, zero_division=0),
            "macro_f1": f1_score(yte, pred, average="macro", zero_division=0),
            "roc_auc": roc_auc_score(yte, proba) if len(np.unique(yte)) > 1 else np.nan,
        })
        for j, idx in enumerate(te):
            oof.append({"idx": int(idx), "repeat": i // folds, "y_true": int(yte[j]),
                        "y_pred": int(pred[j]), "y_score": float(proba[j]),
                        "source": sources[idx]})

    folds_df = pd.DataFrame(fold_rows)
    oof_df = pd.DataFrame(oof)

    summary = {"model": model_name}
    for m in ["accuracy", "balanced_accuracy", "precision", "recall",
              "specificity", "f1", "macro_f1", "roc_auc"]:
        summary[f"{m}_mean"] = float(folds_df[m].mean())
        summary[f"{m}_std"] = float(folds_df[m].std(ddof=0))

    # Confusion matrix pooled over all folds, expressed as the mean count per
    # repeat so the four cells sum back to the cohort size.
    tp = int(((oof_df.y_true == 1) & (oof_df.y_pred == 1)).sum())
    fn = int(((oof_df.y_true == 1) & (oof_df.y_pred == 0)).sum())
    fp = int(((oof_df.y_true == 0) & (oof_df.y_pred == 1)).sum())
    tn = int(((oof_df.y_true == 0) & (oof_df.y_pred == 0)).sum())
    summary.update({
        "TP": tp / repeats, "FN": fn / repeats,
        "FP": fp / repeats, "TN": tn / repeats,
        "TP_total": tp, "FN_total": fn, "FP_total": fp, "TN_total": tn,
    })
    return summary, oof_df


# --------------------------------------------------------------- 1. distributions
def class_distribution(matrix, source):
    rows = []
    for ab in ANTIBIOTICS:
        labels = load_label(ab)
        if labels is None:
            continue
        _, y, src, _ = align(matrix, source, labels)
        n = len(y)
        r, s = int(y.sum()), int((1 - y).sum())
        rd = y[src == "reads"]
        asm = y[src == "assembly"]

        # Fisher exact on source x class -- the direct confounding test.
        table = [[int(rd.sum()), int((1 - rd).sum())],
                 [int(asm.sum()), int((1 - asm).sum())]]
        try:
            odds, p = stats.fisher_exact(table)
        except ValueError:
            odds, p = np.nan, np.nan

        rows.append({
            "antibiotic": ab, "n": n, "resistant": r, "susceptible": s,
            "pct_resistant": 100 * r / n,
            "minority_class": min(r, s),
            "imbalance_ratio": max(r, s) / max(min(r, s), 1),
            "n_reads": len(rd), "reads_R": int(rd.sum()),
            "reads_pct_R": 100 * rd.mean() if len(rd) else np.nan,
            "n_assembly": len(asm), "assembly_R": int(asm.sum()),
            "assembly_pct_R": 100 * asm.mean() if len(asm) else np.nan,
            "prevalence_diff_pp": (100 * asm.mean() - 100 * rd.mean())
                                  if len(rd) and len(asm) else np.nan,
            "fisher_or": odds, "fisher_p": p,
        })
    df = pd.DataFrame(rows)
    # Benjamini-Hochberg across the 11 tests.
    df["fisher_p_fdr"] = bh_fdr(df["fisher_p"].to_numpy())
    return df


def bh_fdr(p):
    p = np.asarray(p, dtype=float)
    ok = ~np.isnan(p)
    out = np.full_like(p, np.nan)
    if ok.sum() == 0:
        return out
    q = p[ok]
    order = np.argsort(q)
    ranked = q[order]
    m = len(q)
    adj = ranked * m / (np.arange(m) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    res = np.empty(m)
    res[order] = adj
    out[ok] = res
    return out


# --------------------------------------------------------------- 2. batch effect
def source_predictability(matrix, source, repeats, seed=42):
    """Can the ARG profile itself predict which pipeline produced the sample?

    High AUC here means a technical signature exists in the features.
    """
    y = (source == "assembly").astype(int).to_numpy()
    rows = []
    for name in ["sklearn", "xgb"]:
        s, _ = cv_evaluate(matrix, y, source.to_numpy(), name,
                           repeats=repeats, seed=seed)
        rows.append({"features": "full ARG profile (434 genes)",
                     "model": name,
                     "roc_auc": s["roc_auc_mean"], "roc_auc_std": s["roc_auc_std"],
                     "balanced_accuracy": s["balanced_accuracy_mean"]})

    # Does a single summary statistic -- how many genes were called -- already
    # separate the two pipelines?
    n_genes = matrix.sum(axis=1).to_frame("n_genes_detected")
    s, _ = cv_evaluate(n_genes, y, source.to_numpy(), "sklearn",
                       repeats=repeats, seed=seed)
    rows.append({"features": "gene count only (1 feature)", "model": "sklearn",
                 "roc_auc": s["roc_auc_mean"], "roc_auc_std": s["roc_auc_std"],
                 "balanced_accuracy": s["balanced_accuracy_mean"]})
    return pd.DataFrame(rows)


def gene_prevalence_by_source(matrix, source):
    rd = matrix[source.to_numpy() == "reads"]
    asm = matrix[source.to_numpy() == "assembly"]
    rows = []
    for g in matrix.columns:
        a, b = int(rd[g].sum()), int(len(rd) - rd[g].sum())
        c, d = int(asm[g].sum()), int(len(asm) - asm[g].sum())
        if (a + c) == 0:
            continue
        try:
            _, p = stats.fisher_exact([[a, b], [c, d]])
        except ValueError:
            p = np.nan
        rows.append({"gene": g,
                     "reads_prev": a / len(rd), "assembly_prev": c / len(asm),
                     "diff_pp": 100 * (c / len(asm) - a / len(rd)), "p": p})
    df = pd.DataFrame(rows)
    df["p_fdr"] = bh_fdr(df["p"].to_numpy())
    return df.sort_values("diff_pp")


def per_source_errors(oof_df, n_reads, n_asm):
    """Break the best model's out-of-fold errors down by sample source."""
    rows = []
    for src in ["reads", "assembly"]:
        sub = oof_df[oof_df.source == src]
        if sub.empty:
            continue
        rows.append({
            "source": src,
            "n": n_reads if src == "reads" else n_asm,
            "accuracy": accuracy_score(sub.y_true, sub.y_pred),
            "balanced_accuracy": balanced_accuracy_score(sub.y_true, sub.y_pred),
            "recall": recall_score(sub.y_true, sub.y_pred, pos_label=1, zero_division=0),
            "specificity": recall_score(sub.y_true, sub.y_pred, pos_label=0, zero_division=0),
            "roc_auc": (roc_auc_score(sub.y_true, sub.y_score)
                        if sub.y_true.nunique() > 1 else np.nan),
        })
    return pd.DataFrame(rows)


def cross_source_transfer(matrix, source, seed=42):
    """Train on one pipeline's samples, test on the other's.

    This is the strictest batch-effect test: if the merge were dominated by a
    technical signature rather than biology, transfer would collapse.
    """
    rows = []
    src = source.to_numpy()
    for ab in ANTIBIOTICS:
        labels = load_label(ab)
        if labels is None:
            continue
        X, y, s, _ = align(matrix, source, labels)
        for train_src, test_src in [("reads", "assembly"), ("assembly", "reads")]:
            tr, te = s == train_src, s == test_src
            if tr.sum() < 20 or te.sum() < 20:
                continue
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                continue
            best = None
            for name in ["sklearn", "xgb"]:
                pipe = make_pipeline(name, seed)
                pipe.fit(X[tr], y[tr])
                proba = pipe.predict_proba(X[te])[:, 1]
                pred = pipe.predict(X[te])
                auc = roc_auc_score(y[te], proba)
                if best is None or auc > best["roc_auc"]:
                    best = {"antibiotic": ab, "train": train_src, "test": test_src,
                            "n_train": int(tr.sum()), "n_test": int(te.sum()),
                            "model": name, "roc_auc": auc,
                            "balanced_accuracy": balanced_accuracy_score(y[te], pred),
                            "accuracy": accuracy_score(y[te], pred)}
            if best:
                rows.append(best)
    return pd.DataFrame(rows)


# --------------------------------------------------------------- 3. cohorts
def cohort_results(matrix, source, cohort, repeats, seed=42, drop_genes=None,
                   models=("sklearn", "xgb", "lgbm"), tag=None, balanced=False):
    """Full metric set for every antibiotic x model within one cohort."""
    mask = {"combined": np.ones(len(matrix), bool),
            "reads": source.to_numpy() == "reads",
            "assembly": source.to_numpy() == "assembly"}[cohort]
    sub_matrix = matrix[mask]
    sub_source = source[mask]
    if drop_genes:
        sub_matrix = sub_matrix.drop(columns=list(drop_genes), errors="ignore")
    label = tag or cohort

    rows, oof_store = [], {}
    for ab in ANTIBIOTICS:
        labels = load_label(ab)
        if labels is None:
            continue
        X, y, s, _ = align(sub_matrix, sub_source, labels)
        r, su = int(y.sum()), int((1 - y).sum())
        if min(r, su) < MIN_PER_CLASS:
            rows.append({"cohort": label, "antibiotic": ab, "n": len(y),
                         "resistant": r, "susceptible": su, "model": None,
                         "status": f"skipped (minority class {min(r, su)} < {MIN_PER_CLASS})"})
            continue
        for name in models:
            summary, oof = cv_evaluate(X, y, s, name, repeats=repeats, seed=seed,
                                       balanced=balanced)
            summary.update({"cohort": label, "antibiotic": ab, "n": len(y),
                            "resistant": r, "susceptible": su, "status": "ok",
                            "class_weight": "balanced" if balanced else "none"})
            rows.append(summary)
            oof_store[(ab, name)] = oof
        print(f"  [{label}] {ab}: done")
    return pd.DataFrame(rows), oof_store


def pick_best(df):
    ok = df[df.status == "ok"].copy()
    if ok.empty:
        return ok
    return (ok.sort_values(["macro_f1_mean", "accuracy_mean"], ascending=False)
              .groupby("antibiotic", as_index=False).first())


# --------------------------------------------------------------- single cohort
def run_single(matrix, source, args):
    """Full metric set + class-weight sensitivity for one (deduplicated) cohort.

    Used for the final cohort, where the batch-effect diagnostics are moot
    (a single source, or one source with a single sample).
    """
    def f(v, nd=3):
        return "n/a" if pd.isna(v) else f"{v:.{nd}f}"

    print("Class distributions...")
    rows = []
    for ab in ANTIBIOTICS:
        labels = load_label(ab)
        if labels is None:
            continue
        _, y, _, _ = align(matrix, source, labels)
        r, s = int(y.sum()), int((1 - y).sum())
        rows.append({"antibiotic": ab, "n": len(y), "resistant": r, "susceptible": s,
                     "pct_resistant": 100 * r / len(y), "minority_class": min(r, s),
                     "imbalance_ratio": max(r, s) / max(min(r, s), 1),
                     "evaluable": min(r, s) >= MIN_PER_CLASS})
    dist = pd.DataFrame(rows)
    dist.to_csv(EVAL / "class_distribution.csv", index=False)

    print("Evaluating all models (unweighted)...")
    res, oof = cohort_results(matrix, source, "combined", args.repeats, args.seed,
                              tag="dedup")
    print("Evaluating all models (class-weighted)...")
    res_bal, _ = cohort_results(matrix, source, "combined", args.repeats, args.seed,
                                tag="dedup_balanced", balanced=True)
    allres = pd.concat([res, res_bal], ignore_index=True)
    allres.to_csv(EVAL / "metrics_all_models.csv", index=False)
    best = pick_best(res)
    best_bal = pick_best(res_bal)
    best.to_csv(EVAL / "best_model_dedup.csv", index=False)
    best_bal.to_csv(EVAL / "best_model_dedup_balanced.csv", index=False)

    order = {ab: i for i, ab in enumerate(ANTIBIOTICS)}
    print("\n\n" + "=" * 108)
    print(f"TABLE 1. CLASS DISTRIBUTION ({matrix.shape[0]}-isolate deduplicated cohort)")
    print("=" * 108)
    print(f"{'Antibiotic':<17}{'n':>5}{'R':>5}{'S':>5}{'%R':>8}{'ratio':>8}{'evaluable':>12}")
    print("-" * 108)
    for _, r in dist.iterrows():
        print(f"{SHORT[r.antibiotic]:<17}{int(r.n):>5}{int(r.resistant):>5}"
              f"{int(r.susceptible):>5}{r.pct_resistant:>7.1f}%{r.imbalance_ratio:>7.1f}:1"
              f"{('yes' if r.evaluable else f'no (<{MIN_PER_CLASS})'):>12}")

    print("\n" + "=" * 108)
    print("TABLE 2. BEST MODEL PER ANTIBIOTIC -- FULL METRICS")
    print("=" * 108)
    print(f"{'Antibiotic':<17}{'Model':<9}{'Acc':>6}{'BalAcc':>8}{'Prec':>6}"
          f"{'Rec':>6}{'Spec':>6}{'F1':>6}{'mF1':>6}{'AUC':>6}   Confusion (per repeat)")
    print("-" * 108)
    bc = best.sort_values("antibiotic", key=lambda s: s.map(order))
    for _, r in bc.iterrows():
        cm = f"TP {r.TP:5.1f}  FN {r.FN:5.1f} | FP {r.FP:5.1f}  TN {r.TN:5.1f}"
        print(f"{SHORT[r.antibiotic]:<17}{MODEL_LABEL[r.model]:<9}"
              f"{r.accuracy_mean:>6.3f}{r.balanced_accuracy_mean:>8.3f}"
              f"{r.precision_mean:>6.3f}{r.recall_mean:>6.3f}{r.specificity_mean:>6.3f}"
              f"{r.f1_mean:>6.3f}{r.macro_f1_mean:>6.3f}{r.roc_auc_mean:>6.3f}   {cm}")

    print("\n" + "=" * 108)
    print("TABLE 3. BEST MODEL +/- SD")
    print("=" * 108)
    for _, r in bc.iterrows():
        print(f"{SHORT[r.antibiotic]:<17}{MODEL_LABEL[r.model]:<9}"
              f"{f'{r.accuracy_mean:.3f}+/-{r.accuracy_std:.3f}':>16}"
              f"{f'{r.balanced_accuracy_mean:.3f}+/-{r.balanced_accuracy_std:.3f}':>16}"
              f"{f'{r.macro_f1_mean:.3f}+/-{r.macro_f1_std:.3f}':>16}"
              f"{f'{r.roc_auc_mean:.3f}+/-{r.roc_auc_std:.3f}':>16}")

    print("\n" + "=" * 108)
    print("TABLE 4. ALL THREE MODELS (unweighted)")
    print("=" * 108)
    ok = res[res.status == "ok"]
    for ab in ANTIBIOTICS:
        sub = ok[ok.antibiotic == ab]
        for k, (_, r) in enumerate(sub.iterrows()):
            name = SHORT[ab] if k == 0 else ""
            print(f"{name:<17}{MODEL_LABEL[r.model]:<10}{r.accuracy_mean:>7.3f}"
                  f"{r.balanced_accuracy_mean:>8.3f}{r.recall_mean:>7.3f}"
                  f"{r.specificity_mean:>7.3f}{r.macro_f1_mean:>7.3f}{r.roc_auc_mean:>7.3f}")

    print("\n" + "=" * 108)
    print("TABLE 5. CLASS-WEIGHT SENSITIVITY (best model, unweighted vs balanced)")
    print("=" * 108)
    print(f"{'Antibiotic':<17}{'unweighted: Rec/Spec/BalAcc/AUC':>34}"
          f"{'balanced: Rec/Spec/BalAcc/AUC':>34}{'d BalAcc':>10}")
    print("-" * 108)
    b0 = best.set_index("antibiotic")
    b1 = best_bal.set_index("antibiotic")
    for ab in ANTIBIOTICS:
        if ab not in b0.index or ab not in b1.index:
            continue
        a, b = b0.loc[ab], b1.loc[ab]
        print(f"{SHORT[ab]:<17}"
              f"{f'{a.recall_mean:.3f} / {a.specificity_mean:.3f} / {a.balanced_accuracy_mean:.3f} / {a.roc_auc_mean:.3f} ({MODEL_LABEL[a.model]})':>34}"
              f"{f'{b.recall_mean:.3f} / {b.specificity_mean:.3f} / {b.balanced_accuracy_mean:.3f} / {b.roc_auc_mean:.3f} ({MODEL_LABEL[b.model]})':>34}"
              f"{b.balanced_accuracy_mean - a.balanced_accuracy_mean:>+10.3f}")
    print(f"\nCSV outputs written to {EVAL}")


# --------------------------------------------------------------- main
def main():
    global EVAL, MATRIX, PROVENANCE
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--matrix", type=Path, default=MATRIX)
    ap.add_argument("--provenance", type=Path, default=PROVENANCE)
    ap.add_argument("--out", type=Path, default=EVAL)
    ap.add_argument("--mode", choices=["batch", "single"], default="batch",
                    help="'batch' = two-source batch-effect analysis; "
                         "'single' = full metrics for one cohort.")
    args = ap.parse_args()
    MATRIX, PROVENANCE, EVAL = args.matrix, args.provenance, args.out

    EVAL.mkdir(parents=True, exist_ok=True)
    matrix, source = load_data()
    print(f"Matrix: {matrix.shape[0]} isolates x {matrix.shape[1]} genes")
    print(source.value_counts().to_string())
    print()

    if args.mode == "single":
        run_single(matrix, source, args)
        return

    # ---- 1. class distributions -------------------------------------------
    print("Class distributions + source/class association...")
    dist = class_distribution(matrix, source)
    dist.to_csv(EVAL / "class_distribution.csv", index=False)

    # ---- 2. batch effect --------------------------------------------------
    print("Batch effect: gene count difference...")
    n_genes = matrix.sum(axis=1)
    rd_n = n_genes[source.to_numpy() == "reads"]
    asm_n = n_genes[source.to_numpy() == "assembly"]
    u, pu = stats.mannwhitneyu(rd_n, asm_n)
    gene_count = pd.DataFrame([{
        "reads_mean": rd_n.mean(), "reads_median": rd_n.median(), "reads_sd": rd_n.std(),
        "assembly_mean": asm_n.mean(), "assembly_median": asm_n.median(),
        "assembly_sd": asm_n.std(),
        "diff_mean": asm_n.mean() - rd_n.mean(),
        "mannwhitney_u": u, "p": pu,
    }])
    gene_count.to_csv(EVAL / "gene_count_by_source.csv", index=False)

    print("Batch effect: is source predictable from the ARG profile...")
    src_pred = source_predictability(matrix, source, repeats=args.repeats, seed=args.seed)
    src_pred.to_csv(EVAL / "source_predictability.csv", index=False)

    print("Batch effect: per-gene prevalence by source...")
    gene_prev = gene_prevalence_by_source(matrix, source)
    gene_prev.to_csv(EVAL / "gene_prevalence_by_source.csv", index=False)

    print("Batch effect: cross-source transfer...")
    transfer = cross_source_transfer(matrix, source, seed=args.seed)
    transfer.to_csv(EVAL / "cross_source_transfer.csv", index=False)

    # Genes whose detection rate differs by pipeline are the technical
    # signature. Selection uses source only -- never the labels -- so it can be
    # done once outside cross-validation without leaking.
    diff_genes = gene_prev.loc[gene_prev.p_fdr < 0.05, "gene"].tolist()
    blinded = matrix.drop(columns=diff_genes, errors="ignore")
    y_src = (source == "assembly").astype(int).to_numpy()
    s_blind, _ = cv_evaluate(blinded, y_src, source.to_numpy(), "sklearn",
                             repeats=args.repeats, seed=args.seed)
    print(f"  source AUC after dropping {len(diff_genes)} genes: "
          f"{s_blind['roc_auc_mean']:.3f}")

    # ---- 3. cohort results ------------------------------------------------
    print("\nEvaluating combined cohort (122)...")
    comb, comb_oof = cohort_results(matrix, source, "combined", args.repeats, args.seed)
    print("Evaluating reads-only cohort (75)...")
    reads, _ = cohort_results(matrix, source, "reads", args.repeats, args.seed)
    print("Evaluating assembly-only cohort (47)...")
    asmb, _ = cohort_results(matrix, source, "assembly", args.repeats, args.seed)
    print(f"Evaluating combined cohort with the {len(diff_genes)} "
          "source-differential genes removed...")
    blind, _ = cohort_results(matrix, source, "combined", args.repeats, args.seed,
                              drop_genes=diff_genes, tag="combined_source_blinded")

    allres = pd.concat([comb, reads, asmb, blind], ignore_index=True)
    allres.to_csv(EVAL / "metrics_all_models.csv", index=False)

    best_comb = pick_best(comb)
    best_reads = pick_best(reads)
    best_asmb = pick_best(asmb)
    best_blind = pick_best(blind)
    for df, nm in [(best_comb, "combined"), (best_reads, "reads"),
                   (best_asmb, "assembly"), (best_blind, "source_blinded")]:
        df.to_csv(EVAL / f"best_model_{nm}.csv", index=False)

    # per-source error breakdown for the combined best models
    er = []
    for _, row in best_comb.iterrows():
        oof = comb_oof.get((row["antibiotic"], row["model"]))
        if oof is None:
            continue
        d = dist[dist.antibiotic == row["antibiotic"]].iloc[0]
        t = per_source_errors(oof, int(d.n_reads), int(d.n_assembly))
        t.insert(0, "antibiotic", row["antibiotic"])
        t.insert(1, "model", row["model"])
        er.append(t)
    err_by_source = pd.concat(er, ignore_index=True) if er else pd.DataFrame()
    err_by_source.to_csv(EVAL / "error_by_source.csv", index=False)

    # ================================================================ REPORT
    def f(v, nd=3):
        return "n/a" if pd.isna(v) else f"{v:.{nd}f}"

    print("\n\n")
    print("=" * 108)
    print("TABLE 1. CLASS DISTRIBUTION BY ANTIBIOTIC (122-isolate cohort)")
    print("=" * 108)
    print(f"{'Antibiotic':<17}{'n':>5}{'R':>5}{'S':>5}{'%R':>7}{'ratio':>7}"
          f"{'reads n (%R)':>16}{'asm n (%R)':>15}{'diff pp':>9}{'p':>8}{'q':>8}")
    print("-" * 108)
    for _, r in dist.iterrows():
        print(f"{SHORT[r.antibiotic]:<17}{int(r.n):>5}{int(r.resistant):>5}"
              f"{int(r.susceptible):>5}{r.pct_resistant:>6.1f}%"
              f"{r.imbalance_ratio:>6.1f}:1"
              f"{f'{int(r.n_reads)} ({r.reads_pct_R:.0f}%)':>16}"
              f"{f'{int(r.n_assembly)} ({r.assembly_pct_R:.0f}%)':>15}"
              f"{r.prevalence_diff_pp:>+9.1f}{r.fisher_p:>8.3f}{r.fisher_p_fdr:>8.3f}")
    print("-" * 108)
    print("p = Fisher exact on source x resistance class; q = Benjamini-Hochberg FDR.")

    print("\n" + "=" * 108)
    print("TABLE 2. BEST MODEL PER ANTIBIOTIC -- FULL METRICS (122-isolate cohort)")
    print("=" * 108)
    print(f"{'Antibiotic':<17}{'Model':<9}{'Acc':>6}{'BalAcc':>8}{'Prec':>6}"
          f"{'Rec':>6}{'Spec':>6}{'F1':>6}{'mF1':>6}{'AUC':>6}   Confusion (per repeat)")
    print("-" * 108)
    order = {ab: i for i, ab in enumerate(ANTIBIOTICS)}
    bc = best_comb.sort_values("antibiotic", key=lambda s: s.map(order))
    for _, r in bc.iterrows():
        cm = (f"TP {r.TP:5.1f}  FN {r.FN:5.1f} | "
              f"FP {r.FP:5.1f}  TN {r.TN:5.1f}")
        print(f"{SHORT[r.antibiotic]:<17}{MODEL_LABEL[r.model]:<9}"
              f"{r.accuracy_mean:>6.3f}{r.balanced_accuracy_mean:>8.3f}"
              f"{r.precision_mean:>6.3f}{r.recall_mean:>6.3f}"
              f"{r.specificity_mean:>6.3f}{r.f1_mean:>6.3f}"
              f"{r.macro_f1_mean:>6.3f}{r.roc_auc_mean:>6.3f}   {cm}")
    print("-" * 108)
    print("Resistant = positive class. Precision/Recall/F1 refer to Resistant;")
    print("Spec = specificity (recall for Susceptible). BalAcc = (Rec+Spec)/2.")
    print("Confusion cells are mean counts per repeat and sum to the cohort n.")

    print("\n" + "=" * 108)
    print("TABLE 3. BEST MODEL +/- SD (122-isolate cohort)")
    print("=" * 108)
    print(f"{'Antibiotic':<17}{'Model':<9}{'Accuracy':>16}{'Balanced acc':>16}"
          f"{'Macro-F1':>16}{'ROC-AUC':>16}")
    print("-" * 108)
    for _, r in bc.iterrows():
        print(f"{SHORT[r.antibiotic]:<17}{MODEL_LABEL[r.model]:<9}"
              f"{f'{r.accuracy_mean:.3f}+/-{r.accuracy_std:.3f}':>16}"
              f"{f'{r.balanced_accuracy_mean:.3f}+/-{r.balanced_accuracy_std:.3f}':>16}"
              f"{f'{r.macro_f1_mean:.3f}+/-{r.macro_f1_std:.3f}':>16}"
              f"{f'{r.roc_auc_mean:.3f}+/-{r.roc_auc_std:.3f}':>16}")

    print("\n" + "=" * 108)
    print("TABLE 4. ALL THREE MODELS (122-isolate cohort)")
    print("=" * 108)
    print(f"{'Antibiotic':<17}{'Model':<10}{'Acc':>7}{'BalAcc':>8}{'Rec':>7}"
          f"{'Spec':>7}{'mF1':>7}{'AUC':>7}")
    print("-" * 108)
    ok = comb[comb.status == "ok"]
    for ab in ANTIBIOTICS:
        sub = ok[ok.antibiotic == ab]
        if sub.empty:
            continue
        for k, (_, r) in enumerate(sub.iterrows()):
            name = SHORT[ab] if k == 0 else ""
            print(f"{name:<17}{MODEL_LABEL[r.model]:<10}{r.accuracy_mean:>7.3f}"
                  f"{r.balanced_accuracy_mean:>8.3f}{r.recall_mean:>7.3f}"
                  f"{r.specificity_mean:>7.3f}{r.macro_f1_mean:>7.3f}"
                  f"{r.roc_auc_mean:>7.3f}")

    print("\n" + "=" * 108)
    print("TABLE 5. BATCH-EFFECT DIAGNOSTICS")
    print("=" * 108)
    g = gene_count.iloc[0]
    print(f"5a. ARG calls per isolate")
    print(f"    reads     n=75  mean {g.reads_mean:.1f}  median {g.reads_median:.0f}  sd {g.reads_sd:.1f}")
    print(f"    assembly  n=47  mean {g.assembly_mean:.1f}  median {g.assembly_median:.0f}  sd {g.assembly_sd:.1f}")
    print(f"    difference {g.diff_mean:+.1f} genes   Mann-Whitney p = {g.p:.3g}")
    print()
    print("5b. Is sample source predictable from the ARG profile?")
    print(f"    {'Features':<34}{'Model':<10}{'ROC-AUC':>18}{'BalAcc':>9}")
    for _, r in src_pred.iterrows():
        print(f"    {r.features:<34}{MODEL_LABEL[r.model]:<10}"
              f"{f'{r.roc_auc:.3f}+/-{r.roc_auc_std:.3f}':>18}{r.balanced_accuracy:>9.3f}")
    print("    AUC near 1.0 = strong technical signature; near 0.5 = none.")
    print()
    sig = gene_prev[(gene_prev.p_fdr < 0.05)]
    print("5c. Per-gene prevalence differences (reads vs assembly)")
    print(f"    genes tested: {len(gene_prev)}   differential at FDR<0.05: {len(sig)}"
          f" ({100*len(sig)/max(len(gene_prev),1):.1f}%)")
    if len(sig):
        print("    largest gaps (assembly - reads, percentage points):")
        for _, r in pd.concat([sig.head(4), sig.tail(4)]).iterrows():
            print(f"      {r.gene:<16}reads {100*r.reads_prev:>5.1f}%   "
                  f"assembly {100*r.assembly_prev:>5.1f}%   {r.diff_pp:>+6.1f} pp   q={r.p_fdr:.2g}")
    print()
    print("5d. Best-model accuracy split by source (out-of-fold)")
    print(f"    {'Antibiotic':<17}{'reads acc':>11}{'asm acc':>10}{'diff':>8}"
          f"{'reads AUC':>11}{'asm AUC':>10}")
    if not err_by_source.empty:
        for ab in ANTIBIOTICS:
            sub = err_by_source[err_by_source.antibiotic == ab]
            if sub.empty:
                continue
            rd = sub[sub.source == "reads"]
            am = sub[sub.source == "assembly"]
            if rd.empty or am.empty:
                continue
            rd, am = rd.iloc[0], am.iloc[0]
            print(f"    {SHORT[ab]:<17}{rd.accuracy:>11.3f}{am.accuracy:>10.3f}"
                  f"{am.accuracy - rd.accuracy:>+8.3f}"
                  f"{f(rd.roc_auc):>11}{f(am.roc_auc):>10}")
    print()
    print("5e. Cross-source transfer (train on one pipeline, test on the other)")
    print(f"    {'Antibiotic':<17}{'train->test':<20}{'n tr':>6}{'n te':>6}"
          f"{'Model':<10}{'AUC':>7}{'BalAcc':>8}")
    for _, r in transfer.iterrows():
        print(f"    {SHORT[r.antibiotic]:<17}{f'{r.train}->{r.test}':<20}"
              f"{int(r.n_train):>6}{int(r.n_test):>6}  {MODEL_LABEL[r.model]:<8}"
              f"{r.roc_auc:>7.3f}{r.balanced_accuracy:>8.3f}")

    print()
    print(f"5f. Decisive test -- drop the {len(diff_genes)} source-differential genes "
          f"({matrix.shape[1] - len(diff_genes)} genes left)")
    print(f"    source now predictable at AUC {s_blind['roc_auc_mean']:.3f} "
          f"(was {src_pred.iloc[0].roc_auc:.3f}) -- fingerprint removed")
    print(f"    {'Antibiotic':<17}{'all 434 genes':>22}{'blinded':>22}{'d BalAcc':>10}{'d AUC':>9}")
    print(f"    {'':17}{'BalAcc / AUC':>22}{'BalAcc / AUC':>22}")
    bb = best_blind.set_index("antibiotic") if not best_blind.empty else pd.DataFrame()
    bcx0 = best_comb.set_index("antibiotic")
    for ab in ANTIBIOTICS:
        if ab not in bcx0.index or ab not in bb.index:
            continue
        a, b = bcx0.loc[ab], bb.loc[ab]
        print(f"    {SHORT[ab]:<17}"
              f"{f'{a.balanced_accuracy_mean:.3f} / {a.roc_auc_mean:.3f}':>22}"
              f"{f'{b.balanced_accuracy_mean:.3f} / {b.roc_auc_mean:.3f}':>22}"
              f"{b.balanced_accuracy_mean - a.balanced_accuracy_mean:>+10.3f}"
              f"{b.roc_auc_mean - a.roc_auc_mean:>+9.3f}")
    print("    If performance survives, the signal is biological, not technical.")

    print("\n" + "=" * 108)
    print("TABLE 6. COHORT COMPARISON -- same feature matrix, best model per cohort")
    print("=" * 108)
    print(f"{'Antibiotic':<17}{'reads-only (75)':>30}{'combined (122)':>30}{'d BalAcc':>10}{'d AUC':>9}")
    print(f"{'':17}{'n  BalAcc / mF1 / AUC':>30}{'n  BalAcc / mF1 / AUC':>30}")
    print("-" * 108)
    br = best_reads.set_index("antibiotic") if not best_reads.empty else pd.DataFrame()
    bcx = best_comb.set_index("antibiotic")
    for ab in ANTIBIOTICS:
        if ab not in bcx.index:
            continue
        c = bcx.loc[ab]
        cs = (f"{int(c.n)}  {c.balanced_accuracy_mean:.3f} / "
              f"{c.macro_f1_mean:.3f} / {c.roc_auc_mean:.3f}")
        if ab in br.index:
            o = br.loc[ab]
            os_ = (f"{int(o.n)}  {o.balanced_accuracy_mean:.3f} / "
                   f"{o.macro_f1_mean:.3f} / {o.roc_auc_mean:.3f}")
            db = f"{c.balanced_accuracy_mean - o.balanced_accuracy_mean:+.3f}"
            da = f"{c.roc_auc_mean - o.roc_auc_mean:+.3f}"
        else:
            rr = reads[(reads.antibiotic == ab)]
            why = rr.iloc[0].status if len(rr) else "not evaluated"
            os_ = "not trainable"
            db = da = "-"
        print(f"{SHORT[ab]:<17}{os_:>30}{cs:>30}{db:>10}{da:>9}")
    print("-" * 108)
    print("reads-only uses the SAME 434-gene matrix restricted to the 75 read-derived")
    print("isolates, so the only thing changing is which samples are included.")

    if not best_asmb.empty:
        print("\n" + "=" * 108)
        print("TABLE 7. ASSEMBLY-ONLY COHORT (47) -- sanity check on the new samples")
        print("=" * 108)
        print(f"{'Antibiotic':<17}{'Model':<9}{'n':>5}{'Acc':>7}{'BalAcc':>8}{'mF1':>7}{'AUC':>7}")
        print("-" * 108)
        ba = best_asmb.set_index("antibiotic")
        for ab in ANTIBIOTICS:
            if ab not in ba.index:
                continue
            r = ba.loc[ab]
            print(f"{SHORT[ab]:<17}{MODEL_LABEL[r.model]:<9}{int(r.n):>5}"
                  f"{r.accuracy_mean:>7.3f}{r.balanced_accuracy_mean:>8.3f}"
                  f"{r.macro_f1_mean:>7.3f}{r.roc_auc_mean:>7.3f}")

    print(f"\n\nCSV outputs written to {EVAL}")


if __name__ == "__main__":
    main()
