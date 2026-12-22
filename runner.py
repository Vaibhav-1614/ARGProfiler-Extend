#!/usr/bin/env python3
"""Prepared runner for AMR machine learning from ARGProfiler outputs."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Prevent Matplotlib cache warnings in restricted environments when xgboost/lightgbm import plotting utilities.
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "matplotlib")


class RunnerError(Exception):
    """Raised when pipeline validation or execution fails."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run an end-to-end AMR machine learning pipeline from ARGProfiler "
            "gene_summary.tsv outputs or a pre-built feature matrix."
        )
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Input folder containing sample subfolders with gene_summary.tsv files.",
    )
    parser.add_argument(
        "--feature_matrix",
        default=None,
        help="Path to a per-sample feature matrix TSV (sample_id + feature columns).",
    )
    parser.add_argument("--labels", required=True, help="Path to labels.csv file.")
    parser.add_argument("--out", required=True, help="Output folder for pipeline results.")
    parser.add_argument(
        "--models",
        default="all",
        choices=["all", "sklearn", "xgb", "lgbm"],
        help="Models to run: all, sklearn, xgb, or lgbm.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of stratified cross-validation folds (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--feature_col",
        default="Read_Count",
        help="Feature column from gene_summary.tsv to use (default: Read_Count).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Number of repeated CV runs (uses RepeatedStratifiedKFold when > 1).",
    )
    args = parser.parse_args()
    if not args.feature_matrix and not args.input:
        parser.error("Provide either --input or --feature_matrix.")
    if args.feature_matrix and args.input:
        parser.error("Provide only one of --input or --feature_matrix.")
    return args


def fail(message: str) -> None:
    raise RunnerError(message)


def print_validation_summary(
    sample_count: int,
    labeled_count: int,
    overlap_count: int,
    class_counts: pd.Series,
) -> None:
    print("Validation summary")
    print(f"- Samples found in input: {sample_count}")
    print(f"- Labelled samples in labels.csv: {labeled_count}")
    print(f"- Samples used (overlap): {overlap_count}")
    print("- Class counts:")
    for label, count in class_counts.items():
        print(f"  - {label}: {int(count)}")


def load_labels(labels_file: Path) -> pd.DataFrame:
    if not labels_file.exists() or not labels_file.is_file():
        fail(f"Labels file does not exist: {labels_file}")

    try:
        # sample_id must stay textual: identifiers such as genome_id '562.5420'
        # would otherwise be parsed as floats and lose trailing zeros.
        labels_df = pd.read_csv(labels_file, dtype={"sample_id": str})
    except Exception as exc:  # pragma: no cover - defensive IO error handling
        fail(f"Failed to read labels file '{labels_file}': {exc}")

    required_cols = {"sample_id", "target"}
    missing_cols = required_cols - set(labels_df.columns)
    if missing_cols:
        fail(
            "Labels file must contain columns 'sample_id' and 'target'. "
            f"Missing: {sorted(missing_cols)}"
        )

    labels_df = labels_df.loc[:, ["sample_id", "target"]].copy()
    labels_df["sample_id"] = labels_df["sample_id"].astype(str).str.strip()
    labels_df["target"] = labels_df["target"].astype(str).str.strip()
    labels_df = labels_df[(labels_df["sample_id"] != "") & (labels_df["target"] != "")]
    duplicated_ids = labels_df[labels_df["sample_id"].duplicated()]["sample_id"].tolist()
    if duplicated_ids:
        fail(
            "Duplicate sample_id values found in labels.csv. "
            f"Please keep one label per sample. Duplicates: {duplicated_ids[:10]}"
        )
    return labels_df


def validate_overlap(
    labels_df: pd.DataFrame,
    sample_ids: Sequence[str],
    folds: int,
) -> Tuple[pd.DataFrame, List[str]]:
    overlap_ids = sorted(set(sample_ids).intersection(labels_df["sample_id"]))
    overlap_labels = labels_df[labels_df["sample_id"].isin(overlap_ids)]
    class_counts = overlap_labels["target"].value_counts().sort_index()

    print_validation_summary(
        sample_count=len(sample_ids),
        labeled_count=len(labels_df),
        overlap_count=len(overlap_ids),
        class_counts=class_counts,
    )

    if not overlap_ids:
        fail(
            "No overlap between sample identifiers and labels sample_id values. "
            "Check naming consistency between input data and --labels."
        )

    if len(overlap_ids) < 2:
        fail(
            f"Overlap is too small ({len(overlap_ids)} sample). "
            "Need at least 2 overlapping samples to continue."
        )

    if class_counts.shape[0] < 2:
        fail(
            "Need at least two target classes in overlapping samples for classification. "
            f"Found classes: {class_counts.index.tolist()}"
        )

    min_class_count = int(class_counts.min())
    if folds < 2:
        fail("--folds must be at least 2.")

    if min_class_count < folds:
        fail(
            "Overlap is too small for stratified CV with the requested folds. "
            f"Smallest class count is {min_class_count}, but --folds is {folds}. "
            "Use a smaller --folds value or provide more labelled samples."
        )

    return labels_df, overlap_ids


def validate_inputs(
    input_dir: Path, labels_file: Path, folds: int
) -> Tuple[pd.DataFrame, List[Path], List[str]]:
    if not input_dir.exists() or not input_dir.is_dir():
        fail(f"Input folder does not exist or is not a directory: {input_dir}")

    labels_df = load_labels(labels_file)
    sample_dirs = sorted([p for p in input_dir.iterdir() if p.is_dir()], key=lambda p: p.name)
    if not sample_dirs:
        fail(
            f"No sample subfolders were found under input folder: {input_dir}. "
            "Expected folders like <input>/SampleA, <input>/SampleB, ..."
        )

    sample_ids = [p.name for p in sample_dirs]
    labels_df, overlap_ids = validate_overlap(labels_df, sample_ids, folds)
    return labels_df, sample_dirs, overlap_ids


def validate_feature_matrix(
    feature_matrix_file: Path, labels_file: Path, folds: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not feature_matrix_file.exists() or not feature_matrix_file.is_file():
        fail(f"Feature matrix file does not exist: {feature_matrix_file}")

    labels_df = load_labels(labels_file)
    try:
        features_df = pd.read_csv(
            feature_matrix_file, sep="\t", dtype={"sample_id": str}
        )
    except Exception as exc:  # pragma: no cover - defensive IO error handling
        fail(f"Failed to read feature matrix '{feature_matrix_file}': {exc}")

    if "sample_id" not in features_df.columns:
        fail("Feature matrix must contain a 'sample_id' column.")

    features_df["sample_id"] = features_df["sample_id"].astype(str).str.strip()
    features_df = features_df.set_index("sample_id")
    sample_ids = features_df.index.tolist()
    labels_df, overlap_ids = validate_overlap(labels_df, sample_ids, folds)
    features_df = features_df.loc[overlap_ids].copy()
    return labels_df, features_df


def detect_gene_column(columns: Sequence[str]) -> str:
    if "Gene_ID" in columns:
        return "Gene_ID"
    if "gene" in columns:
        return "gene"
    fail(
        "Could not find gene column in gene_summary.tsv. "
        "Expected 'Gene_ID' or 'gene'."
    )
    return ""  # pragma: no cover


def load_sample_features(sample_dir: Path, feature_col: str) -> pd.Series:
    file_path = sample_dir / "gene_summary.tsv"
    if not file_path.exists():
        fail(f"Missing file: {file_path}")

    try:
        df = pd.read_csv(file_path, sep="\t")
    except Exception as exc:  # pragma: no cover - defensive IO error handling
        fail(f"Failed to read '{file_path}': {exc}")

    gene_col = detect_gene_column(df.columns.tolist())

    if feature_col not in df.columns:
        fail(
            f"Feature column '{feature_col}' not found in '{file_path}'. "
            f"Available columns: {df.columns.tolist()}"
        )

    mini = df[[gene_col, feature_col]].copy()
    mini[gene_col] = mini[gene_col].astype(str).str.strip()
    mini = mini[mini[gene_col] != ""]
    mini[feature_col] = pd.to_numeric(mini[feature_col], errors="coerce").fillna(0.0)

    aggregated = mini.groupby(gene_col, sort=True)[feature_col].sum().astype(float)
    aggregated.name = sample_dir.name
    return aggregated


def build_feature_matrix(sample_dirs: Iterable[Path], feature_col: str) -> pd.DataFrame:
    per_sample: Dict[str, pd.Series] = {}
    for sample_dir in sorted(sample_dirs, key=lambda p: p.name):
        per_sample[sample_dir.name] = load_sample_features(sample_dir, feature_col)

    features_raw = pd.DataFrame.from_dict(per_sample, orient="index").fillna(0.0)
    features_raw.index.name = "sample_id"
    features_raw = features_raw.sort_index().sort_index(axis=1)
    return features_raw


def merge_labels_and_features(
    labels_df: pd.DataFrame, features_raw: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame]:
    common_ids = sorted(set(labels_df["sample_id"]).intersection(features_raw.index))
    if not common_ids:
        fail("No overlapping samples remain after building feature matrix.")

    labels_used = labels_df[labels_df["sample_id"].isin(common_ids)].copy()
    labels_used = labels_used.sort_values("sample_id").reset_index(drop=True)

    x_raw = features_raw.loc[labels_used["sample_id"]].copy()
    x_raw.index.name = "sample_id"
    y_labels = labels_used["target"].copy()

    merged = pd.concat(
        [labels_used[["sample_id", "target"]], x_raw.reset_index(drop=True)], axis=1
    )

    return labels_used, x_raw, y_labels, merged


def pretransform_features(x_raw: pd.DataFrame, engineered: bool) -> pd.DataFrame:
    """Apply only PER-SAMPLE transforms (safe to run before cross-validation).

    Per-sample operations use one row at a time and cannot leak information
    across the train/test split. Cross-sample steps (zero-variance filtering,
    standardization) are deliberately excluded here and applied inside each CV
    fold by the pipeline returned by ``build_preprocessor``.
    """
    if engineered:
        x = x_raw.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    else:
        # Gene relative abundance: normalise within each sample, then log1p.
        x_num = x_raw.apply(pd.to_numeric, errors="coerce").fillna(0.0)
        row_sums = x_num.sum(axis=1)
        zero_sum_rows = row_sums == 0
        if zero_sum_rows.any():
            print(
                f"Warning: {int(zero_sum_rows.sum())} sample(s) had total feature "
                "sum 0; their normalized values remain 0."
            )
        x = np.log1p(x_num.div(row_sums.replace(0, 1.0), axis=0))

    x.index.name = "sample_id"
    return x


def build_preprocessor(engineered: bool) -> List[Tuple[str, object]]:
    """Cross-sample preprocessing steps that MUST be fit inside each CV fold.

    Fitting these on the full matrix before cross-validation would let held-out
    samples influence the fold's feature scaling / selection (a mild but real
    optimistic bias flagged in review), so they are returned as pipeline steps.
    """
    steps: List[Tuple[str, object]] = [("variance", VarianceThreshold(threshold=0.0))]
    if engineered:
        steps.append(("scale", StandardScaler()))
    return steps


def build_models(selection: str, seed: int, n_classes: int) -> Dict[str, object]:
    chosen = ["sklearn", "xgb", "lgbm"] if selection == "all" else [selection]
    models: Dict[str, object] = {}

    for name in chosen:
        if name == "sklearn":
            models[name] = LogisticRegression(max_iter=2000, random_state=seed)
            continue

        if name == "xgb":
            try:
                from xgboost import XGBClassifier
            except ImportError:  # pragma: no cover - dependency availability
                fail(
                    "xgboost is required for --models xgb/all. "
                    "Install dependencies from requirements.txt."
                )

            xgb_params = dict(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=1.0,
                random_state=seed,
                n_jobs=1,
            )
            if n_classes > 2:
                xgb_params.update(objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss")
            else:
                xgb_params.update(objective="binary:logistic", eval_metric="logloss")

            models[name] = XGBClassifier(**xgb_params)
            continue

        if name == "lgbm":
            try:
                from lightgbm import LGBMClassifier
            except ImportError:  # pragma: no cover - dependency availability
                fail(
                    "lightgbm is required for --models lgbm/all. "
                    "Install dependencies from requirements.txt."
                )

            lgbm_params = dict(
                n_estimators=300,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=seed,
                n_jobs=1,
                verbosity=-1,
            )
            if n_classes > 2:
                lgbm_params.update(objective="multiclass", num_class=n_classes)
            else:
                lgbm_params.update(objective="binary")

            models[name] = LGBMClassifier(**lgbm_params)
            continue

        fail(f"Unsupported model selection: {name}")

    return models


def evaluate_models(
    models: Dict[str, object],
    x_pre: pd.DataFrame,
    y_encoded: np.ndarray,
    preprocessor_steps: List[Tuple[str, object]],
    folds: int,
    seed: int,
    repeats: int = 1,
) -> pd.DataFrame:
    if repeats > 1:
        cv = RepeatedStratifiedKFold(
            n_splits=folds, n_repeats=repeats, random_state=seed
        )
    else:
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    scoring = {
        "accuracy": "accuracy",
        "macro_f1": make_scorer(f1_score, average="macro"),
    }
    # ROC-AUC is only well defined for binary tasks with predict_proba.
    is_binary = int(np.unique(y_encoded).shape[0]) == 2
    if is_binary:
        scoring["roc_auc"] = "roc_auc"

    rows = []
    for model_name, model in models.items():
        estimator = Pipeline([*preprocessor_steps, ("clf", model)])
        scores = cross_validate(
            estimator,
            x_pre,
            y_encoded,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        row = {
            "model": model_name,
            "accuracy_mean": float(np.mean(scores["test_accuracy"])),
            "accuracy_std": float(np.std(scores["test_accuracy"], ddof=0)),
            "macro_f1_mean": float(np.mean(scores["test_macro_f1"])),
            "macro_f1_std": float(np.std(scores["test_macro_f1"], ddof=0)),
        }
        if is_binary:
            row["roc_auc_mean"] = float(np.mean(scores["test_roc_auc"]))
            row["roc_auc_std"] = float(np.std(scores["test_roc_auc"], ddof=0))
        rows.append(row)

    results = pd.DataFrame(rows).sort_values(
        ["macro_f1_mean", "accuracy_mean"], ascending=False
    )
    results = results.reset_index(drop=True)
    return results


def extract_feature_importance(model: object, feature_names: Sequence[str]) -> pd.Series:
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        if coef.ndim == 1:
            importance = np.abs(coef)
        elif coef.shape[0] == 1:
            importance = np.abs(coef[0])
        else:
            importance = np.mean(np.abs(coef), axis=0)
    elif hasattr(model, "feature_importances_"):
        importance = np.asarray(model.feature_importances_)
    else:
        fail(
            "Best model does not expose coefficients/feature_importances_. "
            "Cannot generate top_features.csv."
        )

    if importance.shape[0] != len(feature_names):
        fail(
            "Feature importance length does not match processed feature count. "
            f"Expected {len(feature_names)}, got {importance.shape[0]}."
        )

    return pd.Series(importance, index=list(feature_names), dtype=float).sort_values(
        ascending=False
    )


def save_label_mapping(path: Path, encoder: LabelEncoder) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for idx, label in enumerate(encoder.classes_):
            handle.write(f"{label}\t{idx}\n")


def save_feature_list(path: Path, feature_names: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for feature in feature_names:
            handle.write(f"{feature}\n")


def run_pipeline(
    labels_df: pd.DataFrame,
    x_raw: pd.DataFrame,
    out_dir: Path,
    models_selection: str,
    folds: int,
    seed: int,
    engineered: bool,
    repeats: int = 1,
) -> None:
    labels_used, x_raw, y_labels, merged_dataset = merge_labels_and_features(
        labels_df=labels_df,
        features_raw=x_raw,
    )
    merged_dataset.to_csv(out_dir / "dataset_merged.csv", index=False)

    # Per-sample transforms only (safe pre-CV); cross-sample steps run in-fold.
    x_pre = pretransform_features(x_raw, engineered=engineered)
    preprocessor_steps = build_preprocessor(engineered=engineered)

    x_raw.to_csv(out_dir / "features_raw.csv")
    x_pre.to_csv(out_dir / "features_processed.csv")

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_labels.values)
    save_label_mapping(out_dir / "label_mapping.txt", label_encoder)

    n_classes = int(np.unique(y_encoded).shape[0])
    class_counts_encoded = pd.Series(y_encoded).value_counts().sort_values()
    smallest_class = int(class_counts_encoded.iloc[0])
    if smallest_class < folds:
        fail(
            "After label merge, class support is too small for requested folds. "
            f"Smallest class count: {smallest_class}; --folds: {folds}."
        )

    models = build_models(selection=models_selection, seed=seed, n_classes=n_classes)

    cv_label = "repeated stratified cross-validation" if repeats > 1 else "stratified cross-validation"
    print(f"Running {cv_label} (folds={folds}, repeats={repeats}) with in-fold preprocessing...")
    cv_results = evaluate_models(
        models=models,
        x_pre=x_pre,
        y_encoded=y_encoded,
        preprocessor_steps=preprocessor_steps,
        folds=folds,
        seed=seed,
        repeats=repeats,
    )
    cv_results.to_csv(out_dir / "cv_results.csv", index=False)

    best_model_name = str(cv_results.loc[0, "model"])
    # Refit the full pipeline (preprocessing + best model) on all data.
    best_pipeline = Pipeline([*preprocessor_steps, ("clf", models[best_model_name])])
    best_pipeline.fit(x_pre, y_encoded)

    best_model_dir = out_dir / "best_model"
    best_model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, best_model_dir / "model.joblib")
    joblib.dump(label_encoder, best_model_dir / "label_encoder.joblib")
    (best_model_dir / "model_name.txt").write_text(f"{best_model_name}\n", encoding="utf-8")

    # Feature names after in-fold variance filtering (map through the fitted mask).
    surviving = x_pre.columns[best_pipeline.named_steps["variance"].get_support()]
    feature_names = list(surviving)
    save_feature_list(out_dir / "feature_list.txt", feature_names)

    top_features = extract_feature_importance(
        best_pipeline.named_steps["clf"], feature_names
    ).head(10)
    top_features_df = top_features.reset_index()
    top_features_df.columns = ["feature", "importance"]
    top_features_df.insert(0, "model", best_model_name)
    top_features_df.to_csv(out_dir / "top_features.csv", index=False)

    print("Pipeline completed successfully.")
    print(f"Outputs written to: {out_dir.resolve()}")


def main() -> None:
    args = parse_args()

    labels_file = Path(args.labels)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.feature_matrix:
        feature_matrix_file = Path(args.feature_matrix)
        labels_df, features_raw = validate_feature_matrix(
            feature_matrix_file=feature_matrix_file,
            labels_file=labels_file,
            folds=args.folds,
        )
        print(f"Loading feature matrix from: {feature_matrix_file}")
        run_pipeline(
            labels_df=labels_df,
            x_raw=features_raw,
            out_dir=out_dir,
            models_selection=args.models,
            folds=args.folds,
            seed=args.seed,
            engineered=True,
            repeats=args.repeats,
        )
        return

    input_dir = Path(args.input)
    labels_df, sample_dirs, _overlap_ids = validate_inputs(
        input_dir=input_dir,
        labels_file=labels_file,
        folds=args.folds,
    )

    print("Loading per-sample gene_summary.tsv files...")
    features_raw = build_feature_matrix(sample_dirs=sample_dirs, feature_col=args.feature_col)
    run_pipeline(
        labels_df=labels_df,
        x_raw=features_raw,
        out_dir=out_dir,
        models_selection=args.models,
        folds=args.folds,
        seed=args.seed,
        engineered=False,
        repeats=args.repeats,
    )


if __name__ == "__main__":
    try:
        main()
    except RunnerError as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(1)
