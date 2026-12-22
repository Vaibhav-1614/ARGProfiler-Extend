#!/usr/bin/env python3
"""Figures for the Frontiers manuscript (ARGProfiler-Extend, metagenome + isolate).

Frontiers specification: 300 dpi, single-column width 85 mm or double-column
180 mm, smallest text >= 8 pt at final size, panels labelled (A), (B), ...
All numbers are read from pipeline outputs; nothing is typed in by hand except
the historical animal-ID leakage accuracy (0.967) documented in the first paper.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent
META = ROOT / "pipelines" / "metagenome_PRJNA309291" / "output"
EVAL122 = ROOT / "output" / "isolate_eval"          # duplicated 122-record run
EVAL76 = ROOT / "output" / "isolate_eval_dedup"     # deduplicated 76-isolate run
FIG = ROOT / "frontiers_manuscript" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

MM = 1 / 25.4
W2 = 180 * MM   # double column
W1 = 85 * MM    # single column

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9,
    "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
})

BLUE, ORANGE, GREEN, RED, PURPLE, GREY = (
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#8C8C8C")
NAVY = "#1F3864"

CLASS_ORDER = ["tetracycline", "macrolide", "beta_lactam", "aminoglycoside",
               "other_or_unknown", "efflux", "fluoroquinolone", "trimethoprim",
               "phenicol", "sulfonamide", "glycopeptide"]

ANTIBIOTICS = ["amoxicillin_clavulanic_acid", "ceftriaxone", "cefoxitin", "ceftiofur",
               "chloramphenicol", "ampicillin", "nalidixic_acid",
               "trimethoprim_sulfamethoxazole", "tetracycline", "sulfisoxazole", "kanamycin"]
SHORT = {"amoxicillin_clavulanic_acid": "Amoxicillin/\nclavulanate", "ceftriaxone": "Ceftriaxone",
         "cefoxitin": "Cefoxitin", "ceftiofur": "Ceftiofur", "chloramphenicol": "Chloram-\nphenicol",
         "ampicillin": "Ampicillin", "nalidixic_acid": "Nalidixic\nacid",
         "trimethoprim_sulfamethoxazole": "Trimethoprim/\nsulfamethoxazole",
         "tetracycline": "Tetracycline", "sulfisoxazole": "Sulfisoxazole", "kanamycin": "Kanamycin"}
# Standard NARMS antimicrobial codes, defined in the figure captions.
CODE = {"amoxicillin_clavulanic_acid": "AMC", "ceftriaxone": "AXO", "cefoxitin": "FOX",
        "ceftiofur": "TIO", "chloramphenicol": "CHL", "ampicillin": "AMP", "nalidixic_acid": "NAL",
        "trimethoprim_sulfamethoxazole": "SXT", "tetracycline": "TET", "sulfisoxazole": "FIS",
        "kanamycin": "KAN"}


def save(fig, name):
    p = FIG / name
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {p}")


def panel(ax, letter):
    ax.text(-0.08, 1.06, f"({letter})", transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="bottom", ha="right")


# ----------------------------------------------------------------- Figure 1
def fig1_pipeline():
    fig, ax = plt.subplots(figsize=(W2, 110 * MM))
    ax.set_xlim(0, 180); ax.set_ylim(0, 110); ax.axis("off")

    def box(x, y, w, h, title, body, fc="#EFF3F9", ec=NAVY):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.8",
                                    fc=fc, ec=ec, lw=1.1))
        ax.text(x + w / 2, y + h - 4, title, ha="center", va="top", fontsize=8,
                fontweight="bold", color="#222222")
        ax.text(x + w / 2, y + h / 2 - 4, body, ha="center", va="center", fontsize=7,
                color="#333333", linespacing=1.25)

    def arrow(x0, y0, x1, y1, color=NAVY):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=9, lw=1.1, color=color,
                                     shrinkA=0, shrinkB=0))

    # Row 1: shared upstream (y 84-107)
    box(3, 84, 52, 23, "Input sequence", "shotgun metagenomes, or\nisolate reads / assemblies")
    box(63, 84, 52, 23, "ARGProfiler / KMA", "alignment to PanRes\n(14,000+ ARGs); .res, .mapstat")
    box(123, 84, 54, 23, "Bridge extraction", "\u226595% template coverage;\nfragment counts; drug class")
    arrow(55, 95.5, 63, 95.5); arrow(115, 95.5, 123, 95.5)

    # Row 2, left: branch A (y 42-66)
    ax.text(45, 77, "Branch A: longitudinal metagenomes\n(PRJNA309291, 30 animals)",
            fontsize=7.5, fontweight="bold", color=GREEN, va="top", ha="center", linespacing=1.2)
    box(3, 42, 40, 24, "Abundance features", "class totals, diversity;\ngene abundance (log1p)", fc="#E8F2EA", ec=GREEN)
    box(47, 42, 40, 24, "Design-aware labels", "animal \u00d7 timepoint;\npaired delta (post \u2212 pre)", fc="#E8F2EA", ec=GREEN)
    arrow(43, 54, 47, 54, GREEN)
    arrow(140, 84, 45, 78.5, GREEN)

    # Row 2, right: branch B
    ax.text(135, 77, "Branch B: phenotyped isolates\n(PRJNA266657, 76 genomes)",
            fontsize=7.5, fontweight="bold", color=PURPLE, va="top", ha="center", linespacing=1.2)
    box(93, 42, 40, 24, "Presence / absence", "one genome per row;\nabundance not used", fc="#EFEAF5", ec=PURPLE)
    box(137, 42, 40, 24, "Laboratory AST labels", "MIC \u2192 R/S (CLSI, NARMS);\nstrain deduplication", fc="#EFEAF5", ec=PURPLE)
    arrow(133, 54, 137, 54, PURPLE)
    arrow(160, 84, 135, 78.5, PURPLE)

    # Row 3: shared ML runner (y 3-31)
    box(30, 3, 120, 28, "Machine-learning runner",
        "in-fold variance filter and scaling; logistic regression, XGBoost, LightGBM;\n"
        "repeated stratified k-fold; permutation test;\nbalanced accuracy, ROC-AUC, confusion matrix",
        fc="#FDF3EC", ec=ORANGE)
    arrow(45, 42, 70, 31, ORANGE); arrow(135, 42, 110, 31, ORANGE)
    save(fig, "figure1.png")


# ----------------------------------------------------------------- Figure 2
def fig2_composition():
    feats = pd.read_csv(META / "arg_class_features.tsv", sep="\t")
    meta = pd.read_csv(META / "metadata_samples.csv")
    df = meta.merge(feats, on="sample_id", how="inner")
    df["order"] = pd.Categorical(df["group"] + "_" + df["timepoint"],
                                 ["treatment_pre", "treatment_post", "control_pre", "control_post"],
                                 ordered=True)
    df = df.sort_values(["order", "animal_id"]).reset_index(drop=True)
    cols = [f"class_{c}_count" for c in CLASS_ORDER if f"class_{c}_count" in df.columns]
    counts = df[cols].to_numpy(float)
    tot = counts.sum(1, keepdims=True); tot[tot == 0] = 1
    rel = counts / tot

    fig, ax = plt.subplots(figsize=(W2, 75 * MM))
    bottom = np.zeros(len(df)); cmap = plt.get_cmap("tab20")
    for i, c in enumerate(cols):
        ax.bar(range(len(df)), rel[:, i], bottom=bottom, color=cmap(i), width=1.0,
               label=c.replace("class_", "").replace("_count", "").replace("_", " "))
        bottom += rel[:, i]
    bounds = df["order"].value_counts().reindex(
        ["treatment_pre", "treatment_post", "control_pre", "control_post"]).cumsum()
    for b in bounds[:-1]:
        ax.axvline(b - 0.5, color="black", lw=1)
    mids = np.concatenate([[0], bounds.to_numpy()[:-1]]) + bounds.to_numpy() / 2 - \
        np.concatenate([[0], bounds.to_numpy()[:-1]]) / 2
    for m, lab in zip(mids, ["Treatment, pre", "Treatment, post", "Control, pre", "Control, post"]):
        ax.text(m, 1.02, lab, ha="center", va="bottom", fontsize=8)
    ax.set_xlim(-0.5, len(df) - 0.5); ax.set_ylim(0, 1)
    ax.set_ylabel("Relative drug-class abundance"); ax.set_xlabel("Metagenome samples (n = 60)")
    ax.set_xticks([])
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.10), frameon=False)
    save(fig, "figure2.png")


# ----------------------------------------------------------------- Figure 3
def fig3_schemes():
    schemes = [("Flat\n(60 runs)", "corrected_flat"), ("Post-only\n(30)", "corrected_post_only"),
               ("Delta +\nclass (30)", "corrected_delta_class"),
               ("Delta +\ngene (30)", "corrected_delta_gene"),
               ("Combined\ndelta (30)", "corrected_combined_delta")]
    rows = []
    for lab, folder in schemes:
        d = pd.read_csv(META / folder / "cv_results.csv")
        b = d.sort_values(["macro_f1_mean", "accuracy_mean"], ascending=False).iloc[0]
        rows.append((lab, b))
    x = np.arange(len(rows)); w = 0.27
    fig, ax = plt.subplots(figsize=(W1 * 1.6, 65 * MM))
    for k, (key, lab, col) in enumerate([("accuracy", "Accuracy", BLUE),
                                         ("macro_f1", "Macro-F1", ORANGE),
                                         ("roc_auc", "ROC-AUC", GREEN)]):
        vals = [r[f"{key}_mean"] for _, r in rows]; errs = [r[f"{key}_std"] for _, r in rows]
        ax.bar(x + (k - 1) * w, vals, w, yerr=errs, capsize=2.5, label=lab, color=col,
               error_kw=dict(lw=0.8))
    ax.axhline(0.5, ls="--", color=GREY, lw=0.9); ax.text(4.52, 0.515, "chance", fontsize=7.5, color=GREY, ha="right")
    ax.set_xticks(x); ax.set_xticklabels([l for l, _ in rows])
    ax.set_ylim(0, 1.05); ax.set_ylabel("Cross-validated score (mean \u00b1 SD)")
    ax.legend(loc="upper center", frameon=False, ncol=3, bbox_to_anchor=(0.5, 1.14))
    save(fig, "figure3.png")


# ----------------------------------------------------------------- Figure 4
def fig4_prepost():
    meta = pd.read_csv(META / "metadata_samples.csv")
    cls = pd.read_csv(META / "arg_class_features.tsv", sep="\t")[["sample_id", "total_ARG_hits"]]
    eng = pd.read_csv(META / "arg_class_features_engineered.tsv", sep="\t")[["sample_id", "shannon_diversity"]]
    df = meta.merge(cls, on="sample_id").merge(eng, on="sample_id")
    colors = {"treatment": RED, "control": BLUE}
    fig, axes = plt.subplots(1, 2, figsize=(W2, 65 * MM))
    for ax, (m, title), letter in zip(axes, [("total_ARG_hits", "Total ARG burden (fragments)"),
                                             ("shannon_diversity", "Shannon diversity of drug classes")],
                                      "AB"):
        for _, g in df.groupby("animal_id"):
            g = g.set_index("timepoint")
            if "pre" in g.index and "post" in g.index:
                ax.plot([0, 1], [g.loc["pre", m], g.loc["post", m]], color=colors[g.loc["pre", "group"]],
                        alpha=0.55, marker="o", ms=2.5, lw=1)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pre (arrival)", "Post (exit)"]); ax.set_xlim(-0.2, 1.2)
        ax.set_ylabel(title); panel(ax, letter)
    axes[0].legend(handles=[plt.Line2D([0], [0], color=RED, label="Treatment (n = 15)"),
                            plt.Line2D([0], [0], color=BLUE, label="Control (n = 15)")], frameon=False)
    save(fig, "figure4.png")


# ----------------------------------------------------------------- Figure 5
def fig5_importance():
    cls = pd.read_csv(META / "ml_results_delta_class" / "top_features.csv")
    gene = pd.read_csv(META / "ml_results_delta_gene" / "top_features.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W2, 65 * MM))
    for ax, d, title, col, letter in [(axes[0], cls, "Class-level delta model", GREEN, "A"),
                                      (axes[1], gene, "Gene-level delta model", PURPLE, "B")]:
        d = d.sort_values("importance")
        names = d["feature"].astype(str).str.replace("_v1.0.1", "", regex=False).str.replace("_", " ")
        ax.barh(names, d["importance"], color=col)
        ax.set_title(title); ax.set_xlabel("|logistic-regression coefficient|"); panel(ax, letter)
    fig.tight_layout(w_pad=2.5)
    save(fig, "figure5.png")


# ----------------------------------------------------------------- Figure 6
def fig6_isolates():
    dist = pd.read_csv(EVAL76 / "class_distribution.csv")
    best = pd.read_csv(EVAL76 / "best_model_dedup.csv")
    order = {a: i for i, a in enumerate(ANTIBIOTICS)}
    dist = dist.sort_values("antibiotic", key=lambda s: s.map(order)).reset_index(drop=True)

    fig = plt.figure(figsize=(W2, 120 * MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.65, wspace=0.3)

    # (A) class distribution
    ax = fig.add_subplot(gs[0, :])
    x = np.arange(len(dist))
    ax.bar(x, dist["resistant"], color=RED, label="Resistant")
    ax.bar(x, dist["susceptible"], bottom=dist["resistant"], color=BLUE, label="Susceptible")
    for i, r in dist.iterrows():
        ax.text(i, r["n"] + 1.5, f"{int(r['resistant'])} / {int(r['susceptible'])}", ha="center", fontsize=7.5)
    first_bad = int(np.argmax(~dist["evaluable"].to_numpy()))
    ax.axvline(first_bad - 0.5, color=GREY, ls=":", lw=1)
    ax.text(first_bad - 0.35, 99, "minority class < 15: not evaluated", fontsize=7, color=GREY, va="top")
    ax.set_xticks(x); ax.set_xticklabels([CODE[a] for a in dist["antibiotic"]])
    ax.set_ylabel("Isolates"); ax.set_ylim(0, 102)
    ax.legend(frameon=False, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.16)); panel(ax, "A")

    # (B) balanced accuracy & AUC
    ax = fig.add_subplot(gs[1, 0])
    best = best.sort_values("antibiotic", key=lambda s: s.map(order)).reset_index(drop=True)
    xb = np.arange(len(best)); w = 0.38
    ax.bar(xb - w / 2, best["balanced_accuracy_mean"], w, yerr=best["balanced_accuracy_std"],
           capsize=2, color=ORANGE, label="Balanced accuracy", error_kw=dict(lw=0.8))
    ax.bar(xb + w / 2, best["roc_auc_mean"], w, yerr=best["roc_auc_std"], capsize=2,
           color=GREEN, label="ROC-AUC", error_kw=dict(lw=0.8))
    ax.axhline(0.5, ls="--", color=GREY, lw=0.9)
    ax.set_xticks(xb); ax.set_xticklabels([CODE[a] for a in best["antibiotic"]])
    ax.set_ylim(0, 1.12); ax.set_ylabel("Score (mean \u00b1 SD)")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, 1.02)); panel(ax, "B")

    # (C) recall vs specificity
    ax = fig.add_subplot(gs[1, 1])
    offsets = {"ampicillin": (6, -3), "chloramphenicol": (6, -3), "nalidixic_acid": (6, -3),
               "amoxicillin_clavulanic_acid": (-6, 8), "ceftriaxone": (6, 4),
               "cefoxitin": (6, -9), "ceftiofur": (-24, -10)}
    for _, r in best.iterrows():
        col = PURPLE if r["model"] == "xgb" else BLUE
        ax.scatter(r["specificity_mean"], r["recall_mean"], s=38, color=col, zorder=3)
        ax.annotate(CODE[r["antibiotic"]], (r["specificity_mean"], r["recall_mean"]),
                    textcoords="offset points", xytext=offsets[r["antibiotic"]], fontsize=7.5)
    ax.plot([0, 1], [1, 0], ls=":", color=GREY, lw=0.8)
    ax.set_xlim(0.45, 1.02); ax.set_ylim(0.25, 1.02)
    ax.set_xlabel("Specificity (susceptible recall)"); ax.set_ylabel("Sensitivity (resistant recall)")
    ax.legend(handles=[plt.Line2D([0], [0], marker="o", ls="", color=PURPLE, label="XGBoost"),
                       plt.Line2D([0], [0], marker="o", ls="", color=BLUE, label="Logistic regression")],
              frameon=False, loc="lower left", fontsize=7.5)
    panel(ax, "C")
    save(fig, "figure6.png")


# ----------------------------------------------------------------- Figure 7
def fig7_leakage():
    corr = pd.read_csv(META / "corrected_delta_gene" / "cv_results.csv")
    corr_acc = corr.sort_values(["macro_f1_mean", "accuracy_mean"], ascending=False).iloc[0]["accuracy_mean"]
    dup = pd.read_csv(EVAL122 / "best_model_combined.csv").set_index("antibiotic")
    ded = pd.read_csv(EVAL76 / "best_model_dedup.csv").set_index("antibiotic")
    shared = [a for a in ANTIBIOTICS if a in dup.index and a in ded.index]

    fig, axes = plt.subplots(1, 2, figsize=(W2, 68 * MM), gridspec_kw=dict(width_ratios=[1, 2.3]))
    ax = axes[0]
    bars = ax.bar(["Animal ID\nincluded", "Animal ID\nremoved"], [0.967, corr_acc], color=[RED, BLUE], width=0.6)
    for b, v in zip(bars, [0.967, corr_acc]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.08); ax.set_ylabel("Accuracy (gene-delta model)")
    ax.set_title("Identifier leakage\n(metagenome branch)", fontsize=8.5); panel(ax, "A")

    ax = axes[1]
    x = np.arange(len(shared)); w = 0.2
    ax.bar(x - 1.5 * w, dup.loc[shared, "balanced_accuracy_mean"], w, color=RED, alpha=0.55, label="Bal. accuracy, 122 records")
    ax.bar(x - 0.5 * w, ded.loc[shared, "balanced_accuracy_mean"], w, color=RED, label="Bal. accuracy, 76 isolates")
    ax.bar(x + 0.5 * w, dup.loc[shared, "roc_auc_mean"], w, color=GREEN, alpha=0.55, label="ROC-AUC, 122 records")
    ax.bar(x + 1.5 * w, ded.loc[shared, "roc_auc_mean"], w, color=GREEN, label="ROC-AUC, 76 isolates")
    ax.axhline(0.5, ls="--", color=GREY, lw=0.9)
    ax.set_xticks(x); ax.set_xticklabels([CODE[a] for a in shared])
    ax.set_ylim(0, 1.08); ax.legend(frameon=False, ncol=2, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    ax.set_title("Duplicate-record leakage (isolate branch)", fontsize=8.5, pad=28); panel(ax, "B")
    save(fig, "figure7.png")


if __name__ == "__main__":
    print("Building Frontiers figures...")
    for fn in [fig1_pipeline, fig2_composition, fig3_schemes, fig4_prepost,
               fig5_importance, fig6_isolates, fig7_leakage]:
        fn()
    print("Done.")
