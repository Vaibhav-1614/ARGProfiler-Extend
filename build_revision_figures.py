#!/usr/bin/env python3
"""Revised figures for revision 1 (Figures 2, 3, 4, 6 and 7).

Reads only pipeline outputs and the CSV files written by revision_analyses.py.
Revised files are written next to the originals with the suffix _R1.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_frontiers_figures import (ANTIBIOTICS, BLUE, CLASS_ORDER, CODE, EVAL76, GREEN, GREY, META, MM,
                                     ORANGE, PURPLE, RED, ROOT, W2, panel, save)

REV = ROOT / "output" / "revision"
DRUGS7 = ANTIBIOTICS[:7]


def fig2_composition():
    feats = pd.read_csv(META / "arg_class_features.tsv", sep="\t")
    meta = pd.read_csv(META / "metadata_samples.csv")
    df = meta.merge(feats, on="sample_id", how="inner")
    order = ["treatment_pre", "treatment_post", "control_pre", "control_post"]
    df["order"] = pd.Categorical(df["group"] + "_" + df["timepoint"], order, ordered=True)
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
    bounds = df["order"].value_counts().reindex(order).cumsum().to_numpy()
    starts = np.concatenate([[0], bounds[:-1]])
    for b in bounds[:-1]:
        ax.axvline(b - 0.5, color="black", lw=1)
    for s, e, lab in zip(starts, bounds, ["Treated pen, day 1", "Treated pen, day 11",
                                          "Untreated pen, day 1", "Untreated pen, day 11"]):
        ax.text((s + e) / 2 - 0.5, 1.02, lab, ha="center", va="bottom", fontsize=8)
    ax.set_xlim(-0.5, len(df) - 0.5); ax.set_ylim(0, 1)
    ax.set_ylabel("Relative drug-class abundance"); ax.set_xlabel("Metagenome samples (n = 60)")
    ax.set_xticks([])
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.10), frameon=False)
    save(fig, "figure2_R1.png")


def fig3_schemes():
    s = pd.read_csv(REV / "M3_scheme_summary.csv")
    s = s[s.model == "Logistic regression"].set_index("scheme")
    units = [("all runs (day 1 + day 11), 60 runs", "All runs\n(60 runs)"),
             ("day 1 only (before treatment)", "Day 1\n(30 runs)"),
             ("day 11 only", "Day 11\n(30 runs)"),
             ("paired change (day 11 - day 1)", "Paired change\n(30 animals)")]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 70 * MM), sharey=True)
    for ax, level, letter in zip(axes, ["Class-level", "Gene-level"], "AB"):
        x = np.arange(len(units)); w = 0.27
        for k, (key, lab, col) in enumerate([("accuracy", "Accuracy", BLUE), ("macro_f1", "Macro-F1", ORANGE),
                                             ("roc_auc", "ROC-AUC", GREEN)]):
            vals = [s.loc[f"{level} | {u}", f"{key}_mean"] for u, _ in units]
            errs = [s.loc[f"{level} | {u}", f"{key}_sd"] for u, _ in units]
            ax.bar(x + (k - 1) * w, vals, w, yerr=errs, capsize=2.5, label=lab, color=col, error_kw=dict(lw=0.8))
        ax.axhline(0.5, ls="--", color=GREY, lw=0.9)
        ax.set_xticks(x); ax.set_xticklabels([l for _, l in units], fontsize=7)
        ax.set_ylim(0, 1.08); ax.set_title(f"{level} features")
        ax.text(0.0, 1.04, f"({letter})", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    axes[0].set_ylabel("Score (mean \u00b1 SD over folds)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", frameon=False, ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(w_pad=1.5)
    save(fig, "figure3_R1.png")


def fig4_prepost():
    d = pd.read_csv(REV / "M1_depth_per_run.csv", dtype={"animal_id": str})
    meta = pd.read_csv(META / "metadata_samples.csv")
    eng = pd.read_csv(META / "arg_class_features_engineered.tsv", sep="\t")[["sample_id", "shannon_diversity"]]
    d = d.merge(eng, left_on="run", right_on="sample_id")
    d["fragments_millions"] = d["fragments_total"] / 1e6
    colors = {"treatment": RED, "control": BLUE}
    panels = [("fragments_millions", "Sequenced fragments (millions)"),
              ("arg_fragments", "ARG fragments (count)"),
              ("arg_per_million", "ARG fragments per million\nsequenced fragments"),
              ("shannon_diversity", "Shannon diversity of drug classes")]
    fig, axes = plt.subplots(1, 4, figsize=(W2, 62 * MM))
    for ax, (m, title), letter in zip(axes, panels, "ABCD"):
        for _, g in d.groupby("animal_id"):
            g = g.set_index("day")
            ax.plot([0, 1], [g.loc["day1", m], g.loc["day11", m]], color=colors[g.loc["day1", "group"]],
                    alpha=0.55, marker="o", ms=2.2, lw=0.9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Day 1", "Day 11"]); ax.set_xlim(-0.25, 1.25)
        ax.set_ylabel(title, fontsize=7.5); ax.tick_params(labelsize=7)
        ax.text(-0.02, 1.05, f"({letter})", transform=ax.transAxes, fontsize=10, fontweight="bold",
                va="bottom", ha="right")
    fig.legend(handles=[plt.Line2D([0], [0], color=RED, label="Treated pen (n = 15)"),
                        plt.Line2D([0], [0], color=BLUE, label="Untreated pen (n = 15)")],
               frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(w_pad=1.0)
    save(fig, "figure4_R1.png")


def fig6_isolates():
    dist = pd.read_csv(EVAL76 / "class_distribution.csv")
    nest = pd.read_csv(REV / "I2_isolate_nested_cv.csv")
    order = {a: i for i, a in enumerate(ANTIBIOTICS)}
    dist = dist.sort_values("antibiotic", key=lambda s: s.map(order)).reset_index(drop=True)
    nest = nest.sort_values("antibiotic", key=lambda s: s.map(order)).reset_index(drop=True)

    fig = plt.figure(figsize=(W2, 120 * MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.65, wspace=0.3)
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

    ax = fig.add_subplot(gs[1, 0])
    xb = np.arange(len(nest)); w = 0.38
    ax.bar(xb - w / 2, nest["balanced_accuracy_mean"], w, yerr=nest["balanced_accuracy_sd"], capsize=2,
           color=ORANGE, label="Balanced accuracy", error_kw=dict(lw=0.8))
    ax.bar(xb + w / 2, nest["roc_auc_mean"], w, yerr=nest["roc_auc_sd"], capsize=2, color=GREEN,
           label="ROC-AUC", error_kw=dict(lw=0.8))
    ax.axhline(0.5, ls="--", color=GREY, lw=0.9)
    ax.set_xticks(xb); ax.set_xticklabels([CODE[a] for a in nest["antibiotic"]])
    ax.set_ylim(0, 1.12); ax.set_ylabel("Score (mean \u00b1 SD)")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, 1.02))
    ax.text(-0.2, 1.06, "(B)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")

    ax = fig.add_subplot(gs[1, 1])
    offsets = {"ampicillin": (6, -3), "chloramphenicol": (6, -3), "nalidixic_acid": (6, -3),
               "amoxicillin_clavulanic_acid": (-6, 8), "ceftriaxone": (6, 4), "cefoxitin": (6, -9),
               "ceftiofur": (-24, -10)}
    for _, r in nest.iterrows():
        col = PURPLE if r["selected_XGBoost"] >= r["selected_Logistic regression"] else BLUE
        ax.scatter(r["specificity_mean"], r["sensitivity_mean"], s=38, color=col, zorder=3)
        ax.annotate(CODE[r["antibiotic"]], (r["specificity_mean"], r["sensitivity_mean"]),
                    textcoords="offset points", xytext=offsets[r["antibiotic"]], fontsize=7.5)
    ax.set_xlim(0.45, 1.02); ax.set_ylim(0.25, 1.02)
    ax.set_xlabel("Specificity (susceptible recall)"); ax.set_ylabel("Sensitivity (resistant recall)")
    ax.legend(handles=[plt.Line2D([0], [0], marker="o", ls="", color=PURPLE, label="XGBoost selected in most folds"),
                       plt.Line2D([0], [0], marker="o", ls="", color=BLUE, label="Logistic regression selected in most folds")],
              frameon=False, loc="lower left", fontsize=6.5, bbox_to_anchor=(0.0, 0.10))
    ax.text(-0.2, 1.06, "(C)", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    save(fig, "figure6_R1.png")


def fig7_leakage():
    corr = pd.read_csv(META / "corrected_delta_gene" / "cv_results.csv")
    corr_acc = corr.sort_values(["macro_f1_mean", "accuracy_mean"], ascending=False).iloc[0]["accuracy_mean"]
    s = pd.read_csv(REV / "I3_record_vs_strain_split.csv")

    fig, axes = plt.subplots(1, 3, figsize=(W2, 70 * MM), gridspec_kw=dict(width_ratios=[1, 2, 2]))
    ax = axes[0]
    bars = ax.bar(["Animal ID\nincluded", "Animal ID\nremoved"], [0.967, corr_acc], color=[RED, BLUE], width=0.6)
    for b, v in zip(bars, [0.967, corr_acc]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.12); ax.set_ylabel("Accuracy (paired gene-level model)")
    ax.set_title("Identifier leakage", fontsize=8.5); panel(ax, "A")

    for ax, model, letter in zip(axes[1:], ["XGBoost", "Logistic regression"], "BC"):
        d = s[s.model == model].set_index(["antibiotic", "split"])
        x = np.arange(len(DRUGS7)); w = 0.2
        get = lambda split, col: [d.loc[(a, split), col] for a in DRUGS7]
        ax.bar(x - 1.5 * w, get("by record", "balanced_accuracy_mean"), w, color=RED, alpha=0.5, label="Bal. accuracy, split by record")
        ax.bar(x - 0.5 * w, get("by strain", "balanced_accuracy_mean"), w, color=RED, label="Bal. accuracy, split by strain")
        ax.bar(x + 0.5 * w, get("by record", "roc_auc_mean"), w, color=GREEN, alpha=0.5, label="ROC-AUC, split by record")
        ax.bar(x + 1.5 * w, get("by strain", "roc_auc_mean"), w, color=GREEN, label="ROC-AUC, split by strain")
        ax.axhline(0.5, ls="--", color=GREY, lw=0.9)
        ax.set_xticks(x); ax.set_xticklabels([CODE[a] for a in DRUGS7], fontsize=7)
        ax.set_ylim(0, 1.12); ax.set_title(f"Duplicate records, {model}", fontsize=8.5); panel(ax, letter)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(0.6, -0.06))
    fig.tight_layout(w_pad=1.2)
    save(fig, "figure7_R1.png")


def fig1_pipeline():
    """Pipeline diagram with the revised wording (day 1 / day 11, grouped folds, nested selection)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    navy = "#1F3864"
    fig, ax = plt.subplots(figsize=(W2, 110 * MM))
    ax.set_xlim(0, 180); ax.set_ylim(0, 110); ax.axis("off")

    def box(x, y, w, h, title, body, fc="#EFF3F9", ec=navy, tsize=8.0, bsize=7.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.8", fc=fc, ec=ec, lw=1.1))
        ax.text(x + w / 2, y + h - 4, title, ha="center", va="top", fontsize=tsize,
                fontweight="bold", color="#222222")
        ax.text(x + w / 2, y + h / 2 - 4, body, ha="center", va="center", fontsize=bsize,
                color="#333333", linespacing=1.25)

    def arrow(x0, y0, x1, y1, color=navy):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                                     lw=1.1, color=color, shrinkA=0, shrinkB=0))

    box(3, 84, 52, 23, "Input sequence", "shotgun metagenomes, or\nisolate reads / assemblies")
    box(63, 84, 52, 23, "ARGProfiler / KMA", "alignment to PanRes\n(14,078 ARGs); .res, .mapstat")
    box(123, 84, 54, 23, "Bridge extraction", "\u226595% template coverage;\nfragment counts; drug class")
    arrow(55, 95.5, 63, 95.5); arrow(115, 95.5, 123, 95.5)

    ax.text(45, 77, "Branch A: longitudinal metagenomes\n(PRJNA309291, 30 animals)",
            fontsize=7.5, fontweight="bold", color=GREEN, va="top", ha="center", linespacing=1.2)
    box(3, 42, 40, 24, "Abundance features", "class totals, diversity;\ngene abundance (log1p)",
        fc="#E8F2EA", ec=GREEN, tsize=7, bsize=6.3)
    box(47, 42, 40, 24, "Design-aware labels", "animal \u00d7 sampling day;\npaired change\n(day 11 \u2212 day 1)",
        fc="#E8F2EA", ec=GREEN, tsize=7, bsize=6.3)
    arrow(43, 54, 47, 54, GREEN)
    arrow(140, 84, 45, 78.5, GREEN)

    ax.text(135, 77, "Branch B: phenotyped isolates\n(PRJNA266657, 76 strains)",
            fontsize=7.5, fontweight="bold", color=PURPLE, va="top", ha="center", linespacing=1.2)
    box(93, 42, 40, 24, "Presence / absence", "one genome per row;\nabundance not used",
        fc="#EFEAF5", ec=PURPLE, tsize=7, bsize=6.3)
    box(137, 42, 40, 24, "Laboratory AST labels", "MIC \u2192 R/S (CLSI, NARMS);\nstrain deduplication",
        fc="#EFEAF5", ec=PURPLE, tsize=7, bsize=6.3)
    arrow(133, 54, 137, 54, PURPLE)
    arrow(160, 84, 135, 78.5, PURPLE)

    box(30, 3, 120, 28, "Machine-learning runner",
        "in-fold variance filter and scaling; logistic regression, XGBoost, LightGBM;\n"
        "repeated stratified k-fold grouped by animal or strain;\n"
        "classifier chosen in training folds; permutation test;\n"
        "balanced accuracy, ROC-AUC, confusion matrix",
        fc="#FDF3EC", ec=ORANGE, bsize=6.6)
    arrow(45, 42, 70, 31, ORANGE); arrow(135, 42, 110, 31, ORANGE)
    save(fig, "figure1_R1.png")


if __name__ == "__main__":
    for fn in [fig1_pipeline, fig2_composition, fig3_schemes, fig4_prepost, fig6_isolates, fig7_leakage]:
        fn()
