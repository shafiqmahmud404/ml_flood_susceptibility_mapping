"""Figure 2 (revised): methodology flowchart -- preprocessing, tuning and thresholding inside the CV loop."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "outputs" / "revision" / "figures"


def box(ax, x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                facecolor=color, edgecolor="#333333", lw=1.0))
    ax.text(x + w / 2, y + h - 0.022, title, ha="center", va="top", fontsize=9.5, weight="bold")
    ax.text(x + w / 2, y + h - 0.058, body, ha="center", va="top", fontsize=7.6, linespacing=1.35)


def arrow(ax, a, b, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=12, lw=1.2, color="#333333", linestyle=ls))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 11.5), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    c_data, c_prep, c_cv, c_out = "#deebf7", "#e5f5e0", "#fff2cc", "#fde0dd"

    box(ax, 0.03, 0.83, 0.44, 0.15, "(i) Flood inventory",
        "Sentinel-1 VV, pre (9–18 Aug) vs post (19–28 Aug 2024)\nchange detection (Δσ⁰ > 2 dB) → 30 m flood map\n"
        "15,000 sample points → 14,959 after QC\n(4,098 flood, 27.4%; one sample per 30 m cell)", c_data)
    box(ax, 0.53, 0.83, 0.44, 0.15, "(i) Conditioning factors (13)",
        "SRTM 30 m: elevation, slope, aspect, curvature,\nTWI, SPI, HAND, drainage density, dist. to river\n"
        "Esri S2 LULC · Sentinel-2 NDVI · CHIRPS · OSM roads\nall aligned to one 30 m grid (EPSG:32646)", c_data)
    box(ax, 0.20, 0.67, 0.60, 0.12, "(ii) Label-free diagnostics (whole dataset, no target used)",
        "Spearman correlation & VIF (collinearity screen: all VIF < 3.2, no factor removed)\n"
        "Empirical variograms → block size (10 km) and buffer (3 km)", c_prep)
    arrow(ax, (0.25, 0.83), (0.40, 0.79))
    arrow(ax, (0.75, 0.83), (0.60, 0.79))

    # CV loop
    ax.add_patch(FancyBboxPatch((0.03, 0.22), 0.94, 0.41, boxstyle="round,pad=0.01,rounding_size=0.02",
                                facecolor="none", edgecolor="#b8860b", lw=1.6, linestyle="--"))
    ax.text(0.05, 0.615, "(iii) Outer loop: 10-fold spatial block CV (10 km blocks, 3 km buffer)  — repeated for each fold k",
            fontsize=9, weight="bold", color="#8a6d00")
    box(ax, 0.06, 0.43, 0.27, 0.16, "Training folds (9)",
        "fit on training data only:\nmedian / mode imputation\nLULC one-hot encoding\n(aspect as sin/cos)\nbalanced class weights", c_cv)
    box(ax, 0.365, 0.43, 0.27, 0.16, "Inner spatial CV (3 folds)",
        "randomised search (15 settings)\nobjective: average precision\n→ hyperparameters\nout-of-fold predictions\n→ decision threshold (max F1)", c_cv)
    box(ax, 0.67, 0.43, 0.27, 0.16, "Held-out fold k",
        "apply fitted preprocessing,\nmodel and threshold\n→ ROC-AUC, AP, F1, MCC,\nBA, precision, recall, Brier\n(never used for fitting)", c_cv)
    arrow(ax, (0.33, 0.51), (0.365, 0.51))
    arrow(ax, (0.635, 0.51), (0.67, 0.51))
    box(ax, 0.06, 0.25, 0.88, 0.14, "Models compared (identical pipeline)",
        "Decision Tree (baseline) · Random Forest · Extra Trees · AdaBoost · Gradient Boosting · HistGradientBoosting ·\n"
        "XGBoost · LightGBM · CatBoost\nReference protocols: random 10-fold CV and spatial CV with fixed hyperparameters (leakage gap);"
        " 5 / 20 km block sensitivity", c_cv)
    arrow(ax, (0.5, 0.67), (0.5, 0.635))

    box(ax, 0.03, 0.03, 0.44, 0.16, "(iv) Model selection & interpretation",
        "mean ± SD over 10 folds; Friedman + Nemenyi,\nWilcoxon signed-rank for the top two\n"
        "selection: highest mean AP (ties: lower SD)\nTreeSHAP on the final model", c_out)
    box(ax, 0.53, 0.03, 0.44, 0.16, "(v) Wall-to-wall susceptibility map",
        "final model tuned on all data (spatial CV),\npredicted for every 30 m pixel (no interpolation)\n"
        "Jenks classes · fold-model SD (uncertainty)\narea of applicability (Meyer & Pebesma 2021)", c_out)
    arrow(ax, (0.30, 0.22), (0.25, 0.19))
    arrow(ax, (0.70, 0.22), (0.75, 0.19))
    arrow(ax, (0.47, 0.11), (0.53, 0.11))
    fig.savefig(OUT / "fig2_flowchart.png", bbox_inches="tight")
    fig.savefig(OUT / "fig2_flowchart.jpg", bbox_inches="tight", pil_kwargs={"quality": 92})
    plt.close(fig)


if __name__ == "__main__":
    main()
