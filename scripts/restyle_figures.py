"""Restyle the generated figures after Kumar et al. (2026, Environ Earth Sci 85:168):
five-class spectral ramp for susceptibility (very low red -> very high blue), coolwarm-graded importance bars
with value labels, and matplotlib's tab10 categorical colours for model/protocol comparisons."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
REV = ROOT / "outputs" / "revision"
FIG = REV / "figures"
SHAP = REV / "shap" / "extra_trees"
SPECTRAL5 = ["#d73027", "#fc8d59", "#fee08b", "#66bd63", "#2b5aa8"]   # very low -> very high
TAB10 = ["#1f77b4", "#ff7f0e", "#2ca02c"]


def style(ax, title):
    ax.set_title(title, fontsize=11, weight="bold")
    for s in ax.spines.values():
        s.set_color("#1b2a4a"); s.set_linewidth(1.0)


def importance_bars(path):
    agg = pd.read_csv(SHAP / "shap_importance_aggregated.csv").iloc[::-1]
    v = agg.mean_abs_shap.to_numpy()
    cmap = plt.get_cmap("coolwarm")
    rank = (np.argsort(np.argsort(v)) / (len(v) - 1)) * 0.9 + 0.05
    fig, ax = plt.subplots(figsize=(7, 5.6), dpi=300)
    ax.barh(agg.label, v, color=cmap(rank), edgecolor="#1b2a4a", linewidth=0.5)
    for y, val in enumerate(v):
        ax.text(val + v.max() * 0.015, y, f"{val:.3f}", va="center", fontsize=8, weight="bold")
    ax.set_xlim(0, v.max() * 1.15)
    ax.set_xlabel("Mean |SHAP| value (LULC classes summed)", weight="bold")
    ax.set_ylabel("Features", weight="bold")
    style(ax, "Extra Trees – SHAP feature importance")
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def lulc_bars(path):
    t = pd.read_csv(SHAP / "shap_lulc_by_class.csv").sort_values("mean")
    cmap = plt.get_cmap("coolwarm")
    lim = np.abs(t["mean"]).max()
    fig, ax = plt.subplots(figsize=(7, 4), dpi=300)
    ax.barh(t["class"], t["mean"], color=cmap(0.5 + 0.45 * t["mean"] / lim), edgecolor="#1b2a4a", linewidth=0.5)
    for y, (val, n) in enumerate(zip(t["mean"], t["count"])):
        ax.text(val + (0.006 if val >= 0 else -0.006), y, f"{val:+.3f}  (n = {n})", va="center",
                ha="left" if val >= 0 else "right", fontsize=8)
    ax.axvline(0, color="#1b2a4a", lw=0.8)
    ax.set_xlim(-lim * 2.3, lim * 2.0)
    ax.set_xlabel("Mean total SHAP contribution of LULC", weight="bold")
    style(ax, "Land-cover effect on predicted flood probability")
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def beeswarm(path):
    """Same model, same 3,000 samples (seed 42) as final_model_and_map.py; shorter axis label so nothing is clipped."""
    import importlib.util
    import joblib
    import shap
    sys.path.insert(0, str(ROOT))
    from src.dataset_v2 import FEATURES, load_points, pretty_name
    spec = importlib.util.spec_from_file_location("fm", ROOT / "scripts" / "final_model_and_map.py")
    fm = importlib.util.module_from_spec(spec); sys.argv = ["x"]; spec.loader.exec_module(fm)
    frame, _ = load_points()
    X = frame[FEATURES]
    rng = np.random.default_rng(42)
    sample = X.iloc[rng.choice(len(X), size=3000, replace=False)].reset_index(drop=True)
    model = joblib.load(ROOT / "outputs" / "models" / "final_extra_trees.joblib")
    values, data = fm.shap_values_for(model, sample)
    shap.summary_plot(values, data.to_numpy(dtype=float), feature_names=[pretty_name(c) for c in data.columns],
                      show=False, plot_size=(9, 7), max_display=20, cmap=plt.get_cmap("coolwarm"))
    plt.xlabel("SHAP value (change in predicted flood probability)", fontsize=11, weight="bold")
    plt.title("Extra Trees – SHAP summary (n = 3,000 samples)", fontsize=12, weight="bold")
    plt.tight_layout(); plt.savefig(path, dpi=300, bbox_inches="tight"); plt.close()


def fig6():
    beeswarm(FIG / "fig6a_summary.png")
    importance_bars(FIG / "fig6b_importance.png"); lulc_bars(FIG / "fig6c_lulc.png")
    a, b, c = (mpimg.imread(p) for p in (FIG / "fig6a_summary.png", FIG / "fig6b_importance.png", FIG / "fig6c_lulc.png"))
    fig = plt.figure(figsize=(14, 17), dpi=300)
    g = fig.add_gridspec(2, 2, height_ratios=[a.shape[0] / a.shape[1] * 2, b.shape[0] / b.shape[1]])
    for spec, img, lab in ((g[0, :], a, "(a)"), (g[1, 0], b, "(b)"), (g[1, 1], c, "(c)")):
        ax = fig.add_subplot(spec); ax.imshow(img); ax.axis("off")
        ax.set_title(lab, loc="left", fontsize=13, weight="bold")
    fig.tight_layout(); fig.savefig(FIG / "fig6_shap.jpg", bbox_inches="tight", pil_kwargs={"quality": 92})
    plt.close(fig)


def main():
    import make_results_figures as mrf
    import summarize_cv as sc
    mrf.CLASS_COLORS = SPECTRAL5
    num = pd.read_csv(REV / "tables" / "cv_mean_sd_numeric.csv")
    sc.plot_model_comparison.__globals__["colors_override"] = TAB10
    sc.plot_model_comparison(num, ["random", "spatial_10km", sc.HEADLINE],
                             {"random": "Random 10-fold CV (fixed hyperparameters)",
                              "spatial_10km": "Spatial 10-fold CV (fixed hyperparameters)",
                              sc.HEADLINE: "Spatial 10-fold CV (nested tuning)"},
                             FIG / "fig5_model_comparison.png")
    fig6()
    mrf.fig8("extra_trees")
    print("restyled Figs 5, 6, 8")


if __name__ == "__main__":
    main()
