"""Summarise the revision CV runs: tables (mean +/- SD), statistics, and figures."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from osgeo import gdal, ogr
from scipy import stats
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.cv_benchmark import block_ids  # noqa: E402
from src.dataset_v2 import STACK_DIR, TARGET, XY, load_points  # noqa: E402

REVISION = PROJECT_ROOT / "outputs" / "revision"
TABLES = PROJECT_ROOT / "outputs" / "revision" / "tables"
FIGURES = PROJECT_ROOT / "outputs" / "revision" / "figures"
BOUNDARY = PROJECT_ROOT / "data" / "boundary" / "NK_Feni_Lakshmipur.shp"
HEADLINE = "nested_10km"
METRICS = ["roc_auc", "average_precision", "f1", "mcc", "balanced_accuracy", "precision", "recall", "accuracy", "brier_score"]
LABELS = {"roc_auc": "ROC-AUC", "average_precision": "Average precision", "f1": "F1-score", "mcc": "MCC",
          "balanced_accuracy": "Balanced accuracy", "precision": "Precision", "recall": "Recall",
          "accuracy": "Accuracy", "brier_score": "Brier score"}
# Nemenyi critical values q_0.05 (Demsar 2006), indexed by number of classifiers
Q_ALPHA_05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def load_fold_metrics() -> pd.DataFrame:
    return pd.concat([pd.read_csv(p) for p in sorted(REVISION.glob("cv*/fold_metrics.csv"))], ignore_index=True)


def fold_file(tag: str) -> Path:
    return next(REVISION.glob(f"cv*/folds_{tag}.csv"))


def mean_sd_table(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby(["tag", "model"])[METRICS]
    mean, sd = grouped.mean(), grouped.std(ddof=1)
    out = mean.copy()
    for metric in METRICS:
        out[metric] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(mean[metric], sd[metric])]
    out = out.reset_index()
    numeric = mean.add_suffix("_mean").join(sd.add_suffix("_sd")).reset_index()
    return out, numeric


def friedman_nemenyi(frame: pd.DataFrame, metric: str) -> dict:
    wide = frame.pivot(index="fold", columns="model", values=metric)
    stat, p = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
    ranks = wide.rank(axis=1, ascending=False).mean().sort_values()
    k, n = wide.shape[1], wide.shape[0]
    cd = Q_ALPHA_05[k] * np.sqrt(k * (k + 1) / (6 * n))
    return {"metric": metric, "chi2": float(stat), "p_value": float(p), "critical_difference": float(cd),
            "mean_ranks": {m: float(r) for m, r in ranks.items()}}


def wilcoxon_pair(frame: pd.DataFrame, a: str, b: str, metric: str) -> dict:
    wide = frame.pivot(index="fold", columns="model", values=metric)
    diff = wide[a] - wide[b]
    res = stats.wilcoxon(wide[a], wide[b])
    return {"metric": metric, "model_a": a, "model_b": b, "mean_difference": float(diff.mean()),
            "sd_difference": float(diff.std(ddof=1)), "wilcoxon_W": float(res.statistic), "p_value": float(res.pvalue)}


def boundary_paths():
    ds = ogr.Open(str(BOUNDARY))
    layer = ds.GetLayer(0)
    from osgeo import osr
    target = osr.SpatialReference(); target.ImportFromEPSG(32646)
    target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    source = layer.GetSpatialRef(); source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    transform = osr.CoordinateTransformation(source, target)
    rings = []
    for feature in layer:
        geometry = feature.GetGeometryRef().Clone()
        geometry.Transform(transform)
        polygons = [geometry.GetGeometryRef(i) for i in range(geometry.GetGeometryCount())] \
            if geometry.GetGeometryName() == "MULTIPOLYGON" else [geometry]
        for polygon in polygons:
            ring = polygon.GetGeometryRef(0)
            rings.append(np.array(ring.GetPoints())[:, :2])
    return rings


def plot_block_map(frame: pd.DataFrame, folds: pd.DataFrame, block_m: float, path: Path) -> None:
    xy = frame[XY].to_numpy()
    fold = folds["fold"].to_numpy()
    fig, axis = plt.subplots(figsize=(7, 8.5), dpi=300)
    cmap = plt.get_cmap("tab10")
    for ring in boundary_paths():
        axis.plot(ring[:, 0] / 1000, ring[:, 1] / 1000, color="0.35", lw=0.6)
    for k in range(10):
        sel = fold == k
        axis.scatter(xy[sel, 0] / 1000, xy[sel, 1] / 1000, s=1.2, color=cmap(k), label=f"Fold {k + 1}", linewidths=0)
    x0, y0 = xy[:, 0].min(), xy[:, 1].min()
    for gx in np.arange(x0, xy[:, 0].max() + block_m, block_m):
        axis.axvline(gx / 1000, color="0.8", lw=0.3, zorder=0)
    for gy in np.arange(y0, xy[:, 1].max() + block_m, block_m):
        axis.axhline(gy / 1000, color="0.8", lw=0.3, zorder=0)
    axis.set_aspect("equal")
    axis.set_xlabel("Easting (km, UTM 46N)")
    axis.set_ylabel("Northing (km, UTM 46N)")
    axis.set_title(f"Spatial cross-validation: {block_m / 1000:.0f} km blocks allocated to 10 folds")
    axis.legend(markerscale=6, fontsize=7, loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def nn_distance_check(frame: pd.DataFrame, fold_files: dict[str, Path], path: Path, table_path: Path) -> None:
    """kNNDM-style diagnostic (Milà et al. 2022; Linnenbrink et al. 2024)."""
    xy = frame[XY].to_numpy()
    mask_ds = gdal.Open(str(STACK_DIR / "study_mask.tif"))
    mask = mask_ds.GetRasterBand(1).ReadAsArray().astype(bool)
    gt = mask_ds.GetGeoTransform()
    rng = np.random.default_rng(1)
    rows, cols = np.nonzero(mask)
    pick = rng.choice(len(rows), 20000, replace=False)
    pixels = np.column_stack([gt[0] + (cols[pick] + 0.5) * gt[1], gt[3] + (rows[pick] + 0.5) * gt[5]])
    prediction = cKDTree(xy).query(pixels, k=1)[0]
    curves = {"Prediction locations → samples": prediction}
    for label, file in fold_files.items():
        fold = pd.read_csv(file)["fold"].to_numpy()
        d = np.empty(len(xy))
        for k in range(fold.max() + 1):
            tree = cKDTree(xy[fold != k])
            d[fold == k] = tree.query(xy[fold == k], k=1)[0]
        curves[label] = d
    fig, axis = plt.subplots(figsize=(7, 4.5), dpi=300)
    rows_out = []
    grid = np.linspace(0, 6000, 600)
    reference = np.searchsorted(np.sort(prediction), grid, side="right") / len(prediction)
    for label, d in curves.items():
        ecdf = np.searchsorted(np.sort(d), grid, side="right") / len(d)
        axis.plot(grid / 1000, ecdf, lw=1.8, label=label)
        rows_out.append({"distribution": label, "median_m": float(np.median(d)), "p90_m": float(np.percentile(d, 90)),
                         "W_vs_prediction": float(np.trapz(np.abs(ecdf - reference), grid))})
    axis.set_xlabel("Nearest-neighbour distance (km)")
    axis.set_ylabel("Cumulative proportion")
    axis.set_title("Nearest-neighbour distance distributions")
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows_out).to_csv(table_path, index=False)
    print(pd.DataFrame(rows_out).to_string(index=False))


def plot_model_comparison(numeric: pd.DataFrame, tags: list[str], names: dict[str, str], path: Path) -> None:
    order = (numeric[numeric["tag"] == HEADLINE].sort_values("average_precision_mean", ascending=True)["model"].tolist())
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), dpi=300, sharey=True)
    height = 0.8 / len(tags)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]  # matplotlib tab10, as in Kumar et al. (2026)
    for ax, metric in zip(axes, ["roc_auc", "average_precision"]):
        for j, tag in enumerate(tags):
            sub = numeric[numeric["tag"] == tag].set_index("model").loc[order]
            pos = np.arange(len(order)) + (j - (len(tags) - 1) / 2) * height
            ax.barh(pos, sub[f"{metric}_mean"], xerr=sub[f"{metric}_sd"], height=height, color=colors[j],
                    label=names[tag], error_kw={"elinewidth": 0.8, "capsize": 2})
            for p, m, s in zip(pos, sub[f"{metric}_mean"], sub[f"{metric}_sd"]):
                ax.text(m + s + 0.004, p, f"{m:.3f}", va="center", fontsize=6.5)
        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels(order)
        ax.set_xlabel(f"{LABELS[metric]} (mean ± SD over 10 folds)")
        ax.set_xlim((0.25, 0.56) if metric == "average_precision" else (0.48, 0.76))
        if metric == "average_precision":
            ax.axvline(0.274, color="black", ls="--", lw=0.8)
            ax.text(0.277, -0.75, "no skill (prevalence)", fontsize=6.5)
        if metric == "roc_auc":
            ax.axvline(0.5, color="black", ls="--", lw=0.8)
            ax.text(0.503, -0.75, "random ranking", fontsize=6.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    frame, _ = load_points()
    folds = load_fold_metrics()
    text, numeric = mean_sd_table(folds)
    text.to_csv(TABLES / "cv_mean_sd_formatted.csv", index=False)
    numeric.to_csv(TABLES / "cv_mean_sd_numeric.csv", index=False)
    print(text[["tag", "model", "roc_auc", "average_precision", "f1", "mcc"]].to_string(index=False))

    headline = folds[folds["tag"] == HEADLINE]
    results = {"friedman_nemenyi": [friedman_nemenyi(headline, m) for m in ["average_precision", "roc_auc", "f1", "mcc"]]}
    ranking = numeric[numeric["tag"] == HEADLINE].sort_values("average_precision_mean", ascending=False)
    top_two = ranking["model"].head(2).tolist()
    results["wilcoxon_top_two"] = [wilcoxon_pair(headline, top_two[0], top_two[1], m)
                                   for m in ["average_precision", "roc_auc", "f1", "mcc"]]
    results["wilcoxon_rf_vs_xgb"] = [wilcoxon_pair(headline, "Random Forest", "XGBoost", m)
                                     for m in ["average_precision", "roc_auc", "f1", "mcc"]]
    # leakage gap: random vs spatial (same fixed hyperparameters, same models)
    gap = (numeric[numeric["tag"] == "random"].set_index("model")[["roc_auc_mean", "average_precision_mean"]]
           - numeric[numeric["tag"] == "spatial_10km"].set_index("model")[["roc_auc_mean", "average_precision_mean"]])
    gap.to_csv(TABLES / "leakage_gap_random_minus_spatial.csv")
    results["leakage_gap_mean"] = gap.mean().to_dict()
    sens = numeric[numeric["tag"].str.startswith("spatial_")][["tag", "model", "roc_auc_mean", "roc_auc_sd",
                                                                "average_precision_mean", "average_precision_sd"]]
    sens.to_csv(TABLES / "block_size_sensitivity.csv", index=False)
    (TABLES / "cv_statistics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))

    per_fold = headline[headline["model"] == top_two[0]][["fold", "n_train", "n_buffer_removed", "n_test", "test_prevalence"]]
    per_fold.to_csv(TABLES / "fold_composition.csv", index=False)
    print(per_fold.to_string(index=False))

    plot_model_comparison(numeric, ["random", "spatial_10km", HEADLINE],
                          {"random": "Random 10-fold CV (fixed hyperparameters)",
                           "spatial_10km": "Spatial 10-fold CV (fixed hyperparameters)",
                           HEADLINE: "Spatial 10-fold CV (nested tuning)"},
                          FIGURES / "model_comparison_cv.png")
    plot_block_map(frame, pd.read_csv(fold_file(HEADLINE)), 10_000, FIGURES / "spatial_blocks.png")
    nn_distance_check(frame, {"CV test → training (random CV)": fold_file("random"),
                              "CV test → training (spatial CV, 10 km blocks)": fold_file(HEADLINE)},
                      FIGURES / "nn_distance_check.png", TABLES / "nn_distance_check.csv")


if __name__ == "__main__":
    main()
