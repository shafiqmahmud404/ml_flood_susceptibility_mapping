"""Pre-modelling diagnostics for the revision.

Outputs (outputs/revision/):
  tables/dataset_audit.json            sample filtering audit
  tables/v1_v2_agreement.csv           Spearman rho between original and rebuilt point values
  tables/spearman_matrix.csv, vif.csv  collinearity screening (label-free)
  tables/variogram_ranges.csv          spherical-model ranges per predictor and for the label
  tables/lulc_flood_rate.csv           flood rate per Esri class (with names)
  figures/spearman_heatmap.png, figures/variograms.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import curve_fit
from scipy.spatial.distance import pdist

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_v2 import CONTINUOUS, LULC_NAMES, TARGET, XY, load_points, pretty_name  # noqa: E402

OUT = PROJECT_ROOT / "outputs" / "revision"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
MAX_LAG_M = 40_000.0
LAG_WIDTH_M = 1_000.0


def spherical(h, nugget, partial_sill, range_m):
    h = np.asarray(h, dtype=float)
    r = np.maximum(range_m, 1.0)
    inside = nugget + partial_sill * (1.5 * h / r - 0.5 * (h / r) ** 3)
    return np.where(h < r, inside, nugget + partial_sill)


def empirical_variogram(xy: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    distances = pdist(xy)
    gamma = 0.5 * pdist(values.reshape(-1, 1), metric="sqeuclidean")
    edges = np.arange(0, MAX_LAG_M + LAG_WIDTH_M, LAG_WIDTH_M)
    which = np.digitize(distances, edges) - 1
    keep = (which >= 0) & (which < len(edges) - 1)
    sums = np.bincount(which[keep], weights=gamma[keep], minlength=len(edges) - 1)
    counts = np.bincount(which[keep], minlength=len(edges) - 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    valid = counts > 30
    return centers[valid], sums[valid] / counts[valid]


def fit_range(lags: np.ndarray, gamma: np.ndarray) -> tuple[float, float, float]:
    sill_guess = float(np.max(gamma))
    try:
        params, _ = curve_fit(
            spherical,
            lags,
            gamma,
            p0=[gamma[0] * 0.5, sill_guess * 0.5, 10_000.0],
            bounds=([0, 0, 500.0], [sill_guess * 2, sill_guess * 2, MAX_LAG_M * 1.5]),
            maxfev=20_000,
        )
        return float(params[0]), float(params[1]), float(params[2])
    except RuntimeError:
        return float("nan"), float("nan"), float("nan")


def vif_table(frame: pd.DataFrame) -> pd.DataFrame:
    z = (frame - frame.mean()) / frame.std(ddof=0)
    corr = np.corrcoef(z.to_numpy(), rowvar=False)
    vif = np.diag(np.linalg.inv(corr))
    return pd.DataFrame({"feature": frame.columns, "vif": vif}).sort_values("vif", ascending=False)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    frame, audit = load_points()
    (TABLES / "dataset_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))

    # Agreement between the originally submitted point table and the rebuilt stack
    original = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "Flood_data.csv")
    v2_all = pd.read_csv(PROJECT_ROOT / "data" / "processed_v2" / "flood_points_v2.csv")
    rows = []
    for column in ["Elevation", "Slope", "Curvature", "TWI", "SPI", "Drainage_Density", "Distance_to_River",
                   "NDVI", "Precipitation", "Distance_to_Road"]:
        pair = pd.concat([original[column], v2_all[column]], axis=1, keys=["v1", "v2"]).dropna()
        rows.append({"feature": column, "n": len(pair), "spearman_rho": pair["v1"].corr(pair["v2"], method="spearman")})
    lulc_pair = pd.concat([original["LULC"], v2_all["LULC"]], axis=1, keys=["v1", "v2"]).dropna()
    rows.append({"feature": "LULC (agreement)", "n": len(lulc_pair), "spearman_rho": float((lulc_pair.v1 == lulc_pair.v2).mean())})
    agreement = pd.DataFrame(rows)
    agreement.to_csv(TABLES / "v1_v2_agreement.csv", index=False)
    print(agreement.to_string(index=False))

    continuous = frame[CONTINUOUS].fillna(frame[CONTINUOUS].median())
    spearman = continuous.corr(method="spearman")
    spearman.to_csv(TABLES / "spearman_matrix.csv")
    vif = vif_table(continuous.drop(columns=["Aspect_sin", "Aspect_cos"]))
    vif.to_csv(TABLES / "vif.csv", index=False)
    print(vif.to_string(index=False))

    labels = [pretty_name(c) for c in spearman.columns]
    fig, axis = plt.subplots(figsize=(9, 7.5), dpi=300)
    sns.heatmap(spearman, annot=True, fmt=".2f", annot_kws={"size": 6.5}, cmap="RdBu_r", vmin=-1, vmax=1,
                square=True, xticklabels=labels, yticklabels=labels, cbar_kws={"label": "Spearman's ρ"}, ax=axis)
    axis.set_title("Spearman correlation among conditioning factors (n = %d)" % len(frame))
    fig.tight_layout()
    fig.savefig(FIGURES / "spearman_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    lulc = frame.groupby("LULC")[TARGET].agg(["count", "mean"]).reset_index()
    lulc["class_name"] = lulc["LULC"].map(lambda v: LULC_NAMES.get(int(v), str(v)))
    lulc.rename(columns={"mean": "flood_rate"}, inplace=True)
    lulc.to_csv(TABLES / "lulc_flood_rate.csv", index=False)
    print(lulc.to_string(index=False))

    # Variograms on a fixed random subsample (pairwise cost)
    rng = np.random.default_rng(42)
    sample = frame.iloc[rng.choice(len(frame), size=min(4000, len(frame)), replace=False)]
    xy = sample[XY].to_numpy()
    variables = CONTINUOUS + [TARGET]
    results = []
    n_cols = 5
    n_rows = int(np.ceil(len(variables) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 2.6 * n_rows), dpi=200)
    for axis, variable in zip(axes.ravel(), variables):
        values = sample[variable].fillna(sample[variable].median()).to_numpy(dtype=float)
        values = (values - values.mean()) / (values.std() or 1.0)
        lags, gamma = empirical_variogram(xy, values)
        nugget, psill, range_m = fit_range(lags, gamma)
        results.append({"variable": variable, "nugget": nugget, "partial_sill": psill, "range_m": range_m})
        axis.plot(lags / 1000, gamma, "o", ms=2.5, color="#3b6ea5")
        hh = np.linspace(0, MAX_LAG_M, 200)
        if np.isfinite(range_m):
            axis.plot(hh / 1000, spherical(hh, nugget, psill, range_m), color="#c0392b", lw=1.2)
            axis.axvline(range_m / 1000, color="#c0392b", ls=":", lw=0.8)
        axis.set_title(f"{pretty_name(variable) if variable != TARGET else 'Flood label'}\nrange ≈ {range_m / 1000:.1f} km", fontsize=8)
        axis.tick_params(labelsize=7)
        axis.set_xlabel("Lag (km)", fontsize=7)
    for axis in axes.ravel()[len(variables):]:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "variograms.png", bbox_inches="tight")
    plt.close(fig)
    ranges = pd.DataFrame(results)
    ranges.to_csv(TABLES / "variogram_ranges.csv", index=False)
    print(ranges.to_string(index=False))
    predictor_ranges = ranges.loc[ranges["variable"] != TARGET, "range_m"]
    print(f"median predictor range: {predictor_ranges.median() / 1000:.1f} km; label range: "
          f"{ranges.loc[ranges['variable'] == TARGET, 'range_m'].iloc[0] / 1000:.1f} km")


if __name__ == "__main__":
    main()
