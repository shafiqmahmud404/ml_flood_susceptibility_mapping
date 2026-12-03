"""Final model, SHAP interpretation and wall-to-wall susceptibility map (revision).

1. Tune the selected model on ALL samples with spatial (10 km block) 5-fold CV, refit.
2. SHAP (TreeExplainer) with readable labels, LULC aggregated over classes, dependence plots.
3. Predict every 30 m pixel of the study-area mask (no interpolation).
4. Uncertainty = SD across the 10 outer-fold models of the nested spatial CV
   (each refitted with that fold's tuned hyperparameters).
5. Area of applicability (Meyer & Pebesma 2021): SHAP-weighted dissimilarity index.
6. Five susceptibility classes by Jenks natural breaks; class statistics vs the SAR inventory.

Usage: python scripts/final_model_and_map.py --model "Random Forest"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from osgeo import gdal
from scipy.spatial import cKDTree
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import cv_benchmark as cvb  # noqa: E402
from src.dataset_v2 import (CONTINUOUS, FEATURES, LULC_NAMES, STACK_DIR, TARGET, XY,  # noqa: E402
                            load_points, pretty_name)
from src.evaluate import choose_threshold  # noqa: E402

gdal.UseExceptions()
OUT = PROJECT_ROOT / "outputs" / "revision"
RASTERS = PROJECT_ROOT / "outputs" / "rasters"
MODELS = PROJECT_ROOT / "outputs" / "models"
HEADLINE = "nested_10km"
CLASS_NAMES = ["Very low", "Low", "Moderate", "High", "Very high"]


# ----------------------------------------------------------------------------- helpers
def jenks_breaks(values: np.ndarray, n_classes: int) -> list[float]:
    """Fisher-Jenks optimal breaks (vectorised DP) on a sorted sample."""
    x = np.sort(values)
    n = len(x)
    cs, cs2 = np.concatenate([[0], np.cumsum(x)]), np.concatenate([[0], np.cumsum(x * x)])

    def ssd(i, j):  # sum of squared deviations of x[i:j]
        s, s2, m = cs[j] - cs[i], cs2[j] - cs2[i], j - i
        return s2 - s * s / m

    cost = np.full((n_classes + 1, n + 1), np.inf)
    back = np.zeros((n_classes + 1, n + 1), dtype=int)
    cost[0, 0] = 0.0
    j_idx = np.arange(n + 1)
    for k in range(1, n_classes + 1):
        for j in range(k, n + 1):
            i = np.arange(k - 1, j)
            c = cost[k - 1, i] + ssd(i, np.full_like(i, j))
            best = int(np.argmin(c))
            cost[k, j], back[k, j] = c[best], i[best]
    breaks, j = [], n
    for k in range(n_classes, 0, -1):
        i = back[k, j]
        breaks.append(x[i] if i > 0 else x[0])
        j = i
    breaks = sorted(breaks)[1:]
    return [float(b) for b in breaks]


def read_stack() -> tuple[dict[str, np.ndarray], np.ndarray, gdal.Dataset]:
    reference = gdal.Open(str(STACK_DIR / "study_mask.tif"))
    mask = reference.GetRasterBand(1).ReadAsArray().astype(bool)
    layers = {}
    for name in FEATURES:
        ds = gdal.Open(str(STACK_DIR / f"{name}.tif"))  # keep a reference while reading
        layers[name] = ds.GetRasterBand(1).ReadAsArray()
        ds = None
    return layers, mask, reference


def write_tif(array: np.ndarray, reference: gdal.Dataset, path: Path, dtype=gdal.GDT_Float32, nodata=np.nan) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = gdal.GetDriverByName("GTiff").Create(str(path), reference.RasterXSize, reference.RasterYSize, 1, dtype,
                                              options=["COMPRESS=DEFLATE", "TILED=YES"])
    ds.SetGeoTransform(reference.GetGeoTransform())
    ds.SetProjection(reference.GetProjection())
    band = ds.GetRasterBand(1)
    band.SetNoDataValue(float(nodata))
    band.WriteArray(array)
    band.ComputeStatistics(False)
    ds.FlushCache()


def predict_pixels(pipe, pixel_frame: pd.DataFrame, chunk: int = 400_000) -> np.ndarray:
    out = np.empty(len(pixel_frame), dtype=np.float32)
    for start in range(0, len(pixel_frame), chunk):
        out[start:start + chunk] = pipe.predict_proba(pixel_frame.iloc[start:start + chunk])[:, 1]
    return out


def shap_values_for(pipe, X: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    names = cvb.feature_names(prep)
    transformed = pd.DataFrame(prep.transform(X), columns=names)
    if "LULC" in names:  # native categorical (CatBoost)
        transformed["LULC"] = transformed["LULC"].astype(int)
        from catboost import Pool
        values = model.get_feature_importance(Pool(transformed, cat_features=[names.index("LULC")]),
                                              type="ShapValues")[:, :-1]
    else:
        transformed = transformed.astype(float)
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(transformed)
        if isinstance(values, list):
            values = values[1]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[:, :, 1]
    return values, transformed


def plot_shap(values: np.ndarray, data: pd.DataFrame, model_name: str, out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = [pretty_name(c) for c in data.columns]
    plot_data = data.copy()
    if "LULC" in plot_data.columns:
        plot_data["LULC"] = plot_data["LULC"].astype(float)
    shap.summary_plot(values, plot_data.to_numpy(dtype=float), feature_names=labels, show=False,
                      plot_size=(9, 7), max_display=20)
    plt.xlabel("SHAP value (impact on predicted flood probability; >0 increases susceptibility)")
    plt.title(f"{model_name}: SHAP summary (n = {len(data)} samples)")
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close()

    importance = pd.DataFrame({"feature": data.columns, "label": labels,
                               "mean_abs_shap": np.abs(values).mean(axis=0), "mean_shap": values.mean(axis=0)})
    lulc_cols = [c for c in data.columns if c.startswith("LULC")]
    grouped = importance[~importance["feature"].isin(lulc_cols)][["label", "mean_abs_shap"]].copy()
    lulc_total = float(np.abs(values[:, [data.columns.get_loc(c) for c in lulc_cols]].sum(axis=1)).mean())
    grouped = pd.concat([grouped, pd.DataFrame([{"label": "LULC (all classes)", "mean_abs_shap": lulc_total}])])
    grouped = grouped.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    importance.to_csv(out_dir / "shap_importance_by_column.csv", index=False)
    grouped.to_csv(out_dir / "shap_importance_aggregated.csv", index=False)

    fig, axis = plt.subplots(figsize=(7, 5.5), dpi=300)
    g = grouped.iloc[::-1]
    axis.barh(g["label"], g["mean_abs_shap"], color="#4c78a8")
    axis.set_xlabel("Mean |SHAP value| (LULC classes summed)")
    axis.set_title(f"{model_name}: aggregated factor importance")
    fig.tight_layout()
    fig.savefig(out_dir / "shap_importance_aggregated.png", bbox_inches="tight")
    plt.close(fig)

    # LULC: SHAP contribution of the land-cover feature(s) by actual class
    lulc_contrib = values[:, [data.columns.get_loc(c) for c in lulc_cols]].sum(axis=1)
    if "LULC" in data.columns:
        lulc_class = data["LULC"].astype(int).to_numpy()
    else:
        onehot = data[lulc_cols].to_numpy()
        codes = np.array([int(c.split("=")[1]) for c in lulc_cols])
        lulc_class = codes[onehot.argmax(axis=1)]
    frame = pd.DataFrame({"class": [LULC_NAMES.get(c, str(c)) for c in lulc_class], "shap": lulc_contrib})
    frame = frame[frame.groupby("class")["class"].transform("size") >= 20]
    order = frame.groupby("class")["shap"].median().sort_values().index.tolist()
    fig, axis = plt.subplots(figsize=(7, 4), dpi=300)
    axis.boxplot([frame.loc[frame["class"] == c, "shap"] for c in order], vert=False, labels=order,
                 showfliers=False)
    axis.axvline(0, color="black", lw=0.8)
    axis.set_xlabel("Total SHAP contribution of LULC")
    axis.set_title("Land-cover effect on predicted flood probability, by Esri class")
    fig.tight_layout()
    fig.savefig(out_dir / "shap_lulc_by_class.png", bbox_inches="tight")
    plt.close(fig)
    frame.groupby("class")["shap"].agg(["count", "mean", "median"]).to_csv(out_dir / "shap_lulc_by_class.csv")

    top = grouped[grouped["label"] != "LULC (all classes)"]["label"].head(6).tolist()
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), dpi=300)
    for axis, label in zip(axes.ravel(), top):
        column = data.columns[labels.index(label)]
        x = data[column].to_numpy(dtype=float)
        y = values[:, data.columns.get_loc(column)]
        axis.scatter(x, y, s=3, alpha=0.35, color="#4c78a8", linewidths=0)
        order_idx = np.argsort(x)
        window = max(25, len(x) // 40)
        smooth = pd.Series(y[order_idx]).rolling(window, center=True, min_periods=5).median()
        axis.plot(x[order_idx], smooth, color="#c0392b", lw=1.5)
        axis.axhline(0, color="black", lw=0.6)
        axis.set_xlabel(label)
        axis.set_ylabel("SHAP value")
        if column in ("Distance_to_River", "Distance_to_Road", "HAND"):
            axis.set_xscale("symlog", linthresh=10)
    fig.suptitle(f"{model_name}: SHAP dependence of the six most influential continuous factors")
    fig.tight_layout()
    fig.savefig(out_dir / "shap_dependence_top6.png", bbox_inches="tight")
    plt.close(fig)
    return grouped


def aoa(train_matrix: np.ndarray, weights: np.ndarray, fold: np.ndarray, pixel_matrix: np.ndarray):
    """Area of applicability: dissimilarity index with CV-aware threshold (Meyer & Pebesma 2021)."""
    mean, sd = train_matrix.mean(axis=0), train_matrix.std(axis=0)
    sd[sd == 0] = 1.0
    scale = weights / (sd)
    train_w = (train_matrix - mean) * scale
    rng = np.random.default_rng(0)
    sub = train_w[rng.choice(len(train_w), min(3000, len(train_w)), replace=False)]
    d_bar = np.mean(np.sqrt(((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1))[np.triu_indices(len(sub), 1)])
    train_di = np.empty(len(train_w))
    for k in np.unique(fold):
        tree = cKDTree(train_w[fold != k])
        train_di[fold == k] = tree.query(train_w[fold == k], k=1)[0] / d_bar
    q1, q3 = np.percentile(train_di, [25, 75])
    threshold = min(train_di.max(), q3 + 1.5 * (q3 - q1))
    tree = cKDTree(train_w)
    pixel_di = np.empty(len(pixel_matrix), dtype=np.float32)
    for start in range(0, len(pixel_matrix), 500_000):
        block = (pixel_matrix[start:start + 500_000] - mean) * scale
        pixel_di[start:start + 500_000] = tree.query(block, k=1)[0] / d_bar
    return pixel_di, float(threshold)


# ----------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--n-iter", type=int, default=30)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--reuse", action="store_true", help="reuse the saved tuned model if present")
    args = parser.parse_args()
    slug = args.model.lower().replace(" ", "_")
    figures = OUT / "figures"
    tables = OUT / "tables"
    shap_dir = OUT / "shap" / slug
    for d in (figures, tables, shap_dir, RASTERS, MODELS):
        d.mkdir(parents=True, exist_ok=True)

    frame, _ = load_points()
    X, y = frame[FEATURES], frame[TARGET].to_numpy()
    model_def = next(m for m in cvb.model_definitions(2) if m.name == args.model)
    groups = cvb.block_ids(frame[XY].to_numpy(), 10_000)
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=cvb.SEED).split(X, y, groups))

    # 1. tune on all data with spatial CV, threshold from spatial OOF predictions
    cache = MODELS / f"final_{slug}_search.json"
    if args.reuse and cache.exists() and (MODELS / f"final_{slug}.joblib").exists():
        final_info = json.loads(cache.read_text())
        final = joblib.load(MODELS / f"final_{slug}.joblib")
        print("reusing tuned model", final_info, flush=True)
    else:
        pipe = cvb.make_pipeline(model_def)
        search = RandomizedSearchCV(pipe, cvb.prefixed(model_def.space), n_iter=args.n_iter,
                                    scoring="average_precision", cv=splits, n_jobs=args.jobs, random_state=cvb.SEED,
                                    refit=False)
        search.fit(X, y, model__sample_weight=compute_sample_weight("balanced", y))
        pipe.set_params(**search.best_params_)
        threshold = cvb.oof_threshold(pipe, X, y, splits)
        final = clone(pipe).fit(X, y, model__sample_weight=compute_sample_weight("balanced", y))
        joblib.dump(final, MODELS / f"final_{slug}.joblib")
        best = {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}
        final_info = {"model": args.model, "best_params": best, "inner_spatial_cv_ap": float(search.best_score_),
                      "threshold_max_f1_spatial_oof": threshold}
        cache.write_text(json.dumps(final_info, indent=2, default=float))
    print(json.dumps(final_info, indent=2), flush=True)

    # 2. SHAP on a fixed random sample of all samples
    rng = np.random.default_rng(cvb.SEED)
    sample = X.iloc[rng.choice(len(X), size=3000, replace=False)].reset_index(drop=True)
    values, transformed = shap_values_for(final, sample)
    grouped = plot_shap(values, transformed, args.model, shap_dir)
    print(grouped.to_string(index=False), flush=True)
    # sanity: sign of LULC effect should follow observed flood rate per class
    final_info["shap_sanity_mean_by_lulc"] = pd.read_csv(shap_dir / "shap_lulc_by_class.csv").set_index("class")["mean"].to_dict()

    # 3. wall-to-wall prediction
    layers, mask, reference = read_stack()
    rows, cols = np.nonzero(mask)
    pixel_frame = pd.DataFrame({name: layers[name][rows, cols] for name in FEATURES})
    probability = predict_pixels(final, pixel_frame)
    prob_grid = np.full(mask.shape, np.nan, dtype=np.float32)
    prob_grid[rows, cols] = probability
    write_tif(prob_grid, reference, RASTERS / f"{slug}_probability.tif")

    # consistency check: pixel prediction at sample locations == point prediction
    gt = reference.GetGeoTransform()
    pr = np.floor((frame["POINT_Y"] - gt[3]) / gt[5]).astype(int).to_numpy()
    pc = np.floor((frame["POINT_X"] - gt[0]) / gt[1]).astype(int).to_numpy()
    point_pred = final.predict_proba(X)[:, 1]
    pixel_at_points = prob_grid[pr, pc]
    ok = np.isfinite(pixel_at_points) & frame[FEATURES].notna().all(axis=1).to_numpy()
    final_info["pixel_vs_point_max_abs_diff"] = float(np.max(np.abs(pixel_at_points[ok] - point_pred[ok])))

    # 4. uncertainty from the 10 outer-fold models (fold-specific tuned hyperparameters)
    fold_metrics = pd.read_csv(OUT / f"cv_{HEADLINE}" / "fold_metrics.csv")
    fold_rows = fold_metrics[(fold_metrics["tag"] == HEADLINE) & (fold_metrics["model"] == args.model)].sort_values("fold")
    fold_assign = pd.read_csv(OUT / f"cv_{HEADLINE}" / f"folds_{HEADLINE}.csv")["fold"].to_numpy()
    xy = frame[XY].to_numpy()
    sd_path = RASTERS / f"{slug}_uncertainty_sd.tif"
    if args.reuse and sd_path.exists():
        sd_ds = gdal.Open(str(sd_path))
        sd_values = sd_ds.GetRasterBand(1).ReadAsArray()[rows, cols]
        sd_ds = None
        final_info["fold_model_sd_median"] = float(np.nanmedian(sd_values))
        final_info["fold_model_sd_p95"] = float(np.nanpercentile(sd_values, 95))
        print("reusing uncertainty raster", flush=True)
        fold_rows = fold_rows.iloc[0:0]
    stack_preds = []
    for _, row in fold_rows.iterrows():
        k = int(row["fold"])
        train_idx, _ = cvb.buffered_train_index(xy, fold_assign, k, 3000)
        p = cvb.make_pipeline(model_def)
        p.set_params(**{f"model__{key}": value for key, value in json.loads(row["best_params"]).items()})
        p.fit(X.iloc[train_idx], y[train_idx], model__sample_weight=compute_sample_weight("balanced", y[train_idx]))
        stack_preds.append(predict_pixels(p, pixel_frame))
        print(f"fold model {k} predicted", flush=True)
    if stack_preds:
        stack_preds = np.vstack(stack_preds)
        sd_grid = np.full(mask.shape, np.nan, dtype=np.float32)
        sd_grid[rows, cols] = stack_preds.std(axis=0)
        write_tif(sd_grid, reference, RASTERS / f"{slug}_uncertainty_sd.tif")
        final_info["fold_model_sd_median"] = float(np.median(stack_preds.std(axis=0)))
        final_info["fold_model_sd_p95"] = float(np.percentile(stack_preds.std(axis=0), 95))

    # 5. area of applicability (SHAP-weighted, one-hot LULC)
    prep = final.named_steps["prep"]
    names = cvb.feature_names(prep)
    imp = pd.read_csv(shap_dir / "shap_importance_by_column.csv").set_index("feature")["mean_abs_shap"]
    if "LULC" in names:  # CatBoost: use one-hot for distances, spread LULC weight evenly
        onehot_prep = cvb.make_preprocessor(False).fit(X)
        names_oh = cvb.feature_names(onehot_prep)
        weights = np.array([imp.get(n, imp.get("LULC", 0) / max(1, sum(c.startswith("LULC=") for c in names_oh)))
                            for n in names_oh])
        train_m, pix_m = onehot_prep.transform(X), onehot_prep.transform(pixel_frame)
    else:
        weights = np.array([imp.get(n, 0.0) for n in names])
        train_m, pix_m = prep.transform(X).astype(float), prep.transform(pixel_frame).astype(float)
    pixel_di, di_threshold = aoa(train_m, weights, fold_assign, pix_m)
    aoa_grid = np.zeros(mask.shape, dtype=np.uint8)
    aoa_grid[rows, cols] = np.where(pixel_di <= di_threshold, 1, 2)  # 1 inside AOA, 2 outside
    write_tif(aoa_grid, reference, RASTERS / f"{slug}_aoa.tif", dtype=gdal.GDT_Byte, nodata=0)
    final_info["aoa_threshold"] = di_threshold
    final_info["aoa_inside_pct"] = float((pixel_di <= di_threshold).mean() * 100)

    # 6. classes (Jenks on a random pixel sample)
    sample_probs = probability[rng.choice(len(probability), size=6000, replace=False)]
    breaks = jenks_breaks(sample_probs, 5)
    classes = np.digitize(probability, breaks) + 1
    class_grid = np.zeros(mask.shape, dtype=np.uint8)
    class_grid[rows, cols] = classes
    write_tif(class_grid, reference, RASTERS / f"{slug}_classes.tif", dtype=gdal.GDT_Byte, nodata=0)
    inv_ds = gdal.Open(str(STACK_DIR / "inventory.tif"))
    inventory = inv_ds.GetRasterBand(1).ReadAsArray()[rows, cols]
    inv_ds = None
    valid = np.isfinite(inventory)
    total_flood = np.nansum(inventory)
    edges = [float(probability.min())] + breaks + [float(probability.max())]
    class_rows = []
    for c in range(1, 6):
        sel = classes == c
        area_pct = sel.mean() * 100
        flood_pct = np.nansum(inventory[sel]) / total_flood * 100
        class_rows.append({"class": CLASS_NAMES[c - 1], "prob_min": edges[c - 1], "prob_max": edges[c],
                           "area_km2": sel.sum() * 900 / 1e6, "area_pct": area_pct,
                           "sar_flood_pixels_pct": flood_pct,
                           "flooded_fraction_in_class": float(np.nanmean(inventory[sel & valid])),
                           "frequency_ratio": flood_pct / area_pct})
    class_table = pd.DataFrame(class_rows)
    class_table.to_csv(tables / f"{slug}_class_statistics.csv", index=False)
    print(class_table.to_string(index=False))
    final_info["jenks_breaks"] = breaks
    (tables / f"{slug}_final_model.json").write_text(json.dumps(final_info, indent=2, default=float))
    print(json.dumps(final_info, indent=2, default=float))


if __name__ == "__main__":
    main()
