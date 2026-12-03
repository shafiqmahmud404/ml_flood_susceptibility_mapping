"""Results figures for the revised manuscript (run after summarize_cv.py and final_model_and_map.py).

Fig. 4  spatial CV design: (a) 10 km blocks / folds, (b) nearest-neighbour distance distributions
Fig. 5  model comparison (mean ± SD over 10 folds): random vs spatial vs nested spatial CV
Fig. 6  SHAP: (a) summary plot, (b) aggregated importance, (c) LULC effect by class
Fig. 7  SHAP dependence of the six most influential continuous factors
Fig. 8  susceptibility map: (a) classes, (b) uncertainty (fold-model SD), (c) area of applicability
S1 variograms, S2 Spearman heatmap, S3 block-size sensitivity
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from osgeo import gdal, ogr, osr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
gdal.UseExceptions()
REV = PROJECT_ROOT / "outputs" / "revision"
FIG = REV / "figures"
TAB = REV / "tables"
RASTERS = PROJECT_ROOT / "outputs" / "rasters"
BOUNDARY = PROJECT_ROOT / "data" / "boundary" / "NK_Feni_Lakshmipur.shp"
CLASS_COLORS = ["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"]
CLASS_NAMES = ["Very low", "Low", "Moderate", "High", "Very high"]


def compose(paths: list[Path], out: Path, ncols: int, labels: list[str], width: float = 14) -> None:
    images = [mpimg.imread(p) for p in paths]
    nrows = int(np.ceil(len(images) / ncols))
    ratios = [img.shape[0] / img.shape[1] for img in images]
    fig_h = width / ncols * max(ratios) * nrows
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, fig_h), dpi=300)
    for ax, img, label in zip(np.atleast_1d(axes).ravel(), images, labels):
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(label, loc="left", fontsize=11, weight="bold")
    for ax in np.atleast_1d(axes).ravel()[len(images):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", pil_kwargs={"quality": 92} if out.suffix == ".jpg" else None)
    plt.close(fig)


def boundary_rings():
    ds = ogr.Open(str(BOUNDARY))
    layer = ds.GetLayer(0)
    target = osr.SpatialReference(); target.ImportFromEPSG(32646)
    target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    source = layer.GetSpatialRef(); source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    ct = osr.CoordinateTransformation(source, target)
    rings = []
    for f in layer:
        g = f.GetGeometryRef().Clone(); g.Transform(ct)
        polys = [g.GetGeometryRef(i) for i in range(g.GetGeometryCount())] if g.GetGeometryName() == "MULTIPOLYGON" else [g]
        for p in polys:
            rings.append(np.array(p.GetGeometryRef(0).GetPoints())[:, :2] / 1000)
    return rings


def read(path: Path, step: int = 2):
    ds = gdal.Open(str(path))
    a = ds.GetRasterBand(1).ReadAsArray()[::step, ::step].astype(float)
    nd = ds.GetRasterBand(1).GetNoDataValue()
    if nd is not None and not np.isnan(nd):
        a[a == nd] = np.nan
    gt = ds.GetGeoTransform()
    ext = [gt[0] / 1000, (gt[0] + gt[1] * ds.RasterXSize) / 1000, (gt[3] + gt[5] * ds.RasterYSize) / 1000, gt[3] / 1000]
    return a, ext


def map_axes(ax, rings, title):
    for r in rings:
        ax.plot(r[:, 0], r[:, 1], color="0.25", lw=0.5)
    ax.set_title(title, loc="left", fontsize=11, weight="bold")
    ax.set_xlabel("Easting (km, UTM 46N)", fontsize=8)
    ax.set_ylabel("Northing (km, UTM 46N)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_aspect("equal")


def north_arrow(ax, x: float, y: float, h: float = 0.085) -> list:
    """Cartographic north arrow (split black/white pointer with 'N'), position in axes fraction (base centre)."""
    from matplotlib.patches import Polygon
    w = h * 0.42
    tip, base_l, base_r, notch = (x, y + h), (x - w / 2, y), (x + w / 2, y), (x, y + h * 0.28)
    left = Polygon([tip, base_l, notch], closed=True, facecolor="black", edgecolor="black", lw=0.8,
                   transform=ax.transAxes, zorder=10)
    right = Polygon([tip, base_r, notch], closed=True, facecolor="white", edgecolor="black", lw=0.8,
                    transform=ax.transAxes, zorder=10)
    ax.add_patch(left)
    ax.add_patch(right)
    text = ax.text(x, y + h + 0.012, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=12,
                   weight="bold", family="serif", zorder=10)
    return [left, right, text]


def scale_bar(ax, x0: float, y0: float, length_km: float = 20, segments: int = 4) -> list:
    """Alternating black/white scale bar in data units (km), with 0 / mid / end labels."""
    from matplotlib.patches import Rectangle
    seg = length_km / segments
    height = 0.9
    artists = []
    for i in range(segments):
        artists.append(ax.add_patch(Rectangle((x0 + i * seg, y0), seg, height, facecolor="black" if i % 2 == 0 else "white",
                                              edgecolor="black", lw=0.6, zorder=10)))
    for d in (0, length_km / 2, length_km):
        artists.append(ax.text(x0 + d, y0 + height + 0.6, f"{d:g}", ha="center", va="bottom", fontsize=7, zorder=10))
    artists.append(ax.text(x0 + length_km + 1.2, y0 + height / 2, "km", ha="left", va="center", fontsize=7, zorder=10))
    return artists


def overlap_pixels(fig, ax, artists: list, data: np.ndarray, ext: list) -> int:
    """Number of mapped (non-NaN) pixels covered by the bounding boxes of the given artists."""
    renderer = fig.canvas.get_renderer()
    ny, nx = data.shape
    total = 0
    for artist in artists:
        bb = artist.get_window_extent(renderer).transformed(ax.transData.inverted())
        c0 = int(np.clip((bb.x0 - ext[0]) / (ext[1] - ext[0]) * nx, 0, nx))
        c1 = int(np.clip((bb.x1 - ext[0]) / (ext[1] - ext[0]) * nx, 0, nx))
        r0 = int(np.clip((ext[3] - bb.y1) / (ext[3] - ext[2]) * ny, 0, ny))
        r1 = int(np.clip((ext[3] - bb.y0) / (ext[3] - ext[2]) * ny, 0, ny))
        total += int(np.isfinite(data[r0:r1, c0:c1]).sum())
    return total


def fig8(slug: str) -> None:
    rings = boundary_rings()
    classes, ext = read(RASTERS / f"{slug}_classes.tif")
    sd, _ = read(RASTERS / f"{slug}_uncertainty_sd.tif")
    aoa, _ = read(RASTERS / f"{slug}_aoa.tif")
    stats = pd.read_csv(TAB / f"{slug}_class_statistics.csv")
    fig, axes = plt.subplots(1, 3, figsize=(17, 8.2), dpi=300)
    classes[classes == 0] = np.nan
    aoa[aoa == 0] = np.nan
    axes[0].imshow(classes, extent=ext, cmap=ListedColormap(CLASS_COLORS), vmin=0.5, vmax=5.5, interpolation="nearest")
    handles = [Patch(facecolor=c, edgecolor="0.4", lw=0.4,
                     label=f"{n} ({r.prob_min:.2f}–{r.prob_max:.2f}; {r.area_pct:.1f}%)")
               for c, n, (_, r) in zip(CLASS_COLORS, CLASS_NAMES, stats.iterrows())]
    # legends sit in the empty Bay of Bengal (lower right), away from the land mask
    leg_a = axes[0].legend(handles=handles, loc="lower right", bbox_to_anchor=(0.995, 0.005), fontsize=7,
                           title="Class (probability; area)", title_fontsize=7.5, framealpha=0.95, borderaxespad=0.3)
    map_axes(axes[0], rings, "(a) Flood susceptibility")
    im = axes[1].imshow(sd, extent=ext, cmap="Spectral_r", vmin=0, vmax=np.nanpercentile(sd, 99), interpolation="nearest")
    # colour bar inside the panel, in the empty Bay of Bengal (lower right), so all three maps keep the same size
    cax = axes[1].inset_axes([0.86, 0.05, 0.04, 0.30])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=7)
    cb.ax.yaxis.set_ticks_position("left")
    cb.ax.yaxis.set_label_position("left")
    cb.set_label("SD of predicted probability\n(10 fold models)", fontsize=7.5)
    map_axes(axes[1], rings, "(b) Prediction uncertainty")
    axes[2].imshow(aoa, extent=ext, cmap=ListedColormap(["#66bd63", "#d73027"]), vmin=0.5, vmax=2.5, interpolation="nearest")
    leg_c = axes[2].legend(handles=[Patch(facecolor="#66bd63", edgecolor="0.4", lw=0.4, label="Inside AOA"),
                                    Patch(facecolor="#d73027", edgecolor="0.4", lw=0.4, label="Outside AOA")],
                           loc="lower right", bbox_to_anchor=(0.995, 0.005), fontsize=8, framealpha=0.95,
                           borderaxespad=0.3)
    map_axes(axes[2], rings, "(c) Area of applicability")
    checks = []
    for ax, legend in zip(axes, (leg_a, None, leg_c)):
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        arrow = north_arrow(ax, 0.07, 0.86)
        bar = scale_bar(ax, ext[0] + 3, ext[2] + 3.5)
        checks.append((ax, ([legend] if legend else [cax, cb.ax.yaxis.label]) + arrow + bar))
    fig.tight_layout()
    fig.canvas.draw()
    for i, (ax, artists) in enumerate(checks):
        n = overlap_pixels(fig, ax, artists, classes, ext)
        print(f"Fig. 8 panel {'abc'[i]}: study-area pixels under legend/north arrow/scale bar = {n}")
    fig.savefig(FIG / "fig8_susceptibility_map.jpg", bbox_inches="tight", pil_kwargs={"quality": 92})
    fig.savefig(FIG / "fig8_susceptibility_map.png", bbox_inches="tight")
    plt.close(fig)


def fig_s4() -> None:
    """HAND (added factor, not part of the original factor maps)."""
    from src.dataset_v2 import STACK_DIR
    rings = boundary_rings()
    hand, ext = read(STACK_DIR / "HAND.tif", step=3)
    fig, ax = plt.subplots(figsize=(7, 8.2), dpi=300)
    im = ax.imshow(hand, extent=ext, cmap="viridis_r", vmin=0, vmax=np.nanpercentile(hand, 98), interpolation="nearest")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("HAND (m)", fontsize=9)
    map_axes(ax, rings, "Height above nearest drainage (HAND)")
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    north_arrow(ax, 0.08, 0.86)
    scale_bar(ax, ext[0] + 3, ext[2] + 3.5)
    fig.tight_layout()
    fig.savefig(FIG / "figS4_hand.png", bbox_inches="tight")
    plt.close(fig)


def fig_s3() -> None:
    sens = pd.read_csv(TAB / "block_size_sensitivity.csv")
    sens["block"] = sens["tag"].str.extract(r"(\d+)km").astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300)
    for ax, metric in zip(axes, ["roc_auc", "average_precision"]):
        for model, g in sens.groupby("model"):
            g = g.sort_values("block")
            ax.errorbar(g["block"], g[f"{metric}_mean"], yerr=g[f"{metric}_sd"], marker="o", ms=4, capsize=2,
                        lw=1, label=model)
        ax.set_xticks([5, 10, 20])
        ax.set_xlabel("Block size (km)")
        ax.set_ylabel(("ROC-AUC" if metric == "roc_auc" else "Average precision") + " (mean ± SD)")
    axes[1].legend(fontsize=7, ncol=2)
    fig.suptitle("Sensitivity of spatial CV performance to block size (fixed hyperparameters, 3 km buffer)")
    fig.tight_layout()
    fig.savefig(FIG / "figS3_block_size_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    slug = args.model.lower().replace(" ", "_")
    shap_dir = REV / "shap" / slug
    compose([FIG / "spatial_blocks.png", FIG / "nn_distance_check.png"], FIG / "fig4_spatial_cv_design.jpg", 2,
            ["(a)", "(b)"], width=15)
    shutil.copyfile(FIG / "model_comparison_cv.png", FIG / "fig5_model_comparison.png")
    # Fig. 6: (a) summary plot full width on top, (b) and (c) side by side below
    a, b, c = (mpimg.imread(shap_dir / n) for n in
               ("shap_summary.png", "shap_importance_aggregated.png", "shap_lulc_by_class.png"))
    fig = plt.figure(figsize=(14, 17), dpi=300)
    grid = fig.add_gridspec(2, 2, height_ratios=[a.shape[0] / a.shape[1] * 2, b.shape[0] / b.shape[1]])
    for spec, img, label in ((grid[0, :], a, "(a)"), (grid[1, 0], b, "(b)"), (grid[1, 1], c, "(c)")):
        ax = fig.add_subplot(spec)
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(label, loc="left", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig6_shap.jpg", bbox_inches="tight", pil_kwargs={"quality": 92})
    plt.close(fig)
    shutil.copyfile(shap_dir / "shap_dependence_top6.png", FIG / "fig7_shap_dependence.png")
    fig8(slug)
    shutil.copyfile(FIG / "variograms.png", FIG / "figS1_variograms.png")
    shutil.copyfile(FIG / "spearman_heatmap.png", FIG / "figS2_spearman.png")
    fig_s3()
    fig_s4()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
