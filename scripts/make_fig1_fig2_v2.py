"""Fig. 1 (authors' study-area layout + flood inventory panels) and Fig. 2 (authors' flowchart style, updated)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Polygon, Rectangle
from osgeo import gdal, ogr, osr
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.dataset_v2 import STACK_DIR, load_points  # noqa: E402

gdal.UseExceptions()
Image.MAX_IMAGE_PIXELS = None
PAPER = PROJECT_ROOT.parent
FIG = PROJECT_ROOT / "outputs" / "revision" / "figures"
BOUNDARY = PROJECT_ROOT / "data" / "boundary" / "NK_Feni_Lakshmipur.shp"
EXT = (90.60, 91.62, 21.98, 23.32)  # lon_min, lon_max, lat_min, lat_max


# ----------------------------------------------------------------------------- Fig. 1
def dms(v: float, lat: bool) -> str:
    d = int(np.floor(v + 1e-9)); m = int(round((v - d) * 60))
    if m == 60:
        d, m = d + 1, 0
    return f"{d}°{m:02d}′{'N' if lat else 'E'}" if m else f"{d}°{'N' if lat else 'E'}"


def rings_lonlat():
    ds = ogr.Open(str(BOUNDARY)); layer = ds.GetLayer(0); out = []
    for f in layer:
        g = f.GetGeometryRef()
        polys = [g.GetGeometryRef(i) for i in range(g.GetGeometryCount())] if g.GetGeometryName() == "MULTIPOLYGON" else [g]
        for p in polys:
            out.append(np.array(p.GetGeometryRef(0).GetPoints())[:, :2])
    return out


def north_arrow(ax, x, y, h=0.10):
    w = h * 0.42
    tip, bl, br, notch = (x, y + h), (x - w / 2, y), (x + w / 2, y), (x, y + h * 0.28)
    ax.add_patch(Polygon([tip, bl, notch], closed=True, fc="black", ec="black", lw=0.8, transform=ax.transAxes, zorder=10))
    ax.add_patch(Polygon([tip, br, notch], closed=True, fc="white", ec="black", lw=0.8, transform=ax.transAxes, zorder=10))
    ax.text(x, y + h + 0.01, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=11, weight="bold",
            family="serif", zorder=10)


def scale_bar(ax, lon0, lat0, km=20, seg=4):
    kpd = 111.32 * np.cos(np.deg2rad(22.6)); step = km / seg / kpd; hgt = 0.012
    for i in range(seg):
        ax.add_patch(Rectangle((lon0 + i * step, lat0), step, hgt, fc="black" if i % 2 == 0 else "white", ec="black",
                               lw=0.6, zorder=10))
    for d in (0, km / 2, km):
        ax.text(lon0 + d / kpd, lat0 + hgt + 0.008, f"{d:g}", ha="center", va="bottom", fontsize=7, zorder=10)
    ax.text(lon0 + km / kpd + 0.012, lat0 + hgt / 2, "km", va="center", fontsize=7, zorder=10)


def frame(ax, title):
    ax.set_xlim(EXT[0], EXT[1]); ax.set_ylim(EXT[2], EXT[3])
    ax.set_aspect(1 / np.cos(np.deg2rad(22.65)))
    xt = np.arange(90.75, 91.6, 0.25); yt = np.arange(22.0, 23.31, 0.25)
    ax.set_xticks(xt); ax.set_xticklabels([dms(v, False) for v in xt], fontsize=7)
    ax.set_yticks(yt); ax.set_yticklabels([dms(v, True) for v in yt], fontsize=7, rotation=90, va="center")
    ax.tick_params(top=True, right=True, labeltop=True, labelright=True, direction="in", length=3)
    for lab in ax.get_xticklabels(which="both"):
        lab.set_fontsize(7)
    ax.grid(color="0.6", lw=0.3, ls=":")
    ax.set_title(title, loc="left", fontsize=10, weight="bold")
    for r in rings_lonlat():
        ax.plot(r[:, 0], r[:, 1], color="0.2", lw=0.6, zorder=5)
    north_arrow(ax, 0.09, 0.83)
    scale_bar(ax, EXT[0] + 0.04, EXT[2] + 0.03)


def inventory_panels(path: Path) -> None:
    warped = gdal.Warp("", str(STACK_DIR / "inventory.tif"), format="MEM", dstSRS="EPSG:4326",
                       outputBounds=(EXT[0], EXT[2], EXT[1], EXT[3]), xRes=0.0006, yRes=0.0006,
                       resampleAlg="near", dstNodata=np.nan)
    inv = warped.GetRasterBand(1).ReadAsArray(); warped = None
    frame_pts, _ = load_points()
    src = osr.SpatialReference(); src.ImportFromEPSG(32646); dst = osr.SpatialReference(); dst.ImportFromEPSG(4326)
    for s in (src, dst):
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    ct = osr.CoordinateTransformation(src, dst)
    ll = np.array(ct.TransformPoints(frame_pts[["POINT_X", "POINT_Y"]].to_numpy()))[:, :2]
    fig, axes = plt.subplots(1, 2, figsize=(11, 7.6), dpi=300)
    axes[0].imshow(np.ma.masked_invalid(inv), extent=(EXT[0], EXT[1], EXT[2], EXT[3]), origin="upper",
                   cmap=ListedColormap(["#f3efe0", "#1f78b4"]), vmin=-0.5, vmax=1.5, interpolation="nearest", zorder=1)
    frame(axes[0], "(b) Sentinel-1 flood extent, 19–28 August 2024")
    axes[0].legend(handles=[Patch(fc="#1f78b4", ec="0.4", lw=0.4, label="Flooded (Δσ⁰ > 2 dB)"),
                            Patch(fc="#f3efe0", ec="0.4", lw=0.4, label="Not flooded"),
                            Line2D([0], [0], color="0.2", lw=0.8, label="District boundary")],
                   loc="lower right", fontsize=7.5, framealpha=0.95, title="Legend", title_fontsize=8)
    flood = frame_pts["Class"].to_numpy() == 1
    for r in rings_lonlat():
        axes[1].fill(r[:, 0], r[:, 1], color="#f7f5ee", zorder=1)
    axes[1].scatter(ll[~flood, 0], ll[~flood, 1], s=0.35, c="#2ca25f", lw=0, zorder=3)
    axes[1].scatter(ll[flood, 0], ll[flood, 1], s=0.35, c="#d7301f", lw=0, zorder=4)
    frame(axes[1], "(c) Flood inventory samples")
    axes[1].legend(handles=[Line2D([0], [0], marker="o", ls="", color="#d7301f", ms=4,
                                   label=f"Flood ({flood.sum():,})"),
                            Line2D([0], [0], marker="o", ls="", color="#2ca25f", ms=4,
                                   label=f"Non-flood ({(~flood).sum():,})"),
                            Line2D([0], [0], color="0.2", lw=0.8, label="District boundary")],
                   loc="lower right", fontsize=7.5, framealpha=0.95, title="Legend", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig1() -> None:
    panel = FIG / "fig1_inventory_panels.png"
    inventory_panels(panel)
    top = Image.open(PAPER / "Flood" / "SA.jpg"); top.draft("RGB", (5000, 4000)); top = top.convert("RGB")
    width = 4800
    top = top.resize((width, int(width * top.size[1] / top.size[0])), Image.LANCZOS)
    bottom = Image.open(panel).convert("RGB")
    bottom = bottom.resize((width, int(width * bottom.size[1] / bottom.size[0])), Image.LANCZOS)
    from PIL import ImageDraw, ImageFont
    try:
        f = ImageFont.truetype("arialbd.ttf", 64)
    except OSError:
        f = ImageFont.load_default()
    label_h, gap = 90, 50
    sheet = Image.new("RGB", (width, label_h + top.size[1] + gap + bottom.size[1]), "white")
    ImageDraw.Draw(sheet).text((10, 10), "(a) Study area", fill="black", font=f)
    sheet.paste(top, (0, label_h))
    sheet.paste(bottom, (0, label_h + top.size[1] + gap))
    sheet.save(FIG / "fig1_study_area_inventory.jpg", quality=92, dpi=(600, 600))
    print("fig1", sheet.size)


# ----------------------------------------------------------------------------- Fig. 2 (authors' style)
BROWN, GREEN, DKGREEN, PURPLE, NAVY, TEAL, SLATE = "#8c5a24", "#5b7f4a", "#384b32", "#5e4b6e", "#0d3866", "#0e5550", "#4a5a72"


def box(ax, x, y, w, h, text, color, rot=0, fs=9.5):
    ax.add_patch(Rectangle((x, y), w, h, fc=color, ec="black", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color="white", fontsize=fs, rotation=rot,
            linespacing=1.15)


def stack(ax, x, y_top, w, h, items, color, fs=9):
    for i, t in enumerate(items):
        box(ax, x, y_top - (i + 1) * h, w, h, t, color, fs=fs)
    return y_top - len(items) * h


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.1, color="black"))


def bracket(ax, x, y0, y1, side="right", d=0.12):
    s = 1 if side == "right" else -1
    ax.plot([x - s * d, x, x, x - s * d], [y1, y1, y0, y0], color="black", lw=1)


def fig2() -> None:
    fig, ax = plt.subplots(figsize=(15, 8.2), dpi=300)
    ax.set_xlim(0, 30); ax.set_ylim(0, 16.5); ax.axis("off")
    # data collection
    box(ax, 0.1, 6.0, 1.0, 4.2, "Data Collection", BROWN, rot=90, fs=10)
    box(ax, 4.1, 14.2, 4.2, 0.75, "Flood Inventory", "#16804a", fs=10)
    box(ax, 3.1, 1.5, 0.8, 10.9, "Flood Conditioning Factors (13)", GREEN, rot=90, fs=10)
    factors = ["Elevation", "Slope", "Aspect (sin, cos)", "Curvature", "TWI", "SPI", "HAND", "Drainage Density",
               "Distance to River", "LULC", "NDVI", "Precipitation", "Distance to Road"]
    stack(ax, 4.1, 12.4, 4.2, 0.835, factors, DKGREEN, fs=9)
    ax.plot([1.1, 2.0, 2.0], [8.1, 8.1, 14.57], color="black", lw=1)
    arrow(ax, (2.0, 14.57), (4.1, 14.57))
    ax.plot([2.0, 2.0], [8.1, 7.0], color="black", lw=1); arrow(ax, (2.0, 7.0), (3.1, 7.0))
    bracket(ax, 8.65, 1.5, 15.0)
    # common grid + label-free diagnostics
    arrow(ax, (8.65, 8.2), (9.4, 8.2))
    box(ax, 9.4, 5.6, 0.95, 5.2, "Common 30 m Grid &\nSample QC (n = 14,959)", BROWN, rot=90, fs=9)
    arrow(ax, (10.35, 8.2), (11.0, 8.2))
    ax.plot([11.0, 11.0], [0.8, 15.6], color="black", lw=1)
    box(ax, 11.3, 11.3, 0.95, 4.2, "Collinearity Screening\n(Spearman, VIF)", PURPLE, rot=90, fs=9)
    box(ax, 11.3, 6.1, 0.95, 4.4, "Spatial Autocorrelation\n(Variograms)", PURPLE, rot=90, fs=9)
    box(ax, 11.3, 0.9, 0.95, 4.4, "Spatial Blocks 10 km\n+ 3 km Buffer", PURPLE, rot=90, fs=9)
    bracket(ax, 12.6, 0.8, 15.6)
    # nested spatial CV
    arrow(ax, (12.6, 8.2), (13.2, 8.2))
    box(ax, 13.2, 4.6, 1.0, 7.2, "Nested 10-fold Spatial\nCross-Validation", BROWN, rot=90, fs=9.5)
    ax.plot([14.2, 14.9], [8.2, 8.2], color="black", lw=1)
    ax.plot([14.9, 14.9], [3.0, 13.6], color="black", lw=1)
    arrow(ax, (14.9, 13.6), (15.5, 13.6)); arrow(ax, (14.9, 3.0), (15.5, 3.0))
    box(ax, 15.5, 10.9, 0.8, 5.0, "Within Each Fold", GREEN, rot=90, fs=9.5)
    stack(ax, 16.4, 15.9, 5.2, 0.83,
          ["Imputation & Encoding (Train Folds)", "Inner Spatial CV Tuning (AP)", "Threshold (Inner OOF, max F1)",
           "Held-out Fold Evaluation", "Mean ± SD; Friedman / Wilcoxon", "Random-CV Baseline; Block Sizes"],
          NAVY, fs=7.8)
    box(ax, 15.5, 0.4, 0.8, 7.8, "Machine Learning Models", GREEN, rot=90, fs=9.5)
    stack(ax, 16.4, 8.2, 5.2, 0.866,
          ["Decision Tree", "Random Forest", "Extra Trees", "AdaBoost", "Gradient Boosting", "HistGradientBoosting",
           "XGBoost", "LightGBM", "CatBoost"], TEAL, fs=9)
    bracket(ax, 22.0, 0.4, 16.0)
    # results
    arrow(ax, (22.0, 8.2), (22.7, 8.2))
    box(ax, 22.7, 5.0, 1.0, 6.4, "Model Selection\n(Highest Mean AP)", BROWN, rot=90, fs=9.5)
    arrow(ax, (23.7, 8.2), (24.4, 8.2))
    ax.plot([24.4, 24.4], [3.4, 13.0], color="black", lw=1)
    arrow(ax, (24.4, 13.0), (25.0, 13.0)); arrow(ax, (24.4, 3.4), (25.0, 3.4))
    box(ax, 25.0, 10.6, 0.95, 4.8, "SHAP Analysis", SLATE, rot=90, fs=10)
    box(ax, 25.0, 0.6, 0.95, 5.6, "Flood Susceptibility Map\n(30 m, pixel-wise)", SLATE, rot=90, fs=9.5)
    arrow(ax, (25.95, 3.4), (26.6, 3.4))
    box(ax, 26.6, 0.6, 0.95, 5.6, "Uncertainty & Area\nof Applicability", SLATE, rot=90, fs=9.5)
    fig.savefig(FIG / "fig2_flowchart_v2.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
