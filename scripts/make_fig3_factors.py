"""Figure 3 (revised): conditioning-factor maps from the aligned 30 m stack, readable legends."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from osgeo import gdal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.dataset_v2 import LULC_NAMES, STACK_DIR  # noqa: E402

gdal.UseExceptions()
OUT = PROJECT_ROOT / "outputs" / "revision" / "figures"
PANELS = [
    ("Elevation", "Elevation (m)", "terrain", None),
    ("Slope", "Slope (°)", "YlOrBr", None),
    ("Aspect", "Aspect (° from north)", "hsv", None),
    ("Curvature", "Curvature (Laplacian, m; + = concave)", "RdBu_r", None),
    ("TWI", "TWI", "YlGnBu", None),
    ("SPI", "SPI", "PuBuGn", None),
    ("HAND", "HAND (m)", "viridis_r", None),
    ("Drainage_Density", "Drainage density (km/km²)", "Blues", None),
    ("Distance_to_River", "Distance to river (m)", "magma_r", None),
    ("LULC", "Land use/land cover", None, None),
    ("NDVI", "NDVI", "RdYlGn", None),
    ("Precipitation", "Precipitation (mm/yr, CHIRPS 2023–25)", "Blues", None),
    ("Distance_to_Road", "Distance to road (m)", "magma_r", None),
    ("inventory", "Flood inventory (Sentinel-1, Aug 2024)", None, None),
]
LULC_COLORS = {1: "#419bdf", 2: "#397d49", 4: "#7a87c6", 5: "#e49635", 7: "#c4281b", 8: "#a59b8f", 11: "#e3e2c3"}


def load(name: str, step: int = 3) -> tuple[np.ndarray, list[float]]:
    ds = gdal.Open(str(STACK_DIR / f"{name}.tif"))
    a = ds.GetRasterBand(1).ReadAsArray()[::step, ::step].astype(float)
    gt = ds.GetGeoTransform()
    ext = [gt[0] / 1000, (gt[0] + gt[1] * ds.RasterXSize) / 1000, (gt[3] + gt[5] * ds.RasterYSize) / 1000, gt[3] / 1000]
    return a, ext


def main() -> None:
    mask, _ = load("study_mask")
    fig, axes = plt.subplots(4, 4, figsize=(15, 19), dpi=300)
    letters = "abcdefghijklmnop"
    for i, (ax, (name, title, cmap, _)) in enumerate(zip(axes.ravel(), PANELS)):
        if name == "Aspect":
            s, _ = load("Aspect_sin")
            c, ext = load("Aspect_cos")
            a = np.degrees(np.arctan2(s, c)) % 360
            a[(s == 0) & (c == 0)] = np.nan
        else:
            a, ext = load(name)
        a[mask == 0] = np.nan
        if name == "LULC":
            codes = [k for k in LULC_COLORS if np.any(a == k)]
            cm = ListedColormap([LULC_COLORS[k] for k in codes])
            remap = np.full_like(a, np.nan)
            for j, k in enumerate(codes):
                remap[a == k] = j
            ax.imshow(remap, extent=ext, cmap=cm, vmin=-0.5, vmax=len(codes) - 0.5, interpolation="nearest")
            ax.legend(handles=[Patch(color=LULC_COLORS[k], label=f"{k}: {LULC_NAMES[k]}") for k in codes],
                      loc="lower left", fontsize=7, framealpha=0.9)
        elif name == "inventory":
            cm = ListedColormap(["#d9d9d9", "#08519c"])
            ax.imshow(a, extent=ext, cmap=cm, vmin=-0.5, vmax=1.5, interpolation="nearest")
            ax.legend(handles=[Patch(color="#08519c", label="Flooded"), Patch(color="#d9d9d9", label="Not flooded")],
                      loc="lower left", fontsize=8, framealpha=0.9)
        else:
            lo, hi = np.nanpercentile(a, [2, 98])
            if name in ("Distance_to_River", "Distance_to_Road", "HAND", "Slope", "Drainage_Density"):
                lo = 0
            im = ax.imshow(a, extent=ext, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
            cb.ax.tick_params(labelsize=8)
        ax.set_title(f"({letters[i]}) {title}", fontsize=11)
        ax.tick_params(labelsize=7)
        ax.set_xlabel("Easting (km)", fontsize=7)
        ax.set_ylabel("Northing (km)", fontsize=7)
        ax.set_aspect("equal")
    for ax in axes.ravel()[len(PANELS):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_conditioning_factors.png", bbox_inches="tight")
    fig.savefig(OUT / "fig3_conditioning_factors.jpg", bbox_inches="tight", pil_kwargs={"quality": 90})
    plt.close(fig)


if __name__ == "__main__":
    main()
