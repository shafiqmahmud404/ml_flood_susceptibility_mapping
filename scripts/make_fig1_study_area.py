"""Figure 1 (revised): study-area map with legend, hydrographic labels, sharp insets and a correct graticule."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from osgeo import gdal, ogr

gdal.UseExceptions()
ogr.UseExceptions()
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = PROJECT_ROOT / "outputs" / "revision" / "figures"
BOUNDARY = PROJECT_ROOT / "data" / "boundary" / "NK_Feni_Lakshmipur.shp"
GIS = Path(r"D:\GIS")
BD_ADM0 = GIS / "Admin" / "bgd_adm_bbs_20201113_SHP" / "bgd_admbnda_adm0_bbs_20201113.shp"
BD_ADM2 = GIS / "Admin" / "bgd_adm_bbs_20201113_SHP" / "bgd_admbnda_adm2_bbs_20201113.shp"
LAND = GIS / "QGIS" / "ne_10m_land.shp"
WATER = GIS / "gis_osm_water_a_free_1.shp"
STACK = PROJECT_ROOT / "data" / "stack"
EXTENT = (90.55, 91.65, 21.95, 23.35)  # lon_min, lon_max, lat_min, lat_max
DISTRICT_COLORS = {"Feni": "#d95f02", "Lakshmipur": "#7570b3", "Noakhali": "#1b9e77"}


def geometry_paths(geometry) -> list[MplPath]:
    name = geometry.GetGeometryName()
    polygons = [geometry.GetGeometryRef(i) for i in range(geometry.GetGeometryCount())] if name == "MULTIPOLYGON" else [geometry]
    paths = []
    for polygon in polygons:
        vertices, codes = [], []
        for r in range(polygon.GetGeometryCount()):
            ring = np.array(polygon.GetGeometryRef(r).GetPoints())[:, :2]
            vertices.append(ring)
            codes.append([MplPath.MOVETO] + [MplPath.LINETO] * (len(ring) - 2) + [MplPath.CLOSEPOLY])
        if vertices:
            paths.append(MplPath(np.vstack(vertices), np.concatenate(codes)))
    return paths


def read_layer(path: Path, bbox=None, attr=None, min_area=0.0):
    ds = ogr.Open(str(path))
    layer = ds.GetLayer(0)
    if bbox:
        layer.SetSpatialFilterRect(bbox[0], bbox[2], bbox[1], bbox[3])
    items = []
    for feature in layer:
        geometry = feature.GetGeometryRef()
        if geometry is None or (min_area and geometry.GetArea() < min_area):
            continue
        items.append((feature.GetField(attr) if attr else None, geometry.Clone()))
    return items


def add_polygons(axis, items, **kw):
    for _, geometry in items:
        for path in geometry_paths(geometry):
            axis.add_patch(PathPatch(path, **kw))


def dms(value: float, is_lat: bool) -> str:
    deg = int(np.floor(value + 1e-9))
    minutes = int(round((value - deg) * 60))
    if minutes == 60:
        deg, minutes = deg + 1, 0
    return f"{deg}°{minutes:02d}′{'N' if is_lat else 'E'}"


def dem_lonlat() -> tuple[np.ndarray, list[float]]:
    warped = gdal.Warp("", str(STACK / "Elevation.tif"), format="MEM", dstSRS="EPSG:4326",
                       outputBounds=(EXTENT[0], EXTENT[2], EXTENT[1], EXTENT[3]), xRes=0.0009, yRes=0.0009,
                       resampleAlg="bilinear", dstNodata=np.nan)
    return warped.GetRasterBand(1).ReadAsArray(), [EXTENT[0], EXTENT[1], EXTENT[2], EXTENT[3]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    districts = read_layer(BOUNDARY, attr="shapeName")
    land = read_layer(LAND, bbox=(80, 100, 5, 30))
    water = read_layer(WATER, bbox=EXTENT, min_area=2e-6)
    bd = read_layer(BD_ADM0)
    adm2 = read_layer(BD_ADM2)

    fig = plt.figure(figsize=(10, 9.2), dpi=300)
    main_ax = fig.add_axes([0.33, 0.06, 0.64, 0.9])
    lat0 = np.deg2rad(np.mean(EXTENT[2:]))
    main_ax.set_facecolor("#cfe3f3")  # sea
    add_polygons(main_ax, land, facecolor="#f2efe6", edgecolor="none", zorder=1)
    dem, ext = dem_lonlat()
    shaded = LightSource(azdeg=315, altdeg=45).shade(np.nan_to_num(dem, nan=0), cmap=plt.get_cmap("YlGn_r"),
                                                    vert_exag=1.5, blend_mode="soft", vmin=-2, vmax=20)
    shaded[np.isnan(dem)] = [0, 0, 0, 0]
    main_ax.imshow(shaded, extent=ext, origin="upper", zorder=2, interpolation="bilinear")
    add_polygons(main_ax, water, facecolor="#6baed6", edgecolor="none", zorder=3)
    for name, geometry in districts:
        for path in geometry_paths(geometry):
            main_ax.add_patch(PathPatch(path, facecolor="none", edgecolor=DISTRICT_COLORS[name], lw=1.8, zorder=4))
    labels = {"Feni": (91.42, 23.02), "Lakshmipur": (90.80, 22.95), "Noakhali": (91.10, 22.78)}
    for name, (x, y) in labels.items():
        main_ax.text(x, y, name, fontsize=11, weight="bold", color=DISTRICT_COLORS[name], ha="center", zorder=6,
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))
    for text, (x, y), rot, size in [("Meghna Estuary", (90.70, 22.42), 62, 10), ("Bay of Bengal", (91.42, 22.17), 0, 12),
                                    ("Hatiya Island", (91.24, 22.30), 0, 8.5), ("Sandwip\n(Chattogram)", (91.47, 22.48), 0, 7.5)]:
        main_ax.text(x, y, text, fontsize=size, style="italic", color="#08519c", rotation=rot, ha="center", zorder=6,
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.6))
    main_ax.set_xlim(EXTENT[0], EXTENT[1])
    main_ax.set_ylim(EXTENT[2], EXTENT[3])
    main_ax.set_aspect(1 / np.cos(lat0))
    xt = np.arange(90.75, 91.6, 0.25)
    yt = np.arange(22.0, 23.3, 0.25)
    main_ax.set_xticks(xt)
    main_ax.set_xticklabels([dms(v, False) for v in xt], fontsize=8)
    main_ax.set_yticks(yt)
    main_ax.set_yticklabels([dms(v, True) for v in yt], fontsize=8)
    main_ax.grid(color="white", lw=0.4, ls="--", alpha=0.8, zorder=5)
    main_ax.tick_params(top=True, right=True, labeltop=True, labelright=True)

    # scale bar (20 km) and north arrow
    km_per_deg = 111.32 * np.cos(lat0)
    x0, y0 = 91.32, 22.06
    for i, color in enumerate(["black", "white", "black", "white"]):
        main_ax.add_patch(Rectangle((x0 + i * 5 / km_per_deg, y0), 5 / km_per_deg, 0.012, facecolor=color,
                                    edgecolor="black", lw=0.6, zorder=7))
    for d in (0, 10, 20):
        main_ax.text(x0 + d / km_per_deg, y0 + 0.02, str(d), fontsize=7.5, ha="center", zorder=7)
    main_ax.text(x0 + 20 / km_per_deg + 0.012, y0 + 0.002, "km", fontsize=7.5, zorder=7)
    main_ax.annotate("N", xy=(91.58, 23.30), xytext=(91.58, 23.21), ha="center", fontsize=12, weight="bold",
                     arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5), zorder=7)

    handles = [Line2D([0], [0], color=c, lw=2, label=f"{n} District") for n, c in DISTRICT_COLORS.items()]
    handles += [Patch(facecolor="#6baed6", label="Rivers, khals and water bodies (OSM)"),
                Patch(facecolor="#cfe3f3", label="Sea / estuary"),
                Patch(facecolor="#f2efe6", label="Land outside study area")]
    legend1 = main_ax.legend(handles=handles, loc="upper left", fontsize=7.5, framealpha=0.92, title="Legend",
                             title_fontsize=8)
    main_ax.add_artist(legend1)
    sm = plt.cm.ScalarMappable(cmap="YlGn_r", norm=plt.Normalize(-2, 20))
    cax = fig.add_axes([0.375, 0.10, 0.012, 0.16])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("SRTM elevation (m)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)

    # Inset A: Bangladesh in South Asia
    ax_a = fig.add_axes([0.02, 0.55, 0.28, 0.38])
    ax_a.set_facecolor("#cfe3f3")
    add_polygons(ax_a, land, facecolor="#e7e1d1", edgecolor="#9e9e9e", lw=0.3)
    add_polygons(ax_a, bd, facecolor="#e6550d", edgecolor="black", lw=0.4)
    ax_a.set_xlim(80, 99)
    ax_a.set_ylim(15, 30)
    ax_a.set_aspect(1 / np.cos(np.deg2rad(22)))
    ax_a.set_title("(a) Bangladesh in South Asia", fontsize=8.5)
    ax_a.text(81.5, 26.5, "India", fontsize=8, color="#555")
    ax_a.text(95.0, 21.0, "Myanmar", fontsize=8, color="#555")
    ax_a.text(87.0, 18.5, "Bay of Bengal", fontsize=7.5, style="italic", color="#08519c")
    ax_a.tick_params(labelsize=6)

    # Inset B: Greater Noakhali within Bangladesh
    ax_b = fig.add_axes([0.02, 0.08, 0.28, 0.42])
    ax_b.set_facecolor("#cfe3f3")
    add_polygons(ax_b, land, facecolor="#e7e1d1", edgecolor="none")
    add_polygons(ax_b, adm2, facecolor="#fdf6e3", edgecolor="#9e9e9e", lw=0.25)
    for name, geometry in districts:
        for path in geometry_paths(geometry):
            ax_b.add_patch(PathPatch(path, facecolor=DISTRICT_COLORS[name], edgecolor="black", lw=0.4))
    ax_b.add_patch(Rectangle((EXTENT[0], EXTENT[2]), EXTENT[1] - EXTENT[0], EXTENT[3] - EXTENT[2], fill=False,
                             edgecolor="red", lw=1.0))
    ax_b.set_xlim(88.0, 92.7)
    ax_b.set_ylim(20.6, 26.7)
    ax_b.set_aspect(1 / np.cos(np.deg2rad(23.5)))
    ax_b.set_title("(b) Greater Noakhali in Bangladesh", fontsize=8.5)
    ax_b.text(89.6, 24.0, "BANGLADESH", fontsize=7.5, color="#555", rotation=0)
    ax_b.tick_params(labelsize=6)
    main_ax.set_title("(c) Greater Noakhali study area (Noakhali, Lakshmipur and Feni districts)", fontsize=10)
    fig.savefig(OUT / "fig1_study_area.png", bbox_inches="tight")
    fig.savefig(OUT / "fig1_study_area.jpg", bbox_inches="tight", pil_kwargs={"quality": 92})
    plt.close(fig)
    lon = [g.GetEnvelope() for _, g in districts]
    print("extent lon %.4f-%.4f lat %.4f-%.4f" % (min(e[0] for e in lon), max(e[1] for e in lon),
                                                 min(e[2] for e in lon), max(e[3] for e in lon)))


if __name__ == "__main__":
    main()
