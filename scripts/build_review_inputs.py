"""Pre-event predictors (M1) and flood-threshold variants (M2) on the study grid.

Inputs (GEE exports in ../revision, larger extent than the study area; warped + clipped to the 30 m grid):
  LULC_Esri_2023.tif, NDVI_S2_2023_2024Jul.tif, CHIRPS_mean_annual_2000_2023.tif,
  S1_backscatter_difference_Aug2024.tif (bands dVV, dVH, dVV_dry; pre - post, dB)
Outputs:
  data/stack/{LULC_pre,NDVI_pre,Precipitation_pre}.tif
  data/processed_v2/flood_points_preevent.csv            (LULC/NDVI/Precipitation replaced)
  data/processed_v2/flood_points_label_<variant>.csv     (Class replaced by threshold variant)
  outputs/revision/tables/inventory_threshold_sensitivity.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from osgeo import gdal
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset_v2 import STACK_DIR  # noqa: E402

gdal.UseExceptions()
GEE = ROOT.parent / "revision"
PTS = ROOT / "data" / "processed_v2"
TAB = ROOT / "outputs" / "revision" / "tables"


def grid():
    ref = gdal.Open(str(STACK_DIR / "study_mask.tif"))
    gt, nx, ny, wkt = ref.GetGeoTransform(), ref.RasterXSize, ref.RasterYSize, ref.GetProjection()
    mask = ref.GetRasterBand(1).ReadAsArray().astype(bool)
    ref = None
    return gt, nx, ny, wkt, mask


def warp(src, alg, gt, nx, ny, wkt, band=1, src_nodata=None):
    b = (gt[0], gt[3] + gt[5] * ny, gt[0] + gt[1] * nx, gt[3])
    opts = dict(format="MEM", outputBounds=b, xRes=gt[1], yRes=abs(gt[5]), dstSRS=wkt, resampleAlg=alg,
                outputType=gdal.GDT_Float32, dstNodata=np.nan, srcBands=[band])
    if src_nodata is not None:
        opts["srcNodata"] = src_nodata
    ds = gdal.Warp("", src if isinstance(src, gdal.Dataset) else str(src), **opts)
    a = ds.GetRasterBand(1).ReadAsArray(); ds = None
    return a


def write(a, name, gt, wkt):
    ds = gdal.GetDriverByName("GTiff").Create(str(STACK_DIR / f"{name}.tif"), a.shape[1], a.shape[0], 1,
                                              gdal.GDT_Float32, options=["COMPRESS=DEFLATE", "TILED=YES"])
    ds.SetGeoTransform(gt); ds.SetProjection(wkt)
    b = ds.GetRasterBand(1); b.SetNoDataValue(float("nan")); b.WriteArray(a.astype(np.float32)); ds = None


def otsu(v):
    v = v[np.isfinite(v)]
    v = np.clip(v, np.percentile(v, 0.5), np.percentile(v, 99.5))
    hist, edges = np.histogram(v, 512)
    c = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist); w1 = w0[-1] - w0
    m0 = np.cumsum(hist * c) / np.maximum(w0, 1); m1 = (np.sum(hist * c) - np.cumsum(hist * c)) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def main() -> None:
    gt, nx, ny, wkt, mask = grid()
    lulc = warp(GEE / "LULC_Esri_2023.tif", "mode", gt, nx, ny, wkt, src_nodata=0)
    lulc[(lulc == 0) | (lulc > 11)] = np.nan
    ndvi = warp(GEE / "NDVI_S2_2023_2024Jul.tif", "average", gt, nx, ny, wkt)
    ch_ds = gdal.Open(str(GEE / "CHIRPS_mean_annual_2000_2023.tif"))
    ch = ch_ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
    bad = ~np.isfinite(ch)
    _, (ri, ci) = ndimage.distance_transform_edt(bad, return_indices=True)
    mem = gdal.GetDriverByName("MEM").Create("", ch.shape[1], ch.shape[0], 1, gdal.GDT_Float32)
    mem.SetGeoTransform(ch_ds.GetGeoTransform()); mem.SetProjection(ch_ds.GetProjection())
    mem.GetRasterBand(1).WriteArray(ch[ri, ci]); ch_ds = None
    precip = warp(mem, "bilinear", gt, nx, ny, wkt)
    for a, name in ((lulc, "LULC_pre"), (ndvi, "NDVI_pre"), (precip, "Precipitation_pre")):
        a[~mask] = np.nan
        write(a, name, gt, wkt)
        print(f"{name}: missing in mask {np.isnan(a[mask]).mean() * 100:.3f}%, range {np.nanmin(a[mask]):.3g}–{np.nanmax(a[mask]):.3g}")

    pts = pd.read_csv(PTS / "flood_points_v2.csv")
    rows = ((pts.POINT_Y - gt[3]) / gt[5]).astype(int).to_numpy()
    cols = ((pts.POINT_X - gt[0]) / gt[1]).astype(int).to_numpy()
    rows = rows.clip(0, ny - 1); cols = cols.clip(0, nx - 1)
    pre = pts.copy()
    old_lulc = pts["LULC"].copy()
    pre["LULC"], pre["NDVI"], pre["Precipitation"] = lulc[rows, cols], ndvi[rows, cols], precip[rows, cols]
    pre.to_csv(PTS / "flood_points_preevent.csv", index=False)
    ok = pre.LULC.notna() & old_lulc.notna()
    print(f"LULC 2023 vs 2024 agreement at samples: {(pre.LULC[ok] == old_lulc[ok]).mean():.3f}")
    print("LULC class change 2023 -> 2024 at samples:")
    print(pd.crosstab(pre.LULC[ok].astype(int), old_lulc[ok].astype(int)).to_string())
    print(f"NDVI pre vs 2023-25 Spearman: {pre.NDVI.corr(pts.NDVI, method='spearman'):.3f}; "
          f"precip clim vs 2023-25: {pre.Precipitation.corr(pts.Precipitation, method='spearman'):.3f}")

    # ------------------------------------------------------------------ M2: threshold variants
    d = {n: warp(GEE / "S1_backscatter_difference_Aug2024.tif", "near", gt, nx, ny, wkt, band=b)
         for b, n in ((1, "dVV"), (2, "dVH"), (3, "dVV_dry"))}
    inv_ds = gdal.Open(str(STACK_DIR / "inventory.tif")); inv = inv_ds.GetRasterBand(1).ReadAsArray(); inv_ds = None
    valid = mask & np.isfinite(inv) & np.isfinite(d["dVV"])
    t_otsu = otsu(d["dVV"][valid])
    variants = {"VV_1.5dB": d["dVV"] > 1.5, "VV_2dB": d["dVV"] > 2.0, "VV_3dB": d["dVV"] > 3.0,
                f"VV_Otsu_{t_otsu:.2f}dB": d["dVV"] > t_otsu, "VH_3dB": d["dVH"] > 3.0,
                "VV_2dB_dry_reference": d["dVV_dry"] > 2.0}
    out = []
    orig = inv[valid] == 1
    for name, lab in variants.items():
        l = lab[valid]
        tp, fp = float((l & orig).sum()), float((l & ~orig).sum())
        fn, tn = float((~l & orig).sum()), float((~l & ~orig).sum())
        n = tp + fp + fn + tn
        po = (tp + tn) / n; pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
        out.append({"variant": name, "flooded_pct": float(l.mean() * 100),
                    "agreement_with_inventory": float(po), "kappa_with_inventory": float((po - pe) / (1 - pe))})
        cls = lab[rows, cols].astype(float)
        cls[~np.isfinite(d["dVV"][rows, cols])] = np.nan
        v = pts.copy(); v["Class"] = np.where(pts["Class"].notna(), cls, np.nan)
        v.to_csv(PTS / f"flood_points_label_{name}.csv", index=False)
    res = pd.DataFrame(out)
    res.to_csv(TAB / "inventory_threshold_sensitivity.csv", index=False)
    print(res.to_string(index=False))
    print(f"Otsu threshold on dVV: {t_otsu:.2f} dB")


if __name__ == "__main__":
    main()
