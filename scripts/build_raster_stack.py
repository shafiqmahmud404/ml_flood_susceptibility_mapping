"""Build an aligned 30 m conditioning-factor stack for Greater Noakhali.

Everything is derived from the layers in the ArcGIS project geodatabase (Flood.gdb)
and written as GeoTIFFs on ONE grid (EPSG:32646, 30 m, the SRTM-derived grid).
The same stack is then sampled at the inventory points, so the training table and
the wall-to-wall map are built from identical layers.

Changes relative to the layers used in the first submission:
* TWI and SPI are recomputed with a slope floor (tan(beta) >= 0.001), so flat cells
  are defined instead of NoData (the origin of TWI_missing / SPI_missing).
* Distance to river, distance to road and drainage density are recomputed natively at
  30 m (the originals were computed on a 391 m grid and resampled).
* HAND (Height Above Nearest Drainage) is added, from the filled DEM and D8 directions.
* Aspect is stored as sin/cos with flat cells (slope = 0) set to 0/0.

Run:  python scripts/build_raster_stack.py --gdb <Flood.gdb> --boundary <shp>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from osgeo import gdal, ogr, osr
from scipy import ndimage, signal

gdal.UseExceptions()
ogr.UseExceptions()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GDB = PROJECT_ROOT.parent / "Flood" / "Flood.gdb"
DEFAULT_BOUNDARY = PROJECT_ROOT / "data" / "boundary" / "NK_Feni_Lakshmipur.shp"
STACK_DIR = PROJECT_ROOT / "data" / "stack"
POINTS_PATH = PROJECT_ROOT / "data" / "raw" / "Flood_data.csv"
POINTS_OUT = PROJECT_ROOT / "data" / "processed_v2" / "flood_points_v2.csv"

STREAM_THRESHOLD_CELLS = 1000  # D8 flow-accumulation threshold (same as flowac_raste in Flood.gdb)
TAN_SLOPE_FLOOR = 0.001
DRAINAGE_RADIUS_M = 1000.0
CELL = 30.0

# D8 encoding used by ArcGIS Flow Direction: code -> (drow, dcol)
D8 = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}


def gdb_path(gdb: Path, name: str) -> str:
    return f'OpenFileGDB:"{gdb}":{name}'


class Grid:
    def __init__(self, reference: gdal.Dataset):
        self.gt = reference.GetGeoTransform()
        self.nx = reference.RasterXSize
        self.ny = reference.RasterYSize
        self.srs = osr.SpatialReference()
        self.srs.ImportFromEPSG(32646)
        self.wkt = self.srs.ExportToWkt()

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        x0, dx, _, y0, _, dy = self.gt
        return (x0, y0 + dy * self.ny, x0 + dx * self.nx, y0)

    def empty(self, dtype=gdal.GDT_Float32) -> gdal.Dataset:
        ds = gdal.GetDriverByName("MEM").Create("", self.nx, self.ny, 1, dtype)
        ds.SetGeoTransform(self.gt)
        ds.SetProjection(self.wkt)
        return ds

    def warp(self, source: str | gdal.Dataset, resample: str, src_nodata=None) -> np.ndarray:
        options = dict(
            format="MEM",
            outputBounds=self.bounds,
            xRes=CELL,
            yRes=CELL,
            dstSRS=self.wkt,
            resampleAlg=resample,
            outputType=gdal.GDT_Float32,
            dstNodata=np.nan,
        )
        if src_nodata is not None:
            options["srcNodata"] = src_nodata
        out = gdal.Warp("", source, **options)
        return out.GetRasterBand(1).ReadAsArray().astype(np.float32)

    def write(self, array: np.ndarray, path: Path, dtype=gdal.GDT_Float32, nodata=np.nan) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        ds = gdal.GetDriverByName("GTiff").Create(
            str(path), self.nx, self.ny, 1, dtype,
            options=["COMPRESS=DEFLATE", "PREDICTOR=2" if dtype != gdal.GDT_Float32 else "PREDICTOR=3", "TILED=YES"],
        )
        ds.SetGeoTransform(self.gt)
        ds.SetProjection(self.wkt)
        band = ds.GetRasterBand(1)
        band.SetNoDataValue(float(nodata))
        band.WriteArray(array)
        band.ComputeStatistics(False)
        ds.FlushCache()


def read_array(source: str, nodata_above: float | None = None) -> np.ndarray:
    ds = gdal.Open(source)
    band = ds.GetRasterBand(1)
    array = band.ReadAsArray().astype(np.float32)
    nodata = band.GetNoDataValue()
    if nodata is not None:
        array[array == np.float32(nodata)] = np.nan
    if nodata_above is not None:
        array[array > nodata_above] = np.nan
    return array


def mem_from_array(array: np.ndarray, like: gdal.Dataset) -> gdal.Dataset:
    ds = gdal.GetDriverByName("MEM").Create("", like.RasterXSize, like.RasterYSize, 1, gdal.GDT_Float32)
    ds.SetGeoTransform(like.GetGeoTransform())
    ds.SetProjection(like.GetProjection())
    ds.GetRasterBand(1).SetNoDataValue(np.nan)
    ds.GetRasterBand(1).WriteArray(array.astype(np.float32))
    return ds


def rasterize(grid: Grid, layer_source: str, layer_name: str | None, all_touched: bool) -> np.ndarray:
    target = grid.empty(gdal.GDT_Byte)
    vector = ogr.Open(layer_source)
    layer = vector.GetLayerByName(layer_name) if layer_name else vector.GetLayer(0)
    options = ["ALL_TOUCHED=TRUE"] if all_touched else []
    gdal.RasterizeLayer(target, [1], layer, burn_values=[1], options=options)
    return target.GetRasterBand(1).ReadAsArray().astype(bool)


def compute_hand(filled_dem: np.ndarray, flow_dir: np.ndarray, streams: np.ndarray) -> np.ndarray:
    """HAND by D8 pointer jumping: each cell inherits the elevation of the first stream cell downstream."""
    ny, nx = filled_dem.shape
    index = np.arange(ny * nx, dtype=np.int64).reshape(ny, nx)
    downstream = index.copy()
    rows, cols = np.indices((ny, nx))
    for code, (dr, dc) in D8.items():
        sel = flow_dir == code
        r2 = rows[sel] + dr
        c2 = cols[sel] + dc
        inside = (r2 >= 0) & (r2 < ny) & (c2 >= 0) & (c2 < nx)
        src = index[sel]
        downstream.ravel()[src[inside]] = r2[inside] * nx + c2[inside]
    pointer = downstream.ravel().copy()
    stream_flat = streams.ravel()
    pointer[stream_flat] = np.flatnonzero(stream_flat)  # stream cells point to themselves
    for _ in range(64):
        jumped = pointer[pointer]
        if np.array_equal(jumped, pointer):
            break
        pointer = jumped
    # Chains that end at the coast / grid edge / a sink without meeting a channel use that
    # terminal outlet cell as the drainage reference (the sea is the receiving water body).
    hand = filled_dem.ravel() - filled_dem.ravel()[pointer]
    return np.clip(hand, 0, None).reshape(ny, nx).astype(np.float32)


def fill_native_gaps(source: str) -> gdal.Dataset:
    """CHIRPS is land-only: fill sea/coastal NoData from the nearest valid cell before resampling."""
    src = gdal.Open(source)
    array = src.GetRasterBand(1).ReadAsArray().astype(np.float32)
    nodata = src.GetRasterBand(1).GetNoDataValue()
    invalid = ~np.isfinite(array) | (array > 1e30)
    if nodata is not None:
        invalid |= array == np.float32(nodata)
    _, (ri, ci) = ndimage.distance_transform_edt(invalid, return_indices=True)
    filled = array[ri, ci]
    return mem_from_array(filled, src)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gdb", type=Path, default=DEFAULT_GDB)
    parser.add_argument("--boundary", type=Path, default=DEFAULT_BOUNDARY)
    args = parser.parse_args()
    gdb = args.gdb

    reference = gdal.Open(gdb_path(gdb, "elv_ProjectRaster"))
    grid = Grid(reference)
    print(f"grid {grid.nx}x{grid.ny} bounds {grid.bounds}")

    mask = rasterize(grid, str(args.boundary), None, all_touched=False)
    print(f"study-area cells: {mask.sum():,} ({mask.sum() * CELL * CELL / 1e6:.1f} km2)")

    layers: dict[str, np.ndarray] = {}

    # --- Topographic factors (already on the reference grid) ---
    elevation = read_array(gdb_path(gdb, "elv_ProjectRaster"), nodata_above=1000)
    slope = read_array(gdb_path(gdb, "slope_ProjectRaster"))
    aspect = read_array(gdb_path(gdb, "aspct_ProjectRaster"))
    curvature = read_array(gdb_path(gdb, "crvtre_ProjectRaster"))
    layers["Elevation"] = elevation
    layers["Slope"] = slope
    flat = (slope <= 0) | (aspect < 0)
    radians = np.deg2rad(np.mod(aspect, 360.0))
    layers["Aspect_sin"] = np.where(flat, 0.0, np.sin(radians)).astype(np.float32)
    layers["Aspect_cos"] = np.where(flat, 0.0, np.cos(radians)).astype(np.float32)
    layers["Aspect_sin"][np.isnan(aspect)] = np.nan
    layers["Aspect_cos"][np.isnan(aspect)] = np.nan
    layers["Curvature"] = curvature

    # --- Hydrological factors ---
    # TWI / SPI on the native SRTM grid (where D8 accumulation was computed), then projected
    # with nearest neighbour exactly like the original layers -- but with a slope floor.
    acc_ds = gdal.Open(gdb_path(gdb, "FlowAcc_Flow1"))
    flow_acc = read_array(gdb_path(gdb, "FlowAcc_Flow1"), nodata_above=1e30)
    slope_native = read_array(gdb_path(gdb, "Extract_Slop1"), nodata_above=1e30)
    specific_area = (np.nan_to_num(flow_acc, nan=0.0) + 1.0) * CELL  # A_s = (acc + 1) * cell area / contour width
    tan_beta = np.maximum(np.tan(np.deg2rad(np.nan_to_num(slope_native, nan=0.0))), TAN_SLOPE_FLOOR)
    twi_native = np.log(specific_area / tan_beta).astype(np.float32)
    spi_native = np.log(specific_area * tan_beta).astype(np.float32)
    twi_native[np.isnan(slope_native)] = np.nan
    spi_native[np.isnan(slope_native)] = np.nan
    layers["TWI"] = grid.warp(mem_from_array(twi_native, acc_ds), "near")
    layers["SPI"] = grid.warp(mem_from_array(spi_native, acc_ds), "near")

    streams_native = gdal.Open(gdb_path(gdb, "flowac_raste")).ReadAsArray() == 1
    streams = grid.warp(gdb_path(gdb, "flowac_raste"), "near") == 1
    layers["Distance_to_River"] = (ndimage.distance_transform_edt(~streams) * CELL).astype(np.float32)
    radius_px = int(round(DRAINAGE_RADIUS_M / CELL))
    yy, xx = np.mgrid[-radius_px:radius_px + 1, -radius_px:radius_px + 1]
    disk = (xx ** 2 + yy ** 2 <= radius_px ** 2).astype(np.float32)
    stream_length_m = signal.fftconvolve(streams.astype(np.float32) * CELL, disk, mode="same")
    window_area_km2 = disk.sum() * CELL * CELL / 1e6
    layers["Drainage_Density"] = np.clip(stream_length_m / 1000.0 / window_area_km2, 0, None).astype(np.float32)

    filled_ds = gdal.Open(gdb_path(gdb, "Fill_Extract1"))
    filled = filled_ds.GetRasterBand(1).ReadAsArray().astype(np.float64)
    flow_dir = gdal.Open(gdb_path(gdb, "FlowDir_Fill1")).ReadAsArray()
    hand_native = compute_hand(filled, flow_dir, streams_native)
    layers["HAND"] = grid.warp(mem_from_array(hand_native, filled_ds), "bilinear")

    # --- Environmental and anthropogenic factors ---
    lulc = grid.warp(gdb_path(gdb, "Extract_46Q_1"), "mode", src_nodata=0)
    lulc[(lulc == 0) | (lulc > 11)] = np.nan
    layers["LULC"] = lulc
    layers["NDVI"] = grid.warp(gdb_path(gdb, "ndvi_ProjectRaster"), "bilinear")
    layers["Precipitation"] = grid.warp(fill_native_gaps(gdb_path(gdb, "Extract_Prec1")), "bilinear")
    roads = rasterize(grid, str(gdb), "Road", all_touched=True)
    layers["Distance_to_Road"] = (ndimage.distance_transform_edt(~roads) * CELL).astype(np.float32)

    inventory = read_array(gdb_path(gdb, "inventory_ProjectRaster"))
    inventory[inventory > 1] = np.nan

    # --- Write ---
    STACK_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, array in layers.items():
        array = array.astype(np.float32)
        array[~mask] = np.nan
        layers[name] = array
        grid.write(array, STACK_DIR / f"{name}.tif")
        inside = array[mask]
        summary[name] = {
            "missing_in_mask_pct": float(np.isnan(inside).mean() * 100),
            "min": float(np.nanmin(inside)),
            "median": float(np.nanmedian(inside)),
            "max": float(np.nanmax(inside)),
        }
        print(f"{name:18s} missing {summary[name]['missing_in_mask_pct']:6.3f}%  "
              f"min {summary[name]['min']:.4g} med {summary[name]['median']:.4g} max {summary[name]['max']:.4g}")
    inventory[~mask] = np.nan
    grid.write(inventory, STACK_DIR / "inventory.tif")
    grid.write(mask.astype(np.uint8), STACK_DIR / "study_mask.tif", dtype=gdal.GDT_Byte, nodata=0)

    meta = {
        "crs": "EPSG:32646",
        "cell_size_m": CELL,
        "geotransform": grid.gt,
        "shape": [grid.ny, grid.nx],
        "study_area_km2": float(mask.sum() * CELL * CELL / 1e6),
        "stream_threshold_cells": STREAM_THRESHOLD_CELLS,
        "tan_slope_floor": TAN_SLOPE_FLOOR,
        "drainage_density_radius_m": DRAINAGE_RADIUS_M,
        "resampling": {
            "LULC": "mode (10 m -> 30 m)",
            "NDVI": "bilinear",
            "Precipitation": "bilinear (CHIRPS 0.05 deg -> 30 m)",
            "HAND": "bilinear (computed on native SRTM grid)",
            "flow accumulation / streams": "nearest",
        },
        "layers": summary,
    }
    (STACK_DIR / "stack_meta.json").write_text(json.dumps(meta, indent=2))

    # --- Sample the inventory points ---
    points = pd.read_csv(POINTS_PATH)
    x0, dx, _, y0, _, dy = grid.gt
    cols = np.floor((points["POINT_X"] - x0) / dx).astype(int)
    rows = np.floor((points["POINT_Y"] - y0) / dy).astype(int)
    inside = (rows >= 0) & (rows < grid.ny) & (cols >= 0) & (cols < grid.nx)
    if not inside.all():
        print(f"WARNING: {int((~inside).sum())} points fall outside the grid", file=sys.stderr)
    r = rows.clip(0, grid.ny - 1).to_numpy()
    c = cols.clip(0, grid.nx - 1).to_numpy()
    out = points[["POINT_X", "POINT_Y"]].copy()
    for name, array in layers.items():
        out[name] = array[r, c]
    out["in_study_area"] = mask[r, c]
    out["inventory_pixel"] = inventory[r, c]
    out["cell_id"] = r * grid.nx + c
    out["Class"] = points["Class"]
    POINTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(POINTS_OUT, index=False)
    labelled = out.dropna(subset=["Class"])
    agree = (labelled["Class"] == labelled["inventory_pixel"]).mean()
    out["duplicate_cell"] = out.duplicated(subset=["cell_id"], keep="first") & out["Class"].notna()
    out.to_csv(POINTS_OUT, index=False)
    print(f"points: {len(out)} | labelled {len(labelled)} | outside mask {int((~out['in_study_area']).sum())} | "
          f"duplicate cells {int(labelled['cell_id'].duplicated().sum())} | Class==inventory pixel {agree:.3f}")
    for name in layers:
        print(f"  point NaN {name:18s} {int(labelled[name].isna().sum())}")


if __name__ == "__main__":
    main()
