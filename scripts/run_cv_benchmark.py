"""Run the revision CV benchmark (resumable; appends to outputs/revision/cv/fold_metrics.csv).

Examples
  python scripts/run_cv_benchmark.py --protocol random --tag random
  python scripts/run_cv_benchmark.py --protocol spatial --block-km 10 --buffer-km 3 --tag spatial_10km
  python scripts/run_cv_benchmark.py --protocol nested  --block-km 10 --buffer-km 3 --tag nested_10km
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import cv_benchmark  # noqa: E402
from src.dataset_v2 import load_points  # noqa: E402


def district_labels(frame):
    """District name of each sample (point-in-polygon on the study-area boundary, UTM 46N)."""
    from osgeo import ogr, osr
    ds = ogr.Open(str(PROJECT_ROOT / "data" / "boundary" / "NK_Feni_Lakshmipur.shp"))
    layer = ds.GetLayer(0)
    src = layer.GetSpatialRef(); dst = osr.SpatialReference(); dst.ImportFromEPSG(32646)
    for s in (src, dst):
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    ct = osr.CoordinateTransformation(src, dst)
    polys = []
    for f in layer:
        g = f.GetGeometryRef().Clone(); g.Transform(ct); polys.append((f.GetField("shapeName"), g))
    out = []
    for x, y in zip(frame["POINT_X"], frame["POINT_Y"]):
        pt = ogr.Geometry(ogr.wkbPoint); pt.AddPoint_2D(float(x), float(y))
        hit = [n for n, g in polys if g.Contains(pt)]
        out.append(hit[0] if hit else min(polys, key=lambda p: p[1].Distance(pt))[0])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["random", "spatial", "nested", "district"], required=True)
    parser.add_argument("--baselines", action="store_true", help="run the simple reference models instead")
    parser.add_argument("--points", type=Path, default=None, help="alternative sample table (review variants)")
    parser.add_argument("--block-km", type=float, default=10.0)
    parser.add_argument("--buffer-km", type=float, default=3.0)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--model-jobs", type=int, default=2)
    parser.add_argument("--search-jobs", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "revision" / "cv")
    parser.add_argument("--max-folds", type=int, default=None, help="smoke-test only")
    args = parser.parse_args()

    frame, audit = load_points(args.points) if args.points else load_points()
    print(audit, flush=True)
    if args.protocol == "district":
        frame["district"] = district_labels(frame)
        print(frame["district"].value_counts().to_dict(), flush=True)
    models = (cv_benchmark.baseline_definitions(args.model_jobs) if args.baselines
              else cv_benchmark.model_definitions(args.model_jobs))
    if args.models:
        models = [m for m in models if m.name in args.models]
    cv_benchmark.run_protocol(
        frame=frame,
        protocol=args.protocol,
        block_m=args.block_km * 1000,
        buffer_m=args.buffer_km * 1000,
        models=models,
        out_dir=args.out_dir,
        search_jobs=args.search_jobs,
        tag=args.tag,
        max_folds=args.max_folds,
    )


if __name__ == "__main__":
    main()
