"""Revised (v2) modelling table: points sampled from the aligned 30 m stack."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POINTS_V2 = PROJECT_ROOT / "data" / "processed_v2" / "flood_points_v2.csv"
STACK_DIR = PROJECT_ROOT / "data" / "stack"

CONTINUOUS = [
    "Elevation",
    "Slope",
    "Aspect_sin",
    "Aspect_cos",
    "Curvature",
    "TWI",
    "SPI",
    "HAND",
    "Drainage_Density",
    "Distance_to_River",
    "NDVI",
    "Precipitation",
    "Distance_to_Road",
]
CATEGORICAL = ["LULC"]
FEATURES = CONTINUOUS + CATEGORICAL
TARGET = "Class"
XY = ["POINT_X", "POINT_Y"]

# Esri Sentinel-2 10 m Land Use/Land Cover class codes
LULC_NAMES = {
    1: "Water",
    2: "Trees",
    4: "Flooded vegetation",
    5: "Crops",
    7: "Built area",
    8: "Bare ground",
    9: "Snow/ice",
    10: "Clouds",
    11: "Rangeland",
}

PRETTY = {
    "Elevation": "Elevation",
    "Slope": "Slope",
    "Aspect_sin": "Aspect (sin)",
    "Aspect_cos": "Aspect (cos)",
    "Curvature": "Curvature",
    "TWI": "TWI",
    "SPI": "SPI",
    "HAND": "HAND",
    "Drainage_Density": "Drainage density",
    "Distance_to_River": "Distance to river",
    "NDVI": "NDVI",
    "Precipitation": "Precipitation",
    "Distance_to_Road": "Distance to road",
    "LULC": "LULC",
}


def pretty_name(feature: str) -> str:
    if feature.startswith("LULC="):
        code = int(float(feature.split("=", 1)[1]))
        return f"LULC: {LULC_NAMES.get(code, code)}"
    return PRETTY.get(feature, feature)


def load_points(path: Path = POINTS_V2) -> tuple[pd.DataFrame, dict[str, int]]:
    raw = pd.read_csv(path)
    audit = {"sampled_points": int(len(raw))}
    frame = raw.dropna(subset=[TARGET])
    audit["missing_target_dropped"] = int(len(raw) - len(frame))
    before = len(frame)
    frame = frame[frame["in_study_area"].astype(bool)]
    audit["outside_study_area_dropped"] = int(before - len(frame))
    before = len(frame)
    frame = frame.drop_duplicates(subset=["cell_id"], keep="first")
    audit["duplicate_30m_cell_dropped"] = int(before - len(frame))
    frame = frame.reset_index(drop=True)
    frame[TARGET] = frame[TARGET].astype(int)
    audit["final_samples"] = int(len(frame))
    audit["flood_samples"] = int(frame[TARGET].sum())
    audit["non_flood_samples"] = int((frame[TARGET] == 0).sum())
    audit["positive_rate"] = float(frame[TARGET].mean())
    audit["rows_with_any_missing_feature"] = int(frame[FEATURES].isna().any(axis=1).sum())
    return frame, audit
