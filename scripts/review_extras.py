"""Extra statistics for the pre-submission review: Brier (M9), calibration curve, inner thresholds (minor 4),
corrected resampled t-test (M10, Nadeau & Bengio 2003) and Jenks-break stability (minor 5)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from osgeo import gdal
from scipy import stats
from sklearn.calibration import calibration_curve

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "outputs" / "revision"
TAB, FIG = REV / "tables", REV / "figures"


def main() -> None:
    fm = pd.read_csv(REV / "cv_nested_10km" / "fold_metrics.csv")
    out = {}
    g = fm.groupby("model")
    out["brier"] = {m: [float(x.brier_score.mean()), float(x.brier_score.std(ddof=1))] for m, x in g}
    out["threshold"] = {m: [float(x.threshold.mean()), float(x.threshold.std(ddof=1))] for m, x in g}
    # corrected resampled t-test, Extra Trees vs CatBoost (n_test/n_train ratio per fold)
    a = fm[fm.model == "Extra Trees"].sort_values("fold"); b = fm[fm.model == "CatBoost"].sort_values("fold")
    for metric in ("average_precision", "roc_auc"):
        d = a[metric].to_numpy() - b[metric].to_numpy(); k = len(d)
        ratio = float((a.n_test / a.n_train).mean())
        t = d.mean() / np.sqrt((1 / k + ratio) * d.var(ddof=1))
        p = 2 * stats.t.sf(abs(t), k - 1)
        ci = stats.t.ppf(0.975, k - 1) * np.sqrt((1 / k + ratio) * d.var(ddof=1))
        out[f"nadeau_bengio_{metric}"] = {"mean_diff": float(d.mean()), "t": float(t), "p": float(p),
                                          "ci95": [float(d.mean() - ci), float(d.mean() + ci)]}
    # calibration curve from outer-fold predictions of Extra Trees
    oof = pd.read_csv(REV / "cv_nested_10km" / "oof_predictions.csv")
    oof = oof[oof.model == "Extra Trees"]
    frac, mean_p = calibration_curve(oof.observed, oof.probability, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 4.6), dpi=300)
    ax.plot([0, 1], [0, 1], "--", color="0.5", lw=1, label="Perfect calibration")
    ax.plot(mean_p, frac, "o-", color="#1f5fae", lw=2, ms=5, label="Extra Trees (outer folds)")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed flood fraction")
    ax.set_title("Reliability of Extra Trees probabilities\n(nested spatial CV, 10 quantile bins)", fontsize=10)
    ax.legend(fontsize=8, loc="upper left"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(FIG / "figS4_calibration.png", bbox_inches="tight"); plt.close(fig)
    out["calibration_bins"] = {"mean_pred": mean_p.round(3).tolist(), "observed": frac.round(3).tolist()}
    # Jenks stability: breaks on 20 independent 6,000-pixel samples
    spec = importlib.util.spec_from_file_location("fm", ROOT / "scripts" / "final_model_and_map.py")
    mod = importlib.util.module_from_spec(spec); sys.argv = ["x"]; spec.loader.exec_module(mod)
    ds = gdal.Open(str(ROOT / "outputs" / "rasters" / "extra_trees_probability.tif"))
    p = ds.GetRasterBand(1).ReadAsArray(); ds = None
    p = p[np.isfinite(p)]
    rng = np.random.default_rng(7)
    br = np.array([mod.jenks_breaks(rng.choice(p, 6000, replace=False), 5) for _ in range(20)])
    out["jenks_breaks_mean"] = br.mean(0).round(3).tolist(); out["jenks_breaks_sd"] = br.std(0).round(4).tolist()
    (TAB / "review_extras.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
