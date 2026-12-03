# Flood Susceptibility ML

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24798987.svg)](https://doi.org/10.5281/zenodo.24798987)

Leakage-aware classical machine learning for flood susceptibility mapping under a strict spatial holdout.

## Revision pipeline (December 2026), which supersedes the results below

The reviewed manuscript was revised with a re-built analysis. The sections further down describe the
first-submission package (single spatial train/validation/test split) and are kept for reference.

| Step | Script | Output |
|---|---|---|
| Aligned 30 m factor stack from `Flood.gdb` (TWI/SPI with tan β ≥ 0.001, native 30 m distances and drainage density, HAND) and point sampling | `scripts/build_raster_stack.py` | `data/stack/*.tif`, `data/processed_v2/flood_points_v2.csv` |
| Label-free diagnostics: VIF, Spearman, variograms, sample audit | `scripts/run_diagnostics.py` | `outputs/revision/tables`, `figures` |
| CV benchmark, 9 models incl. CatBoost: random 10-fold, spatial 10-fold (5/10/20 km blocks, 3 km buffer), nested spatial 10-fold | `scripts/run_cv_benchmark.py` | `outputs/revision/cv*/fold_metrics.csv` |
| Mean ± SD tables, Friedman/Nemenyi, Wilcoxon, leakage gap, NN-distance check | `scripts/summarize_cv.py` | `outputs/revision/tables/cv_*` |
| Final model (Extra Trees, highest mean AP), SHAP, pixel-wise map, fold-model uncertainty, area of applicability, Jenks classes | `scripts/final_model_and_map.py --model "Extra Trees"` | `outputs/rasters/`, `outputs/revision/shap/` |
| Figures | `scripts/make_fig1_study_area.py`, `make_fig2_flowchart.py`, `make_fig3_factors.py`, `make_results_figures.py` | `outputs/revision/figures/` |

Headline (nested spatial CV, mean ± SD over 10 folds): Extra Trees ROC-AUC 0.660 ± 0.029, AP 0.425 ± 0.053;
ensembles 0.651–0.663 ROC-AUC vs 0.679–0.684 under random CV. Boundary: `data/boundary/NK_Feni_Lakshmipur.shp`.

### Data in this repository

| Folder | Contents |
|---|---|
| `data/processed_v2/` | 14,959-sample tables: main labels (`flood_points_v2.csv`), alternative SAR label sets, and pre-event predictors |
| `data/stack/` | Aligned 30 m GeoTIFF stack of the 13 conditioning factors, pre-event layers, inventory, and study mask |
| `data/boundary/` | Study-area boundary (Noakhali, Lakshmipur, Feni) |
| `outputs/revision/` | Cross-validation fold metrics and predictions, summary tables, SHAP values, figures |
| `outputs/rasters/` | Final Extra Trees probability, Jenks classes, uncertainty (SD), and area of applicability |

Please cite the Zenodo archive of this repository, https://doi.org/10.5281/zenodo.24798987 (see `CITATION.cff`), and the related article.

## Scope

This repository packages a conference-oriented flood susceptibility mapping study using only classical machine learning in the main workflow:

- Decision Tree
- Random Forest
- Extra Trees
- AdaBoost
- Gradient Boosting
- HistGradientBoosting
- XGBoost
- LightGBM

Neural-network experiments are excluded from the main study and treated as archived side experiments only.

## Scientific Focus

The repository is organized around five methodological principles:

1. Leakage-aware spatial evaluation
2. Reproducible preprocessing for mixed geospatial predictors
3. Classical ML comparison under the same spatial split
4. Explainability for selected models
5. Publication-ready outputs and documentation

## Dataset

Raw source:

- [data/raw/Flood_data.csv](/h:/Flood Susceptibility/ml_flood_susceptibility_mapping/data/raw/Flood_data.csv)

Key dataset facts:

- Original rows: `15,000`
- Rows with missing target removed: `12`
- Final labeled rows: `14,988`
- Positive rate: `27.42%`
- No duplicate rows
- No duplicate coordinate pairs

## Preprocessing

The final classical pipeline uses:

- removal of rows with missing target
- coordinate reservation for spatial splitting and export only
- one-hot encoding of `LULC`
- cyclic transformation of `Aspect` into `Aspect_sin` and `Aspect_cos`
- missing-indicator variables
- median imputation of continuous predictors
- reproducible feature assembly without coordinate leakage

## Spatial Evaluation

Main split design:

- strategy: `spatial`
- block size: `5000`
- spatial folds: `10`
- validation fold: `0`
- test fold: `1`

This strict spatial holdout is used to reduce leakage from nearby samples and better reflect real flood susceptibility mapping use cases.

## Current Main Findings

- `Random Forest` achieved the highest test ROC-AUC: `0.6270`
- `XGBoost` achieved the highest test average precision: `0.4024`
- `XGBoost` achieved the highest test F1: `0.4516`
- Tree/boosting models are the strongest family under spatial evaluation

Recommended primary model:

- `XGBoost`

Recommended benchmark baseline:

- `Random Forest`

## Repository Layout

```text
ml_flood_susceptibility_mapping/
|- README.md
|- requirements.txt
|- environment.yml
|- .gitignore
|- LICENSE
|- CITATION.cff
|- data/
|- notebooks/
|- src/
|- outputs/
|- docs/
|- scripts/
`- archive/
```

## Quick Start

Create the environment and run the full classical package:

```bash
python scripts/run_all.py
```

This produces:

- processed splits in `data/processed/`
- metrics and tables in `outputs/metrics/` and `outputs/tables/`
- publication figures in `outputs/figures/`
- explainability outputs in `outputs/shap/`
- susceptibility maps in `outputs/maps/`
- paper draft files in `docs/`

## Key Output Files

- [table_test_summary.csv](/h:/Flood Susceptibility/ml_flood_susceptibility_mapping/outputs/tables/table_test_summary.csv)
- [model_comparison.png](/h:/Flood Susceptibility/ml_flood_susceptibility_mapping/outputs/figures/model_comparison.png)
- [conference_paper.md](/h:/Flood Susceptibility/ml_flood_susceptibility_mapping/docs/conference_paper.md)
- [conference_paper.docx](/h:/Flood Susceptibility/ml_flood_susceptibility_mapping/docs/conference_paper.docx)

## Archived Material

Neural-network experiments are not part of the main paper package. See:

- [README.md](/h:/Flood Susceptibility/ml_flood_susceptibility_mapping/archive/excluded_experiments/README.md)
