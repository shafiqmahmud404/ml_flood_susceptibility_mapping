"""Spatial cross-validation benchmark used in the revised manuscript.

Protocols
---------
random      stratified random 10-fold CV, fixed hyperparameters   (leakage-prone reference)
spatial     10-fold spatial block CV + buffer, fixed hyperparameters
nested      10-fold spatial block CV + buffer, hyperparameters tuned in an inner
            spatial (block-grouped) 3-fold CV on the training folds only  (headline)

In every protocol all preprocessing (median / mode imputation, one-hot encoding) is fitted
on the training folds only, and the decision threshold is chosen on inner out-of-fold
predictions of the training folds (max F1) -- the outer test fold is never used for
fitting, tuning, early stopping or thresholding.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from src.dataset_v2 import CATEGORICAL, CONTINUOUS, FEATURES, TARGET, XY
from src.evaluate import choose_threshold, compute_binary_metrics

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

N_OUTER = 10
N_INNER = 3
N_ITER = 15
SEED = 42


# ----------------------------------------------------------------------------- folds
def block_ids(xy: np.ndarray, block_m: float) -> np.ndarray:
    gx = np.floor((xy[:, 0] - xy[:, 0].min()) / block_m).astype(int)
    gy = np.floor((xy[:, 1] - xy[:, 1].min()) / block_m).astype(int)
    return gx * 10_000 + gy


def outer_folds(frame: pd.DataFrame, protocol: str, block_m: float) -> np.ndarray:
    y = frame[TARGET].to_numpy()
    fold = np.full(len(frame), -1)
    if protocol == "district":  # leave-one-district-out: one fold per district
        codes = {name: k for k, name in enumerate(sorted(frame["district"].unique()))}
        return frame["district"].map(codes).to_numpy()
    if protocol == "random":
        splitter = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=SEED)
        splits = splitter.split(frame, y)
    else:
        groups = block_ids(frame[XY].to_numpy(), block_m)
        splitter = StratifiedGroupKFold(n_splits=N_OUTER, shuffle=True, random_state=SEED)
        splits = splitter.split(frame, y, groups)
    for k, (_, test_idx) in enumerate(splits):
        fold[test_idx] = k
    return fold


def buffered_train_index(xy: np.ndarray, fold: np.ndarray, k: int, buffer_m: float) -> tuple[np.ndarray, int]:
    train = np.flatnonzero(fold != k)
    if buffer_m <= 0:
        return train, 0
    tree = cKDTree(xy[fold == k])
    distance, _ = tree.query(xy[train], k=1)
    keep = distance > buffer_m
    return train[keep], int((~keep).sum())


# ----------------------------------------------------------------------------- preprocessing
class IntCategory(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X).astype(int).astype(str)


def make_preprocessor(native_categorical: bool, continuous: list[str] | None = None,
                      categorical: list[str] | None = None, scale: bool = False) -> ColumnTransformer:
    continuous = CONTINUOUS if continuous is None else continuous
    categorical_cols = CATEGORICAL if categorical is None else categorical
    num = SimpleImputer(strategy="median")
    if scale:
        from sklearn.preprocessing import StandardScaler
        num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    parts = [("num", num, continuous)] if continuous else []
    if not categorical_cols:
        return ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)
    if native_categorical:
        categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("as_str", IntCategory())])
    else:
        categorical = Pipeline(
            [
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
    return ColumnTransformer(parts + [("cat", categorical, categorical_cols)], remainder="drop",
                             verbose_feature_names_out=False)


def feature_names(preprocessor: ColumnTransformer) -> list[str]:
    names = list(CONTINUOUS)
    cat = preprocessor.named_transformers_["cat"]
    if "onehot" in cat.named_steps:
        for value in cat.named_steps["onehot"].categories_[0]:
            names.append(f"LULC={int(float(value))}")
    else:
        names.append("LULC")
    return names


# ----------------------------------------------------------------------------- models
@dataclass
class ModelDef:
    name: str
    family: str
    build: Callable[[], Any]
    space: dict[str, Any]
    native_categorical: bool = False
    continuous: list[str] | None = None   # None = all continuous factors
    categorical: list[str] | None = None  # None = LULC
    scale: bool = False


def model_definitions(n_jobs: int) -> list[ModelDef]:
    """Fixed hyperparameters = those of the first submission (no early stopping)."""
    return [
        ModelDef(
            "Decision Tree", "single tree",
            lambda: DecisionTreeClassifier(min_samples_leaf=20, random_state=SEED),
            {"max_depth": [4, 6, 8, 10, 14, 20, None], "min_samples_leaf": randint(5, 200),
             "criterion": ["gini", "entropy"]},
        ),
        ModelDef(
            "Random Forest", "bagging ensemble",
            lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=4, max_features="sqrt",
                                           n_jobs=n_jobs, random_state=SEED),
            {"max_features": ["sqrt", 0.3, 0.5], "min_samples_leaf": [1, 2, 4, 8, 16, 32],
             "max_depth": [None, 8, 12, 20]},
        ),
        ModelDef(
            "Extra Trees", "bagging ensemble",
            lambda: ExtraTreesClassifier(n_estimators=500, min_samples_leaf=3, max_features="sqrt",
                                         n_jobs=n_jobs, random_state=SEED),
            {"max_features": ["sqrt", 0.3, 0.5, 0.8], "min_samples_leaf": [1, 2, 4, 8, 16, 32],
             "max_depth": [None, 8, 12, 20]},
        ),
        ModelDef(
            "AdaBoost", "boosting ensemble",
            lambda: AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=2, min_samples_leaf=20, random_state=SEED),
                n_estimators=400, learning_rate=0.05, algorithm="SAMME", random_state=SEED),
            {"n_estimators": randint(100, 500), "learning_rate": loguniform(0.01, 0.5),
             "estimator__max_depth": [1, 2, 3]},
        ),
        ModelDef(
            "Gradient Boosting", "boosting ensemble",
            lambda: GradientBoostingClassifier(n_estimators=400, learning_rate=0.05, max_depth=3,
                                               subsample=0.8, random_state=SEED),
            {"n_estimators": randint(100, 500), "learning_rate": loguniform(0.01, 0.2),
             "max_depth": [2, 3, 4, 5], "subsample": uniform(0.6, 0.4), "min_samples_leaf": randint(5, 100)},
        ),
        ModelDef(
            "HistGradientBoosting", "boosting ensemble",
            lambda: HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05, max_depth=6,
                                                   min_samples_leaf=20, l2_regularization=0.1,
                                                   random_state=SEED),
            {"max_iter": randint(100, 600), "learning_rate": loguniform(0.01, 0.2),
             "max_leaf_nodes": [15, 31, 63], "min_samples_leaf": randint(10, 150),
             "l2_regularization": loguniform(1e-3, 10)},
        ),
        ModelDef(
            "XGBoost", "boosting ensemble",
            lambda: XGBClassifier(n_estimators=500, learning_rate=0.03, max_depth=5, min_child_weight=2,
                                  subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                                  objective="binary:logistic", tree_method="hist", n_jobs=n_jobs,
                                  random_state=SEED, verbosity=0),
            {"n_estimators": randint(150, 800), "learning_rate": loguniform(0.01, 0.2),
             "max_depth": randint(2, 9), "min_child_weight": randint(1, 20), "subsample": uniform(0.6, 0.4),
             "colsample_bytree": uniform(0.5, 0.5), "reg_lambda": loguniform(0.1, 20)},
        ),
        ModelDef(
            "LightGBM", "boosting ensemble",
            lambda: LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=31, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.8, min_child_samples=20,
                                   n_jobs=n_jobs, random_state=SEED, verbosity=-1),
            {"n_estimators": randint(150, 800), "learning_rate": loguniform(0.01, 0.2),
             "num_leaves": randint(7, 128), "min_child_samples": randint(10, 150),
             "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.5, 0.5),
             "reg_lambda": loguniform(1e-3, 20)},
        ),
        ModelDef(
            "CatBoost", "boosting ensemble (ordered, native categorical)",
            lambda: CatBoostClassifier(iterations=500, learning_rate=0.05, depth=6,
                                       cat_features=[len(CONTINUOUS)], thread_count=n_jobs,
                                       random_seed=SEED, verbose=False, allow_writing_files=False),
            {"iterations": randint(200, 800), "learning_rate": loguniform(0.01, 0.2),
             "depth": randint(3, 9), "l2_leaf_reg": loguniform(1, 20)},
            native_categorical=True,
        ),
    ]


def make_pipeline(model_def: ModelDef) -> Pipeline:
    prep = make_preprocessor(model_def.native_categorical, model_def.continuous, model_def.categorical, model_def.scale)
    return Pipeline([("prep", prep), ("model", model_def.build())])


def baseline_definitions(n_jobs: int) -> list[ModelDef]:
    """Simple reference models (reviewer M3): does the full ensemble add anything?"""
    from sklearn.linear_model import LogisticRegression
    rf_space = {"max_features": ["sqrt", 0.5, 1.0], "min_samples_leaf": [4, 16, 32, 64], "max_depth": [None, 8, 12]}
    rf = lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=16, n_jobs=n_jobs, random_state=SEED)
    return [
        ModelDef("Baseline: LULC only", "baseline", lambda: LogisticRegression(max_iter=2000),
                 {"C": loguniform(1e-3, 10)}, continuous=[], categorical=CATEGORICAL),
        ModelDef("Baseline: HAND + LULC", "baseline", rf, rf_space, continuous=["HAND"], categorical=CATEGORICAL),
        ModelDef("Baseline: logistic regression", "baseline", lambda: LogisticRegression(max_iter=4000),
                 {"C": loguniform(1e-3, 10)}, scale=True),
        ModelDef("Baseline: coordinates only", "baseline", rf, rf_space, continuous=list(XY), categorical=[]),
    ]


def prefixed(space: dict[str, Any]) -> dict[str, Any]:
    return {f"model__{key}": value for key, value in space.items()}


def inner_splits(frame: pd.DataFrame, train_idx: np.ndarray, protocol: str, block_m: float) -> list:
    y = frame[TARGET].to_numpy()[train_idx]
    if protocol == "random":
        return list(StratifiedKFold(N_INNER, shuffle=True, random_state=SEED).split(train_idx, y))
    groups = block_ids(frame[XY].to_numpy(), block_m)[train_idx]
    return list(StratifiedGroupKFold(N_INNER, shuffle=True, random_state=SEED).split(train_idx, y, groups))


def oof_threshold(pipe: Pipeline, X: pd.DataFrame, y: np.ndarray, splits: list) -> float:
    oof = np.full(len(y), np.nan)
    for tr, va in splits:
        model = clone(pipe)
        model.fit(X.iloc[tr], y[tr], model__sample_weight=compute_sample_weight("balanced", y[tr]))
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
    threshold, _ = choose_threshold(y, oof)
    return threshold


# ----------------------------------------------------------------------------- driver
def run_protocol(
    frame: pd.DataFrame,
    protocol: str,
    block_m: float,
    buffer_m: float,
    models: list[ModelDef],
    out_dir: Path,
    search_jobs: int,
    tag: str,
    max_folds: int | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "fold_metrics.csv"
    oof_path = out_dir / "oof_predictions.csv"
    done = set()
    if metrics_path.exists():
        prior = pd.read_csv(metrics_path)
        done = set(zip(prior["tag"], prior["model"], prior["fold"]))

    xy = frame[XY].to_numpy()
    y_all = frame[TARGET].to_numpy()
    X_all = frame[FEATURES + list(XY)]
    fold = outer_folds(frame, protocol if protocol in ("random", "district") else "spatial", block_m)
    pd.DataFrame({"sample_id": np.arange(len(frame)), "fold": fold}).to_csv(out_dir / f"folds_{tag}.csv", index=False)

    for model_def in models:
        for k in range(max_folds or int(fold.max()) + 1):
            if (tag, model_def.name, k) in done:
                continue
            started = time.time()
            train_idx, n_buffered = buffered_train_index(xy, fold, k, buffer_m if protocol != "random" else 0)
            test_idx = np.flatnonzero(fold == k)
            X_tr, y_tr = X_all.iloc[train_idx].reset_index(drop=True), y_all[train_idx]
            X_te, y_te = X_all.iloc[test_idx].reset_index(drop=True), y_all[test_idx]
            splits = inner_splits(frame, train_idx, protocol, block_m)
            pipe = make_pipeline(model_def)
            best_params: dict[str, Any] = {}
            if protocol in ("nested", "district"):
                search = RandomizedSearchCV(
                    pipe, prefixed(model_def.space), n_iter=N_ITER, scoring="average_precision",
                    cv=splits, n_jobs=search_jobs, random_state=SEED, refit=False, error_score="raise",
                )
                search.fit(X_tr, y_tr, model__sample_weight=compute_sample_weight("balanced", y_tr))
                best_params = search.best_params_
                pipe.set_params(**best_params)
            threshold = oof_threshold(pipe, X_tr, y_tr, splits)
            final = clone(pipe)
            final.fit(X_tr, y_tr, model__sample_weight=compute_sample_weight("balanced", y_tr))
            prob = final.predict_proba(X_te)[:, 1]
            metrics = compute_binary_metrics(y_te, prob, threshold)
            row = {
                "tag": tag, "protocol": protocol, "block_km": block_m / 1000 if protocol != "random" else np.nan,
                "buffer_km": buffer_m / 1000 if protocol != "random" else 0.0, "model": model_def.name,
                "family": model_def.family, "fold": k, "n_train": len(train_idx), "n_buffer_removed": n_buffered,
                "n_test": len(test_idx), "test_prevalence": float(y_te.mean()), **metrics,
                "best_params": json.dumps({k2.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                                           for k2, v in best_params.items()}),
                "seconds": round(time.time() - started, 1),
            }
            pd.DataFrame([row]).to_csv(metrics_path, mode="a", header=not metrics_path.exists(), index=False)
            pd.DataFrame({"tag": tag, "model": model_def.name, "fold": k, "sample_id": test_idx,
                          "observed": y_te, "probability": prob}).to_csv(
                oof_path, mode="a", header=not oof_path.exists(), index=False)
            print(f"[{tag}] {model_def.name:22s} fold {k}: AUC {metrics['roc_auc']:.3f} AP {metrics['average_precision']:.3f} "
                  f"({row['seconds']}s, buffer removed {n_buffered})", flush=True)
