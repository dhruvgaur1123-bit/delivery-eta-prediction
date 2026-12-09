"""Train all models on the train split and tune them on the validation split.

The test split is never read here; `src.evaluate` scores it once at the end.

Usage: python -m src.train [--fast]
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.features import FeatureMeta, to_model_frame

log = logging.getLogger(__name__)

TARGET = "actual_delivery_days"
QUANTILE_GRID = (0.5, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97)
P90 = 0.9


def load_splits(fast: bool) -> tuple[pd.DataFrame, pd.DataFrame, FeatureMeta]:
    df = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    meta: FeatureMeta = joblib.load(config.MODELS_DIR / "feature_meta.joblib")
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    if fast:
        # Keep the most recent rows so the chronological ordering still holds.
        train = train.tail(min(len(train), 8000))
        val = val.head(min(len(val), 3000))
    return train.reset_index(drop=True), val.reset_index(drop=True), meta


# ------------------------------------------------------------------------- ridge


def fit_ridge(train: pd.DataFrame, val: pd.DataFrame, meta: FeatureMeta) -> tuple[Pipeline, dict[str, Any]]:
    num = [c for c in meta.features if c not in meta.categorical]
    pre = ColumnTransformer(
        [
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), meta.categorical),
        ]
    )
    best: tuple[float, Pipeline | None, float] = (np.inf, None, 0.0)
    for alpha in (0.1, 1.0, 10.0, 100.0, 1000.0, 3000.0, 10000.0, 30000.0):
        pipe = Pipeline([("pre", pre), ("ridge", Ridge(alpha=alpha))])
        pipe.fit(train[meta.features], train[TARGET])
        mae = mean_absolute_error(val[TARGET], pipe.predict(val[meta.features]))
        log.info("Ridge alpha=%g val MAE=%.4f", alpha, mae)
        if mae < best[0]:
            best = (mae, pipe, alpha)
    assert best[1] is not None
    return best[1], {"val_mae": best[0], "alpha": best[2]}


# ---------------------------------------------------------------------- lightgbm


def _lgb_params(trial: optuna.Trial) -> dict[str, Any]:
    objective = trial.suggest_categorical("objective", ["l1", "huber"])
    params: dict[str, Any] = {
        "objective": objective,
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 300, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "bagging_freq": 1,
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
        "cat_smooth": trial.suggest_float("cat_smooth", 1.0, 50.0, log=True),
    }
    if objective == "huber":
        params["alpha"] = trial.suggest_float("huber_alpha", 1.0, 15.0)
    return params


def fit_lgb(params: dict[str, Any], X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray, metric: str, rounds: int) -> lgb.Booster:
    full = {"verbosity": -1, "seed": config.SEED, "deterministic": True, "num_threads": 0, "metric": metric, **params}
    full.pop("huber_alpha", None)
    dtr = lgb.Dataset(X_tr, y_tr, categorical_feature="auto", free_raw_data=False)
    dva = lgb.Dataset(X_va, y_va, reference=dtr)
    return lgb.train(full, dtr, num_boost_round=rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])


def tune_lgb(X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray, n_trials: int, rounds: int) -> tuple[lgb.Booster, dict[str, Any]]:
    def objective(trial: optuna.Trial) -> float:
        model = fit_lgb(_lgb_params(trial), X_tr, y_tr, X_va, y_va, "l1", rounds)
        return mean_absolute_error(y_va, model.predict(X_va, num_iteration=model.best_iteration))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=config.SEED))
    study.optimize(objective, n_trials=n_trials, timeout=600)
    params = dict(study.best_params)
    if "huber_alpha" in params:
        params["alpha"] = params.pop("huber_alpha")
    model = fit_lgb({**params, "bagging_freq": 1}, X_tr, y_tr, X_va, y_va, "l1", rounds)
    mae = mean_absolute_error(y_va, model.predict(X_va, num_iteration=model.best_iteration))
    return model, {"val_mae": mae, "params": params, "best_iteration": model.best_iteration, "n_trials": len(study.trials)}


# ----------------------------------------------------------------------- xgboost


def tune_xgb(X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray, n_trials: int, rounds: int) -> tuple[xgb.XGBRegressor, dict[str, Any]]:
    base = float(np.median(y_tr))

    def build(params: dict[str, Any]) -> xgb.XGBRegressor:
        p = dict(params)
        objective = p.pop("objective")
        slope = p.pop("huber_slope", None)
        kw: dict[str, Any] = {"huber_slope": slope} if objective == "reg:pseudohubererror" else {}
        return xgb.XGBRegressor(
            objective=objective,
            n_estimators=rounds,
            tree_method="hist",
            enable_categorical=True,
            max_cat_to_onehot=1,
            early_stopping_rounds=100,
            eval_metric="mae",
            base_score=base,
            random_state=config.SEED,
            n_jobs=-1,
            **kw,
            **p,
        )

    def suggest(trial: optuna.Trial) -> dict[str, Any]:
        objective = trial.suggest_categorical("objective", ["reg:absoluteerror", "reg:pseudohubererror"])
        p: dict[str, Any] = {
            "objective": objective,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 100.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        if objective == "reg:pseudohubererror":
            p["huber_slope"] = trial.suggest_float("huber_slope", 1.0, 15.0)
        return p

    def objective(trial: optuna.Trial) -> float:
        model = build(suggest(trial))
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        return mean_absolute_error(y_va, model.predict(X_va))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=config.SEED))
    study.optimize(objective, n_trials=n_trials, timeout=600)
    model = build(study.best_params)
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    mae = mean_absolute_error(y_va, model.predict(X_va))
    return model, {"val_mae": mae, "params": study.best_params, "best_iteration": int(model.best_iteration), "n_trials": len(study.trials)}


# ------------------------------------------------------------------- uncertainty


def conformal_offset(y: np.ndarray, upper: np.ndarray, coverage: float) -> float:
    """Shift that makes `upper + offset` cover `coverage` of y (split-conformal quantile)."""
    scores = np.sort(y - upper)
    n = len(scores)
    k = min(n - 1, int(np.ceil((n + 1) * coverage)) - 1)
    return float(scores[k])


def fit_quantiles(X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray, base_params: dict[str, Any], rounds: int) -> dict[float, lgb.Booster]:
    structural = {k: v for k, v in base_params.items() if k not in ("objective", "alpha", "huber_alpha")}
    models = {}
    for a in QUANTILE_GRID:
        models[a] = fit_lgb({**structural, "bagging_freq": 1, "objective": "quantile", "alpha": a}, X_tr, y_tr, X_va, y_va, "quantile", rounds)
        log.info("Quantile alpha=%.2f best_iter=%d", a, models[a].best_iteration)
    return models


# -------------------------------------------------------------------- classifier


def fit_classifier(train: pd.DataFrame, val: pd.DataFrame, meta: FeatureMeta, rounds: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """LightGBM late-risk model with isotonic calibration.

    Validation is split chronologically: the first half drives early stopping and the
    second half fits the calibrator, so the calibrator never sees data the booster
    was stopped on.
    """
    cols = meta.classifier_features
    half = len(val) // 2
    val_a, val_b = val.iloc[:half], val.iloc[half:]
    X_tr, X_a, X_b = (to_model_frame(d, meta, cols) for d in (train, val_a, val_b))
    params = {
        "objective": "binary",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 50,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
    }
    model = fit_lgb(params, X_tr, train["is_late"].to_numpy(), X_a, val_a["is_late"].to_numpy(), "binary_logloss", rounds)
    raw_b = model.predict(X_b, num_iteration=model.best_iteration)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_b, val_b["is_late"].to_numpy())
    info = {
        "best_iteration": model.best_iteration,
        "val_a_auc": float(roc_auc_score(val_a["is_late"], model.predict(X_a, num_iteration=model.best_iteration))),
        "val_b_auc_raw": float(roc_auc_score(val_b["is_late"], raw_b)),
        "train_base_rate": float(train["is_late"].mean()),
        "calibration": "isotonic on second half of validation",
    }
    return {"model": model, "calibrator": iso, "features": cols, "base_rate": info["train_base_rate"]}, info


# -------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="3 Optuna trials on subsampled data (CI / smoke test)")
    parser.add_argument("--trials", type=int, default=40)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    np.random.seed(config.SEED)

    n_trials = 3 if args.fast else args.trials
    rounds = 300 if args.fast else 5000
    t0 = time.time()
    train, val, meta = load_splits(args.fast)
    log.info("train=%d val=%d (fast=%s)", len(train), len(val), args.fast)
    X_tr, X_va = to_model_frame(train, meta), to_model_frame(val, meta)
    y_tr, y_va = train[TARGET].to_numpy(), val[TARGET].to_numpy()
    summary: dict[str, Any] = {"fast": args.fast, "n_train": len(train), "n_val": len(val)}

    ridge, summary["ridge"] = fit_ridge(train, val, meta)
    lgb_model, summary["lightgbm"] = tune_lgb(X_tr, y_tr, X_va, y_va, n_trials, rounds)
    log.info("LightGBM val MAE=%.4f", summary["lightgbm"]["val_mae"])
    xgb_model, summary["xgboost"] = tune_xgb(X_tr, y_tr, X_va, y_va, n_trials, rounds)
    log.info("XGBoost val MAE=%.4f", summary["xgboost"]["val_mae"])

    best_name = "lightgbm" if summary["lightgbm"]["val_mae"] <= summary["xgboost"]["val_mae"] else "xgboost"
    summary["selected_eta_model"] = best_name
    eta = {"name": best_name, "model": lgb_model if best_name == "lightgbm" else xgb_model}

    quantiles = fit_quantiles(X_tr, y_tr, X_va, y_va, summary["lightgbm"]["params"], rounds)
    val_q = {a: m.predict(X_va, num_iteration=m.best_iteration) for a, m in quantiles.items()}
    p50 = val_q[0.5]
    p90 = np.maximum(val_q[P90], p50)  # quantiles must not cross
    offset = conformal_offset(y_va, p90, P90)
    summary["quantile"] = {
        "val_coverage_p90_raw": float(np.mean(y_va <= p90)),
        "conformal_offset_days": offset,
        "val_coverage_p90_conformal": float(np.mean(y_va <= p90 + offset)),
    }

    clf, summary["classifier"] = fit_classifier(train, val, meta, rounds)
    summary["train_seconds"] = round(time.time() - t0, 1)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(ridge, config.MODELS_DIR / "ridge.joblib")
    joblib.dump(lgb_model, config.MODELS_DIR / "lightgbm.joblib")
    joblib.dump(xgb_model, config.MODELS_DIR / "xgboost.joblib")
    joblib.dump(eta, config.MODELS_DIR / "eta_model.joblib")
    joblib.dump({"models": quantiles, "p90_alpha": P90, "p90_offset": offset}, config.MODELS_DIR / "quantile_models.joblib")
    joblib.dump(clf, config.MODELS_DIR / "late_classifier.joblib")
    # Validation predictions let evaluate.py calibrate the matched-coverage deadline
    # without retraining or looking at test labels.
    pd.DataFrame({"y": y_va, **{f"q{a}": v for a, v in val_q.items()}}).to_parquet(config.MODELS_DIR / "val_quantile_preds.parquet")

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    name = "training_summary_fast.json" if args.fast else "training_summary.json"
    (config.REPORTS_DIR / name).write_text(json.dumps(summary, indent=2, default=float))
    log.info("Done in %.1fs. Selected ETA model: %s", time.time() - t0, best_name)


if __name__ == "__main__":
    main()
