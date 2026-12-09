"""Score every model once on the chronological test split and write reports/metrics.json.

Usage: python -m src.evaluate
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score  # noqa: E402

from src import config  # noqa: E402
from src.features import HUMAN_NAMES, FeatureMeta, to_model_frame  # noqa: E402
from src.train import P90, QUANTILE_GRID, TARGET, conformal_offset  # noqa: E402

log = logging.getLogger(__name__)

OURS, OLIST, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "font.size": 9,
    }
)


# ----------------------------------------------------------------------- metrics


def regression_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - y
    ge1 = y >= 1.0
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mape_pct_actual_ge_1d": float(np.mean(np.abs(err[ge1]) / y[ge1]) * 100),
        "smape_pct": float(np.mean(2 * np.abs(err) / (np.abs(y) + np.abs(pred))) * 100),
    }


def bootstrap_mae_diff(y: np.ndarray, a: np.ndarray, b: np.ndarray, n_boot: int = 2000) -> dict[str, float]:
    """95% bootstrap CI for MAE(a) - MAE(b) on paired resamples."""
    rng = np.random.default_rng(config.SEED)
    da, db = np.abs(a - y), np.abs(b - y)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    diffs = da[idx].mean(axis=1) - db[idx].mean(axis=1)
    return {"diff": float(da.mean() - db.mean()), "ci95_low": float(np.percentile(diffs, 2.5)), "ci95_high": float(np.percentile(diffs, 97.5)), "n_boot": n_boot}


def deadline_metrics(y: np.ndarray, deadline: np.ndarray) -> dict[str, float]:
    on_time = y <= deadline
    return {
        "sla_capture_rate_pct": float(on_time.mean() * 100),
        "over_buffer_days": float(np.mean(deadline[on_time] - y[on_time])),
        "mean_promised_days": float(np.mean(deadline)),
    }


# ------------------------------------------------------------------- predictions


def predict_all(df: pd.DataFrame, meta: FeatureMeta) -> dict[str, np.ndarray]:
    X = to_model_frame(df, meta)
    ridge = joblib.load(config.MODELS_DIR / "ridge.joblib")
    lgbm = joblib.load(config.MODELS_DIR / "lightgbm.joblib")
    xgbm = joblib.load(config.MODELS_DIR / "xgboost.joblib")
    eta = joblib.load(config.MODELS_DIR / "eta_model.joblib")
    q = joblib.load(config.MODELS_DIR / "quantile_models.joblib")
    clf = joblib.load(config.MODELS_DIR / "late_classifier.joblib")
    out = {
        "olist": df["olist_estimated_days"].to_numpy(),
        "ridge": ridge.predict(df[meta.features]),
        "lightgbm": lgbm.predict(X, num_iteration=lgbm.best_iteration),
        "xgboost": xgbm.predict(X),
    }
    out["selected"] = out[eta["name"]]
    for a, m in q["models"].items():
        out[f"q{a}"] = m.predict(X, num_iteration=m.best_iteration)
    out["p50"] = out["q0.5"]
    out["p90"] = np.maximum(out[f"q{P90}"], out["p50"]) + q["p90_offset"]
    Xc = to_model_frame(df, meta, clf["features"])
    raw = clf["model"].predict(Xc, num_iteration=clf["model"].best_iteration)
    out["late_raw"] = raw
    out["late_prob"] = clf["calibrator"].predict(raw)
    return out


def matched_coverage_deadline(target_cov: float, test_preds: dict[str, np.ndarray]) -> dict[str, Any]:
    """Our deadline calibrated on validation to hit `target_cov` (Olist's test coverage).

    Picks the trained quantile level nearest the target and adds a split-conformal
    offset fitted on validation predictions, so test labels never shape the deadline.
    """
    val = pd.read_parquet(config.MODELS_DIR / "val_quantile_preds.parquet")
    alpha = min((a for a in QUANTILE_GRID if a > 0.5), key=lambda a: abs(a - target_cov))
    val_upper = np.maximum(val[f"q{alpha}"].to_numpy(), val["q0.5"].to_numpy())
    offset = conformal_offset(val["y"].to_numpy(), val_upper, target_cov)
    deadline = np.maximum(test_preds[f"q{alpha}"], test_preds["p50"]) + offset
    return {"alpha": alpha, "offset_days": offset, "deadline": deadline}


# ----------------------------------------------------------------------- figures


def plot_calibration(y: np.ndarray, prob: np.ndarray, base_rate: float, path: str) -> None:
    bins = pd.qcut(prob, q=10, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": prob, "b": bins}).groupby("b", observed=True).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    lim = max(g["p"].max(), g["y"].max()) * 1.1
    ax.plot([0, lim], [0, lim], color=MUTED, lw=1, ls="--", label="Perfect calibration")
    ax.axhline(base_rate, color=OLIST, lw=2, label=f"Base-rate baseline ({base_rate:.1%})")
    ax.plot(g["p"], g["y"], color=OURS, lw=2, marker="o", ms=5, label="Late-risk model (isotonic)")
    ax.set(xlabel="Predicted late probability (decile mean)", ylabel="Observed late rate", xlim=(0, lim), ylim=(0, lim), title="Late-risk calibration, test set")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_buffers(y: np.ndarray, ours: np.ndarray, olist: np.ndarray, labels: tuple[str, str], path: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    bins = np.linspace(-20, 50, 71)
    ax.hist(olist - y, bins=bins, color=OLIST, alpha=0.55, label=labels[1])
    ax.hist(ours - y, bins=bins, color=OURS, alpha=0.55, label=labels[0])
    ax.axvline(0, color=INK, lw=1)
    ax.set(xlabel="Promised deadline minus actual delivery (days); < 0 means late", ylabel="Orders", title="Delivery promise slack, test set")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def shap_figures(df: pd.DataFrame, meta: FeatureMeta, eta: dict[str, Any]) -> dict[str, Any]:
    """SHAP summary + waterfall for the selected ETA model on <= 2000 test rows."""
    import shap

    sample = df.sample(n=min(2000, len(df)), random_state=config.SEED)
    X = to_model_frame(sample, meta)
    model = eta["model"]
    explainer = shap.TreeExplainer(model)
    sv = explainer(X)
    sv.feature_names = [HUMAN_NAMES.get(c, c) for c in X.columns]
    shap.plots.beeswarm(sv, max_display=15, show=False)
    plt.title("SHAP: what drives predicted delivery days (test sample)")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "shap_summary.png", dpi=110, bbox_inches="tight")
    plt.close("all")

    # Waterfall for the order with the largest actual delivery time in the sample.
    pos = int(np.argmax(sample[TARGET].to_numpy()))
    shap.plots.waterfall(sv[pos], max_display=12, show=False)
    plt.title(f"Largest-delay order in sample: actual {sample[TARGET].iloc[pos]:.1f} days")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "shap_waterfall.png", dpi=110, bbox_inches="tight")
    plt.close("all")

    mean_abs = pd.Series(np.abs(sv.values).mean(axis=0), index=X.columns).sort_values(ascending=False)
    return {"n_rows": len(sample), "top_features_mean_abs_shap_days": {k: float(v) for k, v in mean_abs.head(10).items()}}


# -------------------------------------------------------------------------- main


def evaluate(df: pd.DataFrame, meta: FeatureMeta, preds: dict[str, np.ndarray], tag: str) -> dict[str, Any]:
    y = df[TARGET].to_numpy()
    models = {
        "A_olist_estimate": preds["olist"],
        "B_ridge": preds["ridge"],
        "C_lightgbm": preds["lightgbm"],
        "C_xgboost": preds["xgboost"],
        "D_lightgbm_p50": preds["p50"],
    }
    out: dict[str, Any] = {"n": int(len(y)), "regression": {k: regression_metrics(y, v) for k, v in models.items()}}
    out["regression"]["selected_eta"] = regression_metrics(y, preds["selected"])
    out["mae_diff_selected_minus_olist"] = bootstrap_mae_diff(y, preds["selected"], preds["olist"])

    olist_dl = deadline_metrics(y, preds["olist"])
    ours_dl = deadline_metrics(y, preds["p90"])
    out["deadlines"] = {"olist_estimate": olist_dl, "ours_p90_conformal": ours_dl}

    target = olist_dl["sla_capture_rate_pct"] / 100
    m = matched_coverage_deadline(target, preds)
    matched = deadline_metrics(y, m["deadline"])
    gap_pp = matched["sla_capture_rate_pct"] - olist_dl["sla_capture_rate_pct"]
    coverage_ok = gap_pp >= -1.0
    out["matched_coverage"] = {
        "target_coverage_pct": olist_dl["sla_capture_rate_pct"],
        "quantile_alpha_used": m["alpha"],
        "conformal_offset_days": m["offset_days"],
        "ours": matched,
        "olist": olist_dl,
        "coverage_gap_pp": gap_pp,
        "coverage_within_1pp_or_higher": bool(coverage_ok),
        "promise_reduction_days": olist_dl["mean_promised_days"] - matched["mean_promised_days"],
    }
    # A "tighter than Olist" claim needs coverage within 1pp of Olist's (or higher) AND a
    # shorter mean promise. Checked for each of our deadline variants.
    checks = {}
    for name, dl in (("p90_conformal", ours_dl), ("matched_coverage", matched)):
        gap = dl["sla_capture_rate_pct"] - olist_dl["sla_capture_rate_pct"]
        checks[name] = {
            "coverage_gap_pp": gap,
            "promise_reduction_days": olist_dl["mean_promised_days"] - dl["mean_promised_days"],
            "over_buffer_reduction_days": olist_dl["over_buffer_days"] - dl["over_buffer_days"],
            "claim_allowed": bool(gap >= -1.0 and dl["mean_promised_days"] < olist_dl["mean_promised_days"]),
        }
    out["tighter_than_olist"] = {
        "rule": "coverage >= Olist coverage - 1pp and mean promised days < Olist's",
        "checks": checks,
        "claim_allowed": any(c["claim_allowed"] for c in checks.values()),
        "basis": [k for k, c in checks.items() if c["claim_allowed"]],
    }
    out["_matched_deadline"] = m["deadline"]

    late = df["is_late"].to_numpy()
    clf_base = float(joblib.load(config.MODELS_DIR / "late_classifier.joblib")["base_rate"])
    out["late_risk"] = {
        "test_late_rate": float(late.mean()),
        "roc_auc": float(roc_auc_score(late, preds["late_prob"])) if late.min() != late.max() else None,
        "pr_auc": float(average_precision_score(late, preds["late_prob"])) if late.max() == 1 else None,
        "pr_auc_base_rate_baseline": float(late.mean()),
        "brier": float(brier_score_loss(late, preds["late_prob"])),
        "brier_base_rate_baseline": float(brier_score_loss(late, np.full(len(late), clf_base))),
        "base_rate_used": clf_base,
        "roc_auc_uncalibrated": float(roc_auc_score(late, preds["late_raw"])) if late.min() != late.max() else None,
    }
    out["late_risk"]["brier_skill_score"] = 1 - out["late_risk"]["brier"] / out["late_risk"]["brier_base_rate_baseline"]
    log.info("[%s] selected MAE=%.3f olist MAE=%.3f", tag, out["regression"]["selected_eta"]["mae"], out["regression"]["A_olist_estimate"]["mae"])
    return out


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    meta: FeatureMeta = joblib.load(config.MODELS_DIR / "feature_meta.joblib")
    eta = joblib.load(config.MODELS_DIR / "eta_model.joblib")
    summary_path = config.REPORTS_DIR / "training_summary.json"
    training = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    test = df[df["split"] == "test"].reset_index(drop=True)
    preds = predict_all(test, meta)
    res = evaluate(test, meta, preds, "test")
    res.pop("_matched_deadline")

    metrics: dict[str, Any] = {
        "data_mode": "real" if not (config.RAW_DIR / "SYNTHETIC").exists() else "synthetic",
        "selected_eta_model": eta["name"],
        "test_period": [str(test["order_purchase_timestamp"].min()), str(test["order_purchase_timestamp"].max())],
        "split_sizes": df["split"].value_counts().to_dict(),
        "validation": {
            k: training.get(k, {}).get("val_mae") for k in ("ridge", "lightgbm", "xgboost")
        }
        | {"quantile": training.get("quantile"), "optuna_trials": {k: training.get(k, {}).get("n_trials") for k in ("lightgbm", "xgboost")}},
        "test": res,
    }

    # Truckers' strike sensitivity: only meaningful if the window overlaps test.
    ts = test["order_purchase_timestamp"]
    in_strike = ((ts >= config.STRIKE_START) & (ts <= pd.Timestamp(config.STRIKE_END) + pd.Timedelta(days=1))).to_numpy()
    if in_strike.any():
        keep = ~in_strike
        sub = test[keep].reset_index(drop=True)
        sub_preds = {k: v[keep] for k, v in preds.items()}
        r = evaluate(sub, meta, sub_preds, "test_ex_strike")
        r.pop("_matched_deadline")
        metrics["strike_sensitivity"] = {"applicable": True, "n_excluded": int(in_strike.sum()), "test_ex_strike": r}
    else:
        metrics["strike_sensitivity"] = {
            "applicable": False,
            "reason": f"Test purchases start {ts.min()}, after the {config.STRIKE_START}..{config.STRIKE_END} strike window (it falls in validation).",
        }

    y = test[TARGET].to_numpy()
    plot_calibration(test["is_late"].to_numpy(), preds["late_prob"], res["late_risk"]["base_rate_used"], str(config.FIGURES_DIR / "calibration.png"))
    plot_buffers(y, preds["p90"], preds["olist"], ("Ours: P90 + conformal", "Olist estimate"), str(config.FIGURES_DIR / "deadline_slack.png"))
    try:
        metrics["shap"] = shap_figures(test, meta, eta)
    except Exception as exc:  # SHAP is a report artifact; never block the metrics on it
        log.warning("SHAP failed: %s", exc)
        metrics["shap"] = {"error": str(exc)}

    out = config.REPORTS_DIR / "metrics.json"
    out.write_text(json.dumps(metrics, indent=2, default=float))
    log.info("Wrote %s", out)


if __name__ == "__main__":
    main()
