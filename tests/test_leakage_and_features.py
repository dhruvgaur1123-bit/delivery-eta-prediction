"""Leakage, feature and API tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data_loader import chronological_split
from src.features import CLASSIFIER_FEATURES, FEATURES, haversine_km, history_block, known_stats

ROOT = Path(__file__).resolve().parents[1]


# 1 ------------------------------------------------------------------ haversine
def test_haversine_sao_paulo_to_rio() -> None:
    d = haversine_km(np.array([-23.5505]), np.array([-46.6333]), np.array([-22.9068]), np.array([-43.1729]))[0]
    assert abs(d - 357) <= 5


# 2 ----------------------------------------------------------- history leakage
def test_history_uses_only_values_known_at_purchase_time() -> None:
    t = pd.Timestamp("2018-01-10 12:00")
    events = pd.DataFrame(
        {
            "seller_id": ["s1", "s1"],
            # Purchased before t but delivered after t: unknown at t, must be excluded.
            # Purchased before t and delivered before t: known, must be included.
            "purchase": [pd.Timestamp("2018-01-01"), pd.Timestamp("2018-01-02")],
            "known_at": [pd.Timestamp("2018-01-15"), pd.Timestamp("2018-01-05")],
            "value": [14.0, 3.0],
        }
    )
    rows = pd.DataFrame({"order_purchase_timestamp": [t], "seller_id": ["s1"]})
    out = history_block(rows, "seller_id", "seller", events, events)
    assert out["seller_hist_n"].iloc[0] == 1
    # Only the 3-day order is known, so the group mean and the global prior are both 3.
    assert out["seller_hist_delivery_days"].iloc[0] == pytest.approx(3.0)

    # Once t passes the late order's delivery time, it becomes visible.
    later = rows.assign(order_purchase_timestamp=pd.Timestamp("2018-01-16"))
    assert history_block(later, "seller_id", "seller", events, events)["seller_hist_n"].iloc[0] == 2


def test_known_stats_respects_key_and_time() -> None:
    n, s = known_stats(
        q_keys=np.array([1, 2, 1]),
        q_times=np.array([100, 100, 50]),
        e_keys=np.array([1, 1, 2, 1]),
        e_times=np.array([10, 100, 20, 101]),
        e_vals=np.array([1.0, 2.0, 5.0, 7.0]),
    )
    assert n.tolist() == [2, 1, 1]
    assert s.tolist() == [3.0, 5.0, 1.0]


# 3 ---------------------------------------------------------- chronological split
def test_split_is_strictly_chronological() -> None:
    rng = np.random.default_rng(0)
    ts = pd.Timestamp("2017-01-01") + pd.to_timedelta(rng.integers(0, 10_000, 5000), unit="h")  # many ties
    frames = [pd.DataFrame({"order_purchase_timestamp": ts})]
    processed = config.PROCESSED_DIR / "features.parquet"
    if processed.exists():
        frames.append(pd.read_parquet(processed, columns=["order_purchase_timestamp"]))
    for df in frames:
        tr, va, te = chronological_split(df)
        assert len(tr) + len(va) + len(te) == len(df)
        assert tr["order_purchase_timestamp"].max() < va["order_purchase_timestamp"].min()
        assert va["order_purchase_timestamp"].max() < te["order_purchase_timestamp"].min()


# 4 ------------------------------------------------------------- banned columns
def test_no_banned_columns_in_features() -> None:
    assert not set(FEATURES) & config.BANNED_FEATURES
    assert not set(CLASSIFIER_FEATURES) & config.BANNED_FEATURES
    # Olist's own estimate is kept out of the ETA regressors so the benchmark stays independent.
    assert "olist_estimated_days" not in FEATURES
    meta_path = config.MODELS_DIR / "feature_meta.joblib"
    if meta_path.exists():
        import joblib

        meta = joblib.load(meta_path)
        assert not set(meta.features) & config.BANNED_FEATURES
        assert "olist_estimated_days" not in meta.features


# 5 ---------------------------------------------------------------- API schema
@pytest.fixture(scope="module")
def models_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Trained models: reuse the project's, or build a synthetic --fast set in a temp dir."""
    needed = ["feature_meta.joblib", "eta_model.joblib", "quantile_models.joblib", "late_classifier.joblib"]
    if all((config.MODELS_DIR / f).exists() for f in needed):
        return config.MODELS_DIR
    tmp = tmp_path_factory.mktemp("pipeline")
    env = os.environ | {
        "ETA_RAW_DIR": str(tmp / "raw"),
        "ETA_PROCESSED_DIR": str(tmp / "processed"),
        "ETA_MODELS_DIR": str(tmp / "models"),
        "ETA_REPORTS_DIR": str(tmp / "reports"),
    }
    py = sys.executable
    subprocess.run([py, "scripts/make_synthetic_olist.py", "--out", str(tmp / "raw"), "--orders", "6000"], cwd=ROOT, env=env, check=True)
    subprocess.run([py, "-m", "src.features"], cwd=ROOT, env=env, check=True)
    subprocess.run([py, "-m", "src.train", "--fast"], cwd=ROOT, env=env, check=True)
    return tmp / "models"


def test_predict_eta_endpoint_schema(models_dir: Path) -> None:
    from fastapi.testclient import TestClient

    from app.main import app, state
    from src.predict import ETAPredictor

    with TestClient(app) as client:
        state["predictor"] = ETAPredictor(models_dir)
        assert client.get("/health").json() == {"status": "ok", "models_loaded": True}

        meta = state["predictor"].meta
        known = int(next(iter(meta.geo.prefix_lat)))
        body = {
            "seller_zip_code_prefix": known,
            "customer_zip_code_prefix": known,
            "product_weight_g": 1200,
            "product_length_cm": 30,
            "product_height_cm": 15,
            "product_width_cm": 20,
            "price": 129.9,
            "freight_value": 18.5,
            "purchase_timestamp": "2018-07-10T14:30:00",
            "estimated_delivery_date": "2018-08-01T00:00:00",
        }
        r = client.post("/predict_eta", json=body)
        assert r.status_code == 200, r.text
        out = r.json()
        assert set(out) == {"predicted_eta_days", "sla_p90_days", "late_delivery_probability", "top_delay_drivers", "warnings"}
        assert out["predicted_eta_days"] > 0
        assert out["sla_p90_days"] >= out["predicted_eta_days"]
        assert 0.0 <= out["late_delivery_probability"] <= 1.0
        assert len(out["top_delay_drivers"]) == 3
        assert all(set(d) == {"feature", "contribution_days"} for d in out["top_delay_drivers"])

        # Unknown zip: state-level fallback with a warning, not an error.
        unknown = next(p for p in range(1000, 99999) if p not in meta.geo.prefix_lat)
        r = client.post("/predict_eta", json=body | {"customer_zip_code_prefix": unknown})
        assert r.status_code == 200, r.text
        assert any("Unknown customer zip" in w for w in r.json()["warnings"])

        # Pydantic validation rejects impossible input.
        assert client.post("/predict_eta", json=body | {"product_weight_g": -1}).status_code == 422
