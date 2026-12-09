"""Single-order inference used by the API.

Seller/route history comes from a snapshot frozen at the end of the training period,
so served history features go stale over time (see README limitations).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from src import config
from src.features import HUMAN_NAMES, FeatureMeta, add_classifier_features, add_geo_features, calendar_features, to_model_frame


@dataclass
class OrderRequest:
    seller_zip_code_prefix: int
    customer_zip_code_prefix: int
    product_weight_g: float
    product_length_cm: float
    product_height_cm: float
    product_width_cm: float
    price: float
    freight_value: float
    purchase_timestamp: pd.Timestamp
    estimated_delivery_date: pd.Timestamp
    seller_id: str | None = None
    product_category: str | None = None


class ETAPredictor:
    def __init__(self, models_dir: Path = config.MODELS_DIR) -> None:
        self.meta: FeatureMeta = joblib.load(models_dir / "feature_meta.joblib")
        self.eta = joblib.load(models_dir / "eta_model.joblib")
        self.quant = joblib.load(models_dir / "quantile_models.joblib")
        self.clf = joblib.load(models_dir / "late_classifier.joblib")

    # ----------------------------------------------------------------- features

    def _resolve_zip(self, prefix: int, role: str, warnings: list[str]) -> tuple[float, float, str, str]:
        geo = self.meta.geo
        if prefix in geo.prefix_lat:
            return geo.prefix_lat[prefix], geo.prefix_lng[prefix], geo.prefix_state.get(prefix) or geo.guess_state(prefix), geo.prefix_city.get(prefix, "")
        state = geo.guess_state(prefix)
        warnings.append(f"Unknown {role} zip prefix {prefix}: using the median location of state {state}.")
        return geo.state_lat[state], geo.state_lng[state], state, ""

    def build_row(self, req: OrderRequest) -> tuple[pd.DataFrame, list[str]]:
        warnings: list[str] = []
        s_lat, s_lng, s_state, s_city = self._resolve_zip(req.seller_zip_code_prefix, "seller", warnings)
        c_lat, c_lng, c_state, c_city = self._resolve_zip(req.customer_zip_code_prefix, "customer", warnings)
        geo_imputed = int(len(warnings) > 0)
        row = pd.DataFrame(
            {
                "seller_lat": [s_lat],
                "seller_lng": [s_lng],
                "customer_lat": [c_lat],
                "customer_lng": [c_lng],
                "seller_state": [s_state],
                "customer_state": [c_state],
                # Unknown cities never match, so is_same_city falls back to 0.
                "seller_city": [s_city or "?seller"],
                "customer_city": [c_city or "?customer"],
            }
        )
        row = add_geo_features(row)
        row["max_distance_km"] = row["haversine_distance_km"]
        row["mean_distance_km"] = row["haversine_distance_km"]
        row["geo_imputed"] = geo_imputed
        row["total_weight_kg"] = req.product_weight_g / 1000.0
        row["total_vol_weight_kg"] = req.product_length_cm * req.product_height_cm * req.product_width_cm / 6000.0
        row["n_items"] = 1
        row["n_sellers"] = 1
        row["freight_sum"] = req.freight_value
        row["price_sum"] = req.price
        row["freight_to_price_ratio"] = req.freight_value / max(req.price, 0.01)
        row["dims_missing"] = 0
        cat = req.product_category if req.product_category in self.meta.top_categories else "other"
        row["product_category"] = cat

        if req.seller_id and req.seller_id not in self.meta.history.seller:
            warnings.append("Unknown seller_id: seller history falls back to the global prior.")
        for k, v in self.meta.history.lookup(req.seller_id, row["corridor"].iloc[0]).items():
            row[k] = v

        ts = pd.Series([req.purchase_timestamp])
        row = pd.concat([row, calendar_features(ts).reset_index(drop=True)], axis=1)
        row["olist_estimated_days"] = (req.estimated_delivery_date - req.purchase_timestamp).total_seconds() / 86400.0
        row = add_classifier_features(row)
        if req.purchase_timestamp > self.meta.history.cutoff + pd.Timedelta(days=180):
            warnings.append(f"History features are a snapshot as of {self.meta.history.cutoff.date()} and may be stale.")
        return row, warnings

    # ---------------------------------------------------------------- predict

    def _contributions(self, X: pd.DataFrame) -> np.ndarray:
        """Per-feature contributions in days (last column is the bias)."""
        model = self.eta["model"]
        if self.eta["name"] == "lightgbm":
            return np.asarray(model.predict(X, num_iteration=model.best_iteration, pred_contrib=True))[0]
        booster = model.get_booster()
        dm = xgb.DMatrix(X, enable_categorical=True)
        return booster.predict(dm, pred_contribs=True, iteration_range=(0, model.best_iteration + 1))[0]

    def predict(self, req: OrderRequest) -> dict[str, Any]:
        row, warnings = self.build_row(req)
        X = to_model_frame(row, self.meta)
        model = self.eta["model"]
        if self.eta["name"] == "lightgbm":
            eta = float(model.predict(X, num_iteration=model.best_iteration)[0])
        else:
            eta = float(model.predict(X)[0])

        qm = self.quant["models"]
        p50 = float(qm[0.5].predict(X, num_iteration=qm[0.5].best_iteration)[0])
        p90_alpha = self.quant["p90_alpha"]
        p90 = float(qm[p90_alpha].predict(X, num_iteration=qm[p90_alpha].best_iteration)[0])
        p90 = max(p90, p50) + float(self.quant["p90_offset"])
        p90 = max(p90, eta)

        Xc = to_model_frame(row, self.meta, self.clf["features"])
        raw = self.clf["model"].predict(Xc, num_iteration=self.clf["model"].best_iteration)
        prob = float(self.clf["calibrator"].predict(raw)[0])

        contrib = pd.Series(self._contributions(X)[:-1], index=X.columns)
        # Merge sin/cos pairs etc. that share a human-readable name.
        grouped = contrib.groupby(contrib.index.map(lambda c: HUMAN_NAMES.get(c, c))).sum()
        top = grouped.reindex(grouped.abs().sort_values(ascending=False).index).head(3)
        return {
            "predicted_eta_days": round(eta, 3),
            "sla_p90_days": round(p90, 3),
            "late_delivery_probability": round(prob, 4),
            "top_delay_drivers": [{"feature": k, "contribution_days": round(float(v), 3)} for k, v in top.items()],
            "warnings": warnings,
        }
