"""Project-wide paths and constants.

Paths can be overridden with environment variables so that tests and CI can run the
whole pipeline inside a temporary directory without touching real artifacts.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _path(env: str, default: Path) -> Path:
    return Path(os.environ.get(env, str(default)))


RAW_DIR = _path("ETA_RAW_DIR", ROOT / "data" / "raw")
PROCESSED_DIR = _path("ETA_PROCESSED_DIR", ROOT / "data" / "processed")
MODELS_DIR = _path("ETA_MODELS_DIR", ROOT / "models")
REPORTS_DIR = _path("ETA_REPORTS_DIR", ROOT / "reports")
FIGURES_DIR = REPORTS_DIR / "figures"

SEED = 42

# Chronological split fractions (train, validation, test).
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)

# Target sanity bounds in days.
MIN_DAYS, MAX_DAYS = 0.0, 90.0

# Months with fewer delivered orders than this are treated as sparse.
MIN_ORDERS_PER_MONTH = 100

# Bayesian smoothing strength for history features.
SMOOTHING_K = 10.0

# Number of product categories kept by name; the rest become "other".
TOP_N_CATEGORIES = 20

# Brazilian truckers' strike window used for the sensitivity check.
STRIKE_START, STRIKE_END = "2018-05-21", "2018-06-01"

# Columns that are only known after checkout and must never be model features.
BANNED_FEATURES = frozenset(
    {
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
        "review_score",
        "review_comment_title",
        "review_comment_message",
        "review_creation_date",
        "review_answer_timestamp",
        "actual_delivery_days",
        "is_late",
    }
)

RAW_FILES = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
}
