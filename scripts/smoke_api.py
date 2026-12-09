"""Smoke-test POST /predict_eta in-process and save the response to reports/api_example.json.

Usage: python scripts/smoke_api.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from src import config  # noqa: E402

REQUEST = {
    "seller_zip_code_prefix": 13023,
    "customer_zip_code_prefix": 22790,
    "product_weight_g": 1200,
    "product_length_cm": 30,
    "product_height_cm": 15,
    "product_width_cm": 20,
    "price": 129.9,
    "freight_value": 18.5,
    "purchase_timestamp": "2018-07-10T14:30:00",
    "estimated_delivery_date": "2018-08-01T00:00:00",
}


def main() -> None:
    with TestClient(app) as client:
        health = client.get("/health").json()
        r = client.post("/predict_eta", json=REQUEST)
    if r.status_code != 200 or not health.get("models_loaded"):
        sys.exit(f"Smoke test failed: health={health} status={r.status_code} body={r.text}")
    out = {"request": REQUEST, "response": r.json()}
    (config.REPORTS_DIR / "api_example.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["response"], indent=2))


if __name__ == "__main__":
    main()
