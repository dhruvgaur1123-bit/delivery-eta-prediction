"""FastAPI service: delivery ETA, P90 SLA bound and late-delivery probability.

Run: uvicorn app.main:app --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from typing import AsyncIterator

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from src.predict import ETAPredictor, OrderRequest

state: dict[str, ETAPredictor] = {}


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    try:
        state["predictor"] = ETAPredictor()
    except FileNotFoundError:
        pass  # /health reports models_loaded=false; /predict_eta returns 503
    yield
    state.clear()


app = FastAPI(title="Olist Delivery ETA API", version="1.0.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    seller_zip_code_prefix: int = Field(..., ge=1000, le=99999, examples=[13023])
    customer_zip_code_prefix: int = Field(..., ge=1000, le=99999, examples=[22790])
    product_weight_g: float = Field(..., gt=0, le=100_000, examples=[1200])
    product_length_cm: float = Field(..., gt=0, le=300, examples=[30])
    product_height_cm: float = Field(..., gt=0, le=300, examples=[15])
    product_width_cm: float = Field(..., gt=0, le=300, examples=[20])
    price: float = Field(..., gt=0, examples=[129.9])
    freight_value: float = Field(..., ge=0, examples=[18.5])
    purchase_timestamp: datetime = Field(..., examples=["2018-07-10T14:30:00"])
    estimated_delivery_date: datetime = Field(..., examples=["2018-08-01T00:00:00"])
    seller_id: str | None = Field(None, description="Optional: enables seller-specific history")
    product_category: str | None = Field(None, description="Optional Olist category name (Portuguese)")

    @model_validator(mode="after")
    def _estimate_after_purchase(self) -> "PredictRequest":
        if self.estimated_delivery_date <= self.purchase_timestamp:
            raise ValueError("estimated_delivery_date must be after purchase_timestamp")
        return self


class Driver(BaseModel):
    feature: str
    contribution_days: float


class PredictResponse(BaseModel):
    predicted_eta_days: float
    sla_p90_days: float
    late_delivery_probability: float
    top_delay_drivers: list[Driver]
    warnings: list[str]


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "models_loaded": "predictor" in state}


@app.post("/predict_eta", response_model=PredictResponse)
def predict_eta(req: PredictRequest) -> PredictResponse:
    predictor = state.get("predictor")
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models not loaded. Run `make all` first.")
    data = req.model_dump()
    for k in ("purchase_timestamp", "estimated_delivery_date"):
        data[k] = pd.Timestamp(data[k]).tz_localize(None)
    return PredictResponse(**predictor.predict(OrderRequest(**data)))
