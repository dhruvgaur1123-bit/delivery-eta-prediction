# Delivery ETA and Late-Delivery Risk Prediction on Olist Data

[![CI](https://github.com/dhruvgaur1123-bit/delivery-eta-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/dhruvgaur1123-bit/delivery-eta-prediction/actions/workflows/ci.yml)

<!-- BANNER:START -->
**Headline (real Olist data, chronological test set of 14,402 orders):** the selected model (`lightgbm`) has an ETA MAE of **3.56 days**, against **10.79 days** for Olist's own estimate (difference -7.23 days, 95% bootstrap CI [-7.35, -7.11]).
Our P90 + split-conformal deadline is met by 95.5% of orders (Olist: 93.4%) while promising **1.59 fewer days on average**.
<!-- BANNER:END -->

Leak-free delivery-time (ETA) prediction, calibrated delivery deadlines and late-delivery risk on the real
[Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).
Everything is benchmarked against **Olist's own production estimate** (`order_estimated_delivery_date`).

## Why compare against Olist's estimate?

Olist shows every customer a promised delivery date at checkout, so it is a real production baseline built with
the same checkout-time information. It is also a *promise*, not a point forecast: it carries a large safety buffer.
This project compares on two levels:

1. **Point accuracy (ETA):** how close is the predicted number of days to the actual delivery time?
2. **Deadline quality (SLA):** how often is the promised date met, and how much padding does it carry? Our
   deadlines come from quantile models with split-conformal calibration. A "tighter than Olist" claim is only made
   when our on-time coverage is within 1 pp of Olist's or higher, and `src/evaluate.py` checks this automatically.

## Data and licence

- Source: *Brazilian E-Commerce Public Dataset by Olist*, Kaggle (`olistbr/brazilian-ecommerce`),
  licensed **CC BY-NC-SA 4.0**. The data is **not** redistributed here; `make data` downloads it with your Kaggle credentials.
- Tables used: orders, order_items, products, sellers, customers, geolocation. Calendar features come from the `holidays` package (`holidays.BR()`), plus Black Friday.
- Cleaning (numbers from `reports/data_audit.json`):

<!-- DATA:START -->
- Raw orders: 99,441; delivered with timestamps: 96,470.
- Dropped for target outside (0, 90] days: 77.
- Kept months 2017-01 to 2018-08 (longest run of months with ≥ 100 orders); dropped 267 orders.
- Censoring trim: purchases on/after 2018-08-27 dropped (116 orders).
- Final: 96,010 orders. Train / val / test = 67,207 / 14,401 / 14,402.
- Ranges: train 2017-01-05 to 2018-04-15, val 2018-04-15 to 2018-06-20, test 2018-06-20 to 2018-08-26.
<!-- DATA:END -->

## Architecture

```mermaid
flowchart LR
    A[Kaggle: Olist CSVs] --> B[data_loader.py<br/>delivered-only, target 0-90 d,<br/>month + censoring trims]
    B --> C[features.py<br/>geo, physical, calendar,<br/>leak-free seller/route history]
    C --> D[(features.parquet)]
    D --> E[train.py<br/>chronological 70/15/15]
    E --> E1[B. Ridge]
    E --> E2[C. LightGBM / XGBoost<br/>Optuna, L1/Huber]
    E --> E3[D. LightGBM quantiles<br/>+ split-conformal]
    E --> E4[E. Late-risk LightGBM<br/>+ isotonic calibration]
    E1 & E2 & E3 & E4 --> F[evaluate.py<br/>test once: metrics.json, SHAP, figures]
    E2 & E3 & E4 --> G[app/main.py<br/>FastAPI /predict_eta]
    F --> H[render_readme_table.py<br/>README tables + CV bullet]
```

## Leakage safety

- **Checkout-time features only.** These columns are banned as features (`src/config.py::BANNED_FEATURES`, enforced
  by a test): `order_approved_at`, `order_delivered_carrier_date`, `order_delivered_customer_date`,
  `order_estimated_delivery_date`, all review fields, and the targets.
- **Olist's estimate stays out of the ETA regressors**, so the benchmark is independent. Its derived lead time
  (`olist_estimated_days`) is used only by Baseline A and the late-risk classifier, where it is genuinely known at checkout.
- **Availability rule for history features.** A past order contributes to the features of an order bought at time *t*
  only if its value was *known* at *t*:
  - delivery-time stats (and late rates) use orders with `order_delivered_customer_date <= t`;
  - dispatch-time stats use orders with `order_delivered_carrier_date <= t`.

  Filtering on past purchase time is not enough: an order bought yesterday that arrives next week is unknown today.
  Stats are per seller and per `seller_state>customer_state` corridor, Bayesian-smoothed
  (`(n·mean + k·prior)/(n + k)`, k = 10, prior = global mean known at *t*), and computed vectorised with sorted cumulative
  sums and `np.searchsorted`. `tests/test_leakage_and_features.py` has a toy case where an order bought before *t*
  but delivered after *t* must be excluded.
- **Chronological split** by purchase time (70/15/15) with strict ordering, `max(train) < min(val) < min(test)`, also tested.
  Tuning, early stopping and calibration use validation only. The test split is scored once in `src/evaluate.py`.

## Results (chronological test set)

All numbers below are rendered by `scripts/render_readme_table.py` from `reports/metrics.json`.

### ETA accuracy (models A–D)

<!-- RESULTS:START -->
| Model | MAE (days) | RMSE | MAPE % (actual ≥ 1 d) | sMAPE % |
|---|---|---|---|---|
| A. Olist production estimate | 10.79 | 13.17 | 169.8 | 78.0 |
| B. Ridge (one-hot + scaling) | 4.35 | 5.83 | 61.6 | 46.5 |
| C. LightGBM (Optuna, L1/Huber) ✅ selected | 3.56 | 4.96 | 54.3 | 40.1 |
| C. XGBoost (Optuna, L1/Huber) | 3.84 | 5.19 | 59.7 | 42.4 |
| D. LightGBM quantile P50 | 3.56 | 4.96 | 54.3 | 40.1 |

MAE difference (selected − Olist): **-7.23 days**, 95% paired bootstrap CI [-7.35, -7.11] (2000 resamples). Test period: 2018-06-20 to 2018-08-26.

Validation MAE used for model selection: Ridge 4.68, LightGBM 4.05, XGBoost 4.13 (Optuna trials: {'lightgbm': 40, 'xgboost': 40}).

Olist's estimate is a *promise date* with a deliberate buffer, not a point forecast, so its MAE is expected to be large. The deadline comparison below is the fair one.
<!-- RESULTS:END -->

### Deadlines: SLA capture and over-buffer, including the matched-coverage comparison

<!-- DEADLINES:START -->
| Deadline | SLA capture % (delivered on/before) | Over-buffer, on-time orders (days) | Mean promised days |
|---|---|---|---|
| A. Olist estimated delivery date | 93.4 | 11.23 | 18.60 |
| D. Ours: P90 + split-conformal | 95.5 | 9.27 | 17.02 |
| D. Ours: matched to Olist's coverage (α = 0.93) | 97.3 | 11.52 | 19.45 |

P90 conformal offset fitted on validation: -0.04 days (validation coverage 90.0%). Matched-coverage deadline: quantile model α = 0.93 plus a conformal offset of 0.53 days, both fitted on validation to target Olist's test coverage (93.4%). Coverage gap: 3.88 pp.

**"Tighter than Olist" check** (rule: coverage >= Olist coverage - 1pp and mean promised days < Olist's):

- P90 + split-conformal: coverage gap 2.11 pp, mean promise 1.59 days shorter, over-buffer 1.96 days smaller → claim allowed.
- matched-coverage: coverage gap 3.88 pp, mean promise -0.84 days shorter, over-buffer -0.29 days smaller → claim not allowed.

✅ **Check passed** for: P90 + split-conformal. For these deadlines our promise is tighter than Olist's at equal or better on-time reliability.

Strike sensitivity: not applicable. Test purchases start 2018-06-20 20:51:47, after the 2018-05-21..2018-06-01 strike window (it falls in validation).
<!-- DEADLINES:END -->

![Deadline slack](reports/figures/deadline_slack.png)

### E. Late-delivery risk

<!-- LATERISK:START -->
| Metric (test) | E. Late-risk model (isotonic-calibrated) | Base-rate baseline |
|---|---|---|
| ROC-AUC | 0.681 | 0.500 |
| PR-AUC | 0.106 | 0.066 |
| Brier score | 0.0665 | 0.0622 |
| Brier skill score | -0.070 | 0 |

Test late rate: 6.6%; the baseline always predicts the training late rate (9.0%).

⚠️ **Honest reading:** the model *ranks* risk better than chance (ROC-AUC and PR-AUC above baseline), but its Brier score is **worse** than the constant base-rate baseline. The isotonic calibration was fitted on late validation (which includes the May 2018 strike lateness spike) and does not transfer to the calmer test period. Use the probability for ranking and prioritisation, not as a calibrated likelihood.
<!-- LATERISK:END -->

![Calibration](reports/figures/calibration.png)

### Explainability (SHAP)

<!-- SHAP:START -->
Top features by mean |SHAP| on 2000 test orders: `corridor` (2.14 d), `doy_cos` (1.11 d), `route_hist_delivery_days` (0.68 d), `haversine_distance_km` (0.57 d), `seller_hist_dispatch_days` (0.53 d).
<!-- SHAP:END -->

| Summary | Largest-delay order |
|---|---|
| ![SHAP summary](reports/figures/shap_summary.png) | ![SHAP waterfall](reports/figures/shap_waterfall.png) |

## Features

| Group | Features |
|---|---|
| Geospatial | haversine and Manhattan distance (primary seller = seller of the highest-priced item), max/mean distance across sellers, same city (accent-insensitive), same state, `seller_state>customer_state` corridor, seller/customer distance to their state capital, coordinates, `geo_imputed` flag (state-median fallback for unknown zip prefixes) |
| Physical / order | total weight, volumetric weight (L·H·W/6000), item count, seller count, freight, price, freight-to-price ratio, top-20 product category, `dims_missing` flag (dimensions imputed with category medians) |
| History (leak-free) | smoothed seller and corridor mean delivery days, mean dispatch days, known-order counts, seller volume over the previous 30 days, platform-wide delivery days over deliveries known in the last 14 days |
| Calendar | sin/cos of hour, day of week and day of year; weekend; Brazilian holiday; Black Friday; days to next holiday |
| Classifier only | Olist promised days, promise slack vs seller/corridor history, smoothed seller/corridor late rates, platform late rate over the last 14 days |

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
make data      # Kaggle download (needs Kaggle credentials)
make all       # features -> train -> evaluate -> notebook -> README tables -> tests
make serve     # FastAPI on :8000
```

There are no Kaggle credentials in CI, so `make synthetic` generates a small dataset with the Olist schema (demo mode).
It is used by CI and is clearly labelled; its numbers are not Olist results. `python -m src.train --fast` runs
3 Optuna trials on subsampled data as a smoke test. Full training uses up to 40 trials (10-minute timeout) per model
on CPU with fixed seeds.

## API

```bash
curl -X POST http://localhost:8000/predict_eta \
  -H "Content-Type: application/json" \
  -d '{"seller_zip_code_prefix": 13023, "customer_zip_code_prefix": 22790,
       "product_weight_g": 1200, "product_length_cm": 30, "product_height_cm": 15, "product_width_cm": 20,
       "price": 129.9, "freight_value": 18.5,
       "purchase_timestamp": "2018-07-10T14:30:00", "estimated_delivery_date": "2018-08-01T00:00:00"}'
```

<!-- API_EXAMPLE:START -->
Example response (from `make smoke`, real model output):

```json
{
  "predicted_eta_days": 13.809,
  "sla_p90_days": 25.151,
  "late_delivery_probability": 0.1884,
  "top_delay_drivers": [
    {
      "feature": "Time of year",
      "contribution_days": -2.287
    },
    {
      "feature": "Shipping corridor (state to state)",
      "contribution_days": 1.94
    },
    {
      "feature": "Route's past delivery time",
      "contribution_days": 1.471
    }
  ],
  "warnings": []
}
```
<!-- API_EXAMPLE:END -->

The response contains `predicted_eta_days`, `sla_p90_days` (conformal P90 bound), `late_delivery_probability`
(calibrated), `top_delay_drivers` (three human-readable features with signed contributions in days, from the
model's native TreeSHAP contributions), and `warnings`. An unknown zip prefix falls back to the median location of
its state (guessed from the nearest known prefix, since Brazilian CEP ranges are contiguous per state) and adds a
warning instead of failing. Optional `seller_id` and `product_category` fields enable seller history and category features.

## Limitations

- **Censoring.** Only delivered orders have a target. Late, still-in-transit orders near the end of the snapshot are
  missing, which biases the final weeks toward fast deliveries. Trailing purchases are trimmed (see data audit), but
  some bias toward fast deliveries likely remains.
- **Static history snapshot at serving time.** The API uses seller and corridor history frozen at the end of the training
  period; in production these would be refreshed by a streaming feature store.
- **Distribution shift.** Delivery times fell sharply during 2018, so deadlines calibrated on validation can be
  conservative on later data. Conformal guarantees assume exchangeability, which time series violate.
- **Truckers' strike (21 May to 1 Jun 2018).** It falls in the validation window, not the test window (see the
  sensitivity note above). It affects early stopping and calibration.
- **No real-time carrier signals** (tracking scans, carrier capacity, weather). Orders with several sellers are reduced to a
  primary seller plus max/mean distance.
- Late-delivery risk is inherently hard to predict at checkout. Treat the probability as a ranking signal for prioritisation, not a certainty.

## Project layout

```text
src/        config, data_loader, features, train, evaluate, predict
app/        FastAPI service
scripts/    download_data, make_synthetic_olist, render_readme_table, build_eda_notebook
notebooks/  01_eda_and_olist_baseline_audit.ipynb (executed)
reports/    metrics.json, data_audit.json, training_summary.json, figures/
docs/       DECISIONS.md, CV_BULLET.md
tests/      leakage, split, feature and API tests
```

## Acknowledgements

- Data: Olist, *Brazilian E-Commerce Public Dataset by Olist* (Kaggle, CC BY-NC-SA 4.0).
- Design inspiration only; all code here was written from scratch and no code was copied:
  - [kjayasravani/Swiggy-Delivery-Time-Prediction](https://github.com/kjayasravani/Swiggy-Delivery-Time-Prediction):
    geospatial distance features and benchmarking several regressors for delivery time.
  - [Ratnesh-181998/Food-Delivery-Order-Real-Time-ETA-ML-Prediction-System](https://github.com/Ratnesh-181998/Food-Delivery-Order-Real-Time-ETA-ML-Prediction-System)
    (MIT, a Zomato food-delivery ETA system): a modular training pipeline and FastAPI model serving.
  - Neither project's data (e.g. `swiggy.csv`) is used here.

## Licence

Code: MIT © Dhruv Gaur. Data: CC BY-NC-SA 4.0 (Olist), not included.
