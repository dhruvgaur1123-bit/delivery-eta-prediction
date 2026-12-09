# Decisions log

One line each: decision, then the reason. Exact counts live in `reports/data_audit.json` and `reports/metrics.json`.

## Environment and data
- **Data path: (c) Kaggle API.** `data/raw/` was empty and no Olist zip was found in Downloads. `~/.kaggle/credentials.json` (a `kaggle auth login` OAuth session) worked, so the real dataset was downloaded with `kaggle datasets download -d olistbr/brazilian-ecommerce`. Results are **real Olist results**.
- Repository root = the existing empty working directory `D:\Projects\delivery-eta-prediction`, not a nested `./delivery-eta-prediction/`. It already had the repo name, and nesting would have duplicated it.
- Virtualenv built with the `virtualenv` package, because the stdlib `venv` module was missing from every local Python install. Python 3.12.5.
- `six` added to requirements: kaggle 2.2.5 imports it without declaring it as a dependency.
- `make` is not installed on the Windows dev machine. Each Makefile target's command was run directly, in the same order as `make all`. CI (Ubuntu) has `make`; the Makefile is the documented entry point.
- Reference repos were not fetched or read; they are credited only as design inspiration, as the brief allows ("read if reachable"). All code was written from scratch.
- Added `src/config.py` (paths, constants, banned list) and `scripts/build_eda_notebook.py` and `scripts/smoke_api.py`, beyond the suggested layout, to keep constants in one place and make the notebook and API smoke test reproducible.

## Cleaning and split
- Kept `order_status == "delivered"` with non-null purchase and delivered timestamps; target = fractional days; dropped target <= 0 or > 90 days (count in `data_audit.json: n_dropped_target_out_of_range`).
- Sparse months: kept the **longest run of consecutive months with >= 100 delivered orders** (2017-01..2018-08). This drops 2016-09 and 2016-12 (1 order each) and also 2016-10, an isolated month followed by a month with no orders.
- End-of-range censoring: last observed delivery is 2018-10-17. Purchases after `last_delivery - p99(delivery days)` are dropped, and so are trailing weeks whose delivered share falls more than 2 pp below the median weekly share. The week of 2018-08-27 (~89% delivered vs ~98% typical) triggers the cutoff at 2018-08-27. A mild decline in delivered share through Jul–Aug 2018 (~99% to ~97%) is documented as residual censoring in the README limitations.
- Split thresholds are timestamp quantiles (70/15/15) with `<` / `>=` boundaries, so tied timestamps never straddle splits and `max(train) < min(val) < min(test)` holds strictly.
- The May 2018 truckers' strike window lies in **validation**, not test. The sensitivity check is therefore reported as "not applicable" automatically.

## Features
- Geolocation: points outside lat [-34, 6] / lng [-74, -34] dropped; median lat/lng per zip prefix; a missing prefix falls back to the median of that state's prefix medians, with `geo_imputed = 1`.
- API: requests carry zip prefixes but no state. For an unknown prefix, the state is guessed from the numerically nearest known prefix (CEP ranges are contiguous per state) and a warning is returned.
- Top-20 product categories are chosen on **train rows only**. Missing product dimensions are imputed from catalogue category medians (product metadata only, no target information).
- History event pool = every delivered order with a sane target, *including* orders outside the trimmed months. A past order is only used once its value is known (delivered/carrier date <= t), so this adds history without leaking.
- Seller history events come from every (order, seller) pair, so a multi-seller order's delivery time counts for each of its sellers. Corridor history uses one event per order (primary-seller corridor).
- Dispatch events come from all orders with a carrier date (including not-yet-delivered ones), dropping negative dispatch times (data errors).
- Seller 30-day volume uses the window `[t - 30d, t)`; the order itself and simultaneous orders are excluded.
- Added `recent_delivery_days_14d` (platform mean delivery time over deliveries *known* in the last 14 days). It follows the same availability rule and gives the model a way to track drift.
- Serving uses a history snapshot frozen at the last training purchase timestamp. `seller_id` is an optional request field (the brief's request has no seller id); without it, seller history falls back to the global prior.

## Modeling
- Ridge alpha chosen on a validation grid; OneHotEncoder(min_frequency=20) + StandardScaler + median imputation.
- LightGBM / XGBoost: Optuna TPE (seed 42), <= 40 trials, 600 s timeout each, objective L1 or Huber (alpha/huber_slope tuned), early stopping (100 rounds) on validation MAE, native categorical handling. XGBoost `base_score` = train median so the L1/pseudo-Huber objectives start near the right level. The best by validation MAE becomes `predicted_eta_days`.
- Quantile LightGBM reuses the tuned LightGBM structural parameters with `objective=quantile`. A grid of alphas {0.5, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97} is trained so evaluation can match Olist's coverage without retraining.
- P90: `max(q0.9, q0.5)` (no crossing) plus a split-conformal offset fitted on validation for 90% coverage. Validation is also used for early stopping, a small optimism that is documented.
- Matched coverage: target = Olist's test coverage (a property of the baseline only). We pick the trained alpha nearest the target and fit a conformal offset on **validation** predictions; test labels never shape our deadline.
- "Tighter than Olist" rule, checked in code for each of our deadlines: coverage >= Olist's − 1 pp **and** mean promised days < Olist's. The README wording is generated from this check.
- Late-risk classifier: LightGBM binary on section-5 features + `olist_estimated_days`, with no stacking on regressor predictions. Validation is split chronologically in half: the first half drives early stopping, the second fits isotonic calibration, so the calibrator never sees data the booster was stopped on.
- **Disclosed iteration:** a first end-to-end evaluation run showed the late-risk classifier's Brier score was worse than the base-rate baseline (the late rate drifts: train 9.0%, val 5.3%, test 6.6%). After that run I added classifier-only features that follow the availability rule: smoothed seller/corridor late rates, a platform late rate over the last 14 days, and promise slack (Olist days minus historical delivery time). I also widened the Ridge alpha grid and added `recent_delivery_days_14d`. This is one round of test-informed iteration, disclosed here. Further classifier tuning was judged on validation only. All reported numbers come from the final run.
- Bootstrap: 2000 paired resamples, seed 42, for the MAE difference (selected − Olist).
- SHAP: `shap.TreeExplainer` on 2000 test rows for the README figures. The API uses the model's native TreeSHAP contributions (`pred_contrib`), so serving doesn't depend on `shap`.

## Git / GitHub
- `dhruvgaur1123-bit/delivery-eta-prediction` already existed and was **empty and public**, so per the brief we pushed to it instead of creating a new name.
- Commits use the local identity Dhruv Gaur, with no co-author trailers, as instructed.
