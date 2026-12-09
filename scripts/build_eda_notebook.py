"""Create and execute notebooks/01_eda_and_olist_baseline_audit.ipynb (outputs embedded).

Usage: python scripts/build_eda_notebook.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "01_eda_and_olist_baseline_audit.ipynb"

CELLS: list[tuple[str, str]] = [
    ("md", """# EDA and audit of Olist's delivery estimate

This notebook looks at the cleaned delivered orders (`data/processed/features.parquet`, built by
`python -m src.features`) and audits Olist's production estimate (`order_estimated_delivery_date`),
which is the benchmark for this project. Only aggregates are shown; no raw rows are printed."""),
    ("code", """import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
df = pd.read_parquet(ROOT / "data/processed/features.parquet")
audit = json.loads((ROOT / "reports/data_audit.json").read_text())
mode = "SYNTHETIC" if (ROOT / "data/raw/SYNTHETIC").exists() else "real Olist"
plt.rcParams.update({"figure.dpi": 80, "axes.spines.top": False, "axes.spines.right": False})
print(f"Data mode: {mode}; {len(df):,} cleaned delivered orders")"""),
    ("md", "## 1. Orders per month and trimming\n\nThe split uses the longest run of months with at least 100 delivered orders. Purchases near the end of the snapshot are dropped because orders still in transit are missing (delivered-only censoring)."),
    ("code", """pm = pd.Series(audit["orders_per_month"])
print("Delivered orders per purchase month (before trimming):")
print(pm.to_string())
print("\\nKept month range:", audit["kept_month_range"], "| dropped (sparse months):", audit["n_dropped_sparse_months"])
print("Censoring cutoff:", audit["censoring_cutoff"], "| dropped:", audit["n_dropped_censoring"])
print("Weekly delivered share, last weeks before the cutoff:")
print(pd.Series(audit["weekly_delivered_share_tail"]).to_string())"""),
    ("code", """fig, ax = plt.subplots(figsize=(8, 3))
m = df.groupby(df["order_purchase_timestamp"].dt.to_period("M")).size()
colors = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}
split_of_month = df.groupby(df["order_purchase_timestamp"].dt.to_period("M"))["split"].agg(lambda s: s.mode()[0])
ax.bar(m.index.astype(str), m.values, color=[colors[s] for s in split_of_month])
ax.set_title("Orders per month (colour = majority split: train / val / test)")
ax.tick_params(axis="x", rotation=90)
plt.tight_layout(); plt.show()
print({k: v for k, v in audit["split_sizes"].items()}, audit["split_ranges"])"""),
    ("md", "## 2. Target distribution"),
    ("code", """print(df["actual_delivery_days"].describe(percentiles=[.5, .9, .95, .99]).round(2).to_string())
fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(df["actual_delivery_days"], bins=90, color="#257de0")
ax.set(xlabel="Actual delivery days", ylabel="Orders", title="Delivery time distribution")
plt.tight_layout(); plt.show()"""),
    ("md", "## 3. Olist's estimate: a padded promise, not a point forecast\n\nIf Olist's date were a median forecast, about half of orders would arrive after it. In practice it is a conservative promise. That is why its MAE is large, and why the fair comparison is between *deadlines* at matched coverage."),
    ("code", """slack = df["olist_estimated_days"] - df["actual_delivery_days"]
print(f"Mean promised days: {df['olist_estimated_days'].mean():.2f}; mean actual: {df['actual_delivery_days'].mean():.2f}")
print(f"Median slack (promise - actual): {slack.median():.2f} days; share late: {df['is_late'].mean():.2%}")
print(f"MAE of Olist estimate as a point forecast: {slack.abs().mean():.2f} days")
fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(slack.clip(-30, 60), bins=90, color="#f47230")
ax.axvline(0, color="k", lw=1)
ax.set(xlabel="Olist promise minus actual (days); < 0 = late", ylabel="Orders", title="Olist estimate slack")
plt.tight_layout(); plt.show()"""),
    ("code", """late_m = df.groupby(df["order_purchase_timestamp"].dt.to_period("M")).agg(late_rate=("is_late", "mean"), actual=("actual_delivery_days", "median"), promised=("olist_estimated_days", "median"))
print(late_m.round(3).to_string())
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(late_m.index.astype(str), late_m["late_rate"] * 100, color="#ec4647", marker="o", lw=2)
ax.axvspan("2018-05", "2018-06", color="#cccccc", alpha=0.5, label="Truckers' strike (May 21 to Jun 1, 2018)")
ax.set(ylabel="Late %", title="Late-delivery rate by purchase month"); ax.legend(frameon=False)
ax.tick_params(axis="x", rotation=90); plt.tight_layout(); plt.show()"""),
    ("md", "## 4. Distance and corridor effects"),
    ("code", """bins = pd.cut(df["haversine_distance_km"], [0, 50, 200, 500, 1000, 2000, 4000], include_lowest=True)
print(df.groupby(bins, observed=True).agg(orders=("order_id", "size"), median_days=("actual_delivery_days", "median"), late_rate=("is_late", "mean"), median_promise=("olist_estimated_days", "median")).round(3).to_string())
top = df["corridor"].value_counts().head(10).index
print(df[df["corridor"].isin(top)].groupby("corridor").agg(orders=("order_id", "size"), median_days=("actual_delivery_days", "median"), late_rate=("is_late", "mean")).sort_values("orders", ascending=False).round(3).to_string())"""),
    ("md", "## 5. History features respect availability\n\nSeller and route history only counts orders whose delivery (or carrier hand-off) was already known at purchase time. New sellers start at the smoothed global prior."),
    ("code", """print(df[["seller_hist_n", "seller_hist_delivery_days", "route_hist_delivery_days", "seller_orders_30d", "recent_delivery_days_14d"]].describe().round(2).to_string())
print("\\nCorrelation with actual delivery days:")
print(df[["seller_hist_delivery_days", "route_hist_delivery_days", "haversine_distance_km", "olist_estimated_days"]].corrwith(df["actual_delivery_days"]).round(3).to_string())"""),
]


def main() -> None:
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(src) if kind == "md" else nbformat.v4.new_code_cell(src) for kind, src in CELLS]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(OUT.parent)}})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, OUT)
    print(f"Wrote executed notebook {OUT}")


if __name__ == "__main__":
    main()
