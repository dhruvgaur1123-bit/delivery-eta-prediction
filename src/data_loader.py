"""Load the raw Olist tables, clean delivered orders and build chronological splits."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

log = logging.getLogger(__name__)

ORDER_TS_COLS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


def load_raw(raw_dir: Path = config.RAW_DIR) -> dict[str, pd.DataFrame]:
    """Read the six Olist CSVs used by the project."""
    missing = [f for f in config.RAW_FILES.values() if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing raw files in {raw_dir}: {missing}. Run `make data`.")
    tables = {name: pd.read_csv(raw_dir / fname) for name, fname in config.RAW_FILES.items()}
    for col in ORDER_TS_COLS:
        tables["orders"][col] = pd.to_datetime(tables["orders"][col], errors="coerce")
    for key in ("customer_zip_code_prefix",):
        tables["customers"][key] = tables["customers"][key].astype(int)
    tables["sellers"]["seller_zip_code_prefix"] = tables["sellers"]["seller_zip_code_prefix"].astype(int)
    return tables


def delivery_days(end: pd.Series, start: pd.Series) -> pd.Series:
    """Fractional days between two timestamp columns."""
    return (end - start).dt.total_seconds() / 86400.0


@dataclass
class CleaningReport:
    """What the cleaning step removed and why; saved to reports/data_audit.json."""

    n_orders_raw: int = 0
    n_delivered_with_timestamps: int = 0
    n_dropped_target_out_of_range: int = 0
    n_dropped_no_items: int = 0
    kept_month_range: tuple[str, str] = ("", "")
    n_dropped_sparse_months: int = 0
    censoring_cutoff: str = ""
    n_dropped_censoring: int = 0
    n_final: int = 0
    orders_per_month: dict[str, int] = field(default_factory=dict)
    weekly_delivered_share_tail: dict[str, float] = field(default_factory=dict)


def _longest_dense_month_run(counts: pd.Series, min_orders: int) -> tuple[pd.Period, pd.Period]:
    """Longest run of consecutive calendar months that each have >= min_orders orders."""
    full = counts.reindex(pd.period_range(counts.index.min(), counts.index.max(), freq="M"), fill_value=0)
    best, cur_start, best_len = (None, None), None, 0
    for month, n in full.items():
        if n >= min_orders:
            cur_start = cur_start or month
            run_len = (month - cur_start).n + 1
            if run_len > best_len:
                best, best_len = (cur_start, month), run_len
        else:
            cur_start = None
    return best  # type: ignore[return-value]


def clean_orders(orders: pd.DataFrame, items: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, CleaningReport]:
    """Return (modeling orders, history-event orders, report).

    The history-event frame is every delivered order with a sane target, before the
    month/censoring trims. It is only used as a pool of *past* events for the
    leak-free history features, never as training rows.
    """
    rep = CleaningReport(n_orders_raw=len(orders))
    df = orders[
        (orders["order_status"] == "delivered")
        & orders["order_purchase_timestamp"].notna()
        & orders["order_delivered_customer_date"].notna()
    ].copy()
    rep.n_delivered_with_timestamps = len(df)

    df["actual_delivery_days"] = delivery_days(df["order_delivered_customer_date"], df["order_purchase_timestamp"])
    ok = (df["actual_delivery_days"] > config.MIN_DAYS) & (df["actual_delivery_days"] <= config.MAX_DAYS)
    rep.n_dropped_target_out_of_range = int((~ok).sum())
    df = df[ok]
    has_items = df["order_id"].isin(items["order_id"])
    rep.n_dropped_no_items = int((~has_items).sum())
    df = df[has_items].copy()
    events = df.copy()

    month = df["order_purchase_timestamp"].dt.to_period("M")
    counts = month.value_counts().sort_index()
    rep.orders_per_month = {str(k): int(v) for k, v in counts.items()}
    start, end = _longest_dense_month_run(counts, config.MIN_ORDERS_PER_MONTH)
    keep = (month >= start) & (month <= end)
    rep.kept_month_range = (str(start), str(end))
    rep.n_dropped_sparse_months = int((~keep).sum())
    df = df[keep]

    # Delivered-only filtering hides orders still in transit when the snapshot was
    # taken, which biases the last weeks toward fast deliveries. Drop purchases made
    # later than (last observed delivery - p99 delivery time), and any trailing weeks
    # whose delivered share drops more than 2pp below the typical weekly share.
    last_delivery = orders["order_delivered_customer_date"].max()
    p99 = df["actual_delivery_days"].quantile(0.99)
    cutoff = last_delivery - pd.Timedelta(days=float(p99))
    all_orders = orders[orders["order_purchase_timestamp"] <= cutoff].copy()
    week = all_orders["order_purchase_timestamp"].dt.to_period("W")
    share = all_orders.assign(d=all_orders["order_status"].eq("delivered")).groupby(week)["d"].agg(["mean", "size"])
    share = share[share["size"] >= 20]
    typical = share["mean"].median()
    rep.weekly_delivered_share_tail = {str(k): round(float(v), 4) for k, v in share["mean"].tail(12).items()}
    for wk, row in share[::-1].iterrows():
        if row["mean"] >= typical - 0.02:
            break
        cutoff = min(cutoff, wk.start_time)
    rep.censoring_cutoff = str(cutoff)
    censored = df["order_purchase_timestamp"] >= cutoff
    rep.n_dropped_censoring = int(censored.sum())
    df = df[~censored]

    rep.n_final = len(df)
    return df.sort_values("order_purchase_timestamp").reset_index(drop=True), events, rep


def chronological_split(
    df: pd.DataFrame, ts_col: str = "order_purchase_timestamp", fractions: tuple[float, float, float] = config.SPLIT_FRACTIONS
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by timestamp thresholds so that max(train) < min(val) < min(test) strictly.

    Thresholds are timestamps (not row positions), so rows that share a timestamp
    always land in the same split.
    """
    ts = df[ts_col]
    t1 = ts.quantile(fractions[0])
    t2 = ts.quantile(fractions[0] + fractions[1])
    train = df[ts < t1]
    val = df[(ts >= t1) & (ts < t2)]
    test = df[ts >= t2]
    return train.copy(), val.copy(), test.copy()


def save_report(rep: CleaningReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rep.__dict__, indent=2, default=str))


def assign_split(df: pd.DataFrame) -> pd.Series:
    """Label each row train/val/test using `chronological_split`."""
    train, val, test = chronological_split(df)
    out = pd.Series(np.empty(len(df), dtype=object), index=df.index)
    out[train.index], out[val.index], out[test.index] = "train", "val", "test"
    return out
