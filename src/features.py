"""Checkout-time feature engineering.

Run as `python -m src.features` to clean the raw tables, build one feature row per
order and save `data/processed/features.parquet` plus the metadata needed for serving.
"""

from __future__ import annotations

import argparse
import json
import logging
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import holidays
import joblib
import numpy as np
import pandas as pd

from src import config
from src.data_loader import (
    assign_split,
    chronological_split,
    clean_orders,
    delivery_days,
    load_raw,
)

log = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0088

# State capitals (lat, lng) for the 26 states plus the Federal District.
STATE_CAPITALS: dict[str, tuple[float, float]] = {
    "AC": (-9.9747, -67.8243),   # Rio Branco
    "AL": (-9.6658, -35.7353),   # Maceió
    "AP": (0.0349, -51.0694),    # Macapá
    "AM": (-3.1190, -60.0217),   # Manaus
    "BA": (-12.9714, -38.5014),  # Salvador
    "CE": (-3.7319, -38.5267),   # Fortaleza
    "DF": (-15.7939, -47.8828),  # Brasília
    "ES": (-20.3155, -40.3128),  # Vitória
    "GO": (-16.6869, -49.2648),  # Goiânia
    "MA": (-2.5307, -44.3068),   # São Luís
    "MT": (-15.6014, -56.0979),  # Cuiabá
    "MS": (-20.4697, -54.6201),  # Campo Grande
    "MG": (-19.9167, -43.9345),  # Belo Horizonte
    "PA": (-1.4558, -48.4902),   # Belém
    "PB": (-7.1195, -34.8450),   # João Pessoa
    "PR": (-25.4284, -49.2733),  # Curitiba
    "PE": (-8.0476, -34.8770),   # Recife
    "PI": (-5.0920, -42.8038),   # Teresina
    "RJ": (-22.9068, -43.1729),  # Rio de Janeiro
    "RN": (-5.7945, -35.2110),   # Natal
    "RS": (-30.0346, -51.2177),  # Porto Alegre
    "RO": (-8.7612, -63.9004),   # Porto Velho
    "RR": (2.8235, -60.6758),    # Boa Vista
    "SC": (-27.5954, -48.5480),  # Florianópolis
    "SP": (-23.5505, -46.6333),  # São Paulo
    "SE": (-10.9472, -37.0731),  # Aracaju
    "TO": (-10.2491, -48.3243),  # Palmas
}

CATEGORICAL_FEATURES = ["corridor", "seller_state", "customer_state", "product_category"]

NUMERIC_FEATURES = [
    # geospatial
    "haversine_distance_km",
    "manhattan_distance_km",
    "max_distance_km",
    "mean_distance_km",
    "is_same_city",
    "is_same_state",
    "seller_dist_to_capital_km",
    "customer_dist_to_capital_km",
    "seller_lat",
    "seller_lng",
    "customer_lat",
    "customer_lng",
    "geo_imputed",
    # physical / order
    "total_weight_kg",
    "total_vol_weight_kg",
    "n_items",
    "n_sellers",
    "freight_sum",
    "price_sum",
    "freight_to_price_ratio",
    "dims_missing",
    # leak-free history
    "seller_hist_delivery_days",
    "seller_hist_dispatch_days",
    "seller_hist_n",
    "route_hist_delivery_days",
    "route_hist_dispatch_days",
    "route_hist_n",
    "seller_orders_30d",
    "recent_delivery_days_14d",
    # calendar
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "is_br_holiday",
    "is_black_friday",
    "days_to_next_holiday",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
# The late-risk classifier also sees Olist's promised lead time (known at checkout) and
# lateness history, which follows the same availability rule (known once delivered).
CLASSIFIER_EXTRA = [
    "olist_estimated_days",
    "est_minus_route_hist_days",
    "est_minus_seller_hist_days",
    "seller_hist_late_rate",
    "route_hist_late_rate",
    "recent_late_rate_14d",
]
CLASSIFIER_FEATURES = FEATURES + CLASSIFIER_EXTRA

HUMAN_NAMES = {
    "haversine_distance_km": "Seller-customer distance",
    "manhattan_distance_km": "Seller-customer grid distance",
    "max_distance_km": "Farthest seller distance",
    "mean_distance_km": "Mean seller distance",
    "is_same_city": "Same city",
    "is_same_state": "Same state",
    "seller_dist_to_capital_km": "Seller distance to state capital",
    "customer_dist_to_capital_km": "Customer distance to state capital",
    "seller_lat": "Seller latitude",
    "seller_lng": "Seller longitude",
    "customer_lat": "Customer latitude",
    "customer_lng": "Customer longitude",
    "geo_imputed": "Approximate location",
    "total_weight_kg": "Package weight",
    "total_vol_weight_kg": "Volumetric weight",
    "n_items": "Number of items",
    "n_sellers": "Number of sellers",
    "freight_sum": "Freight value",
    "price_sum": "Order value",
    "freight_to_price_ratio": "Freight-to-price ratio",
    "dims_missing": "Missing product dimensions",
    "seller_hist_delivery_days": "Seller's past delivery time",
    "seller_hist_dispatch_days": "Seller's past dispatch time",
    "seller_hist_n": "Seller's delivered-order history size",
    "route_hist_delivery_days": "Route's past delivery time",
    "route_hist_dispatch_days": "Route's past dispatch time",
    "route_hist_n": "Route history size",
    "seller_orders_30d": "Seller volume, last 30 days",
    "recent_delivery_days_14d": "Platform-wide delivery time, last 14 days",
    "est_minus_route_hist_days": "Promise slack vs route history",
    "est_minus_seller_hist_days": "Promise slack vs seller history",
    "seller_hist_late_rate": "Seller's past late rate",
    "route_hist_late_rate": "Route's past late rate",
    "recent_late_rate_14d": "Platform-wide late rate, last 14 days",
    "hour_sin": "Hour of purchase",
    "hour_cos": "Hour of purchase",
    "dow_sin": "Day of week",
    "dow_cos": "Day of week",
    "doy_sin": "Time of year",
    "doy_cos": "Time of year",
    "is_weekend": "Weekend purchase",
    "is_br_holiday": "Public holiday",
    "is_black_friday": "Black Friday",
    "days_to_next_holiday": "Days to next holiday",
    "corridor": "Shipping corridor (state to state)",
    "seller_state": "Seller state",
    "customer_state": "Customer state",
    "product_category": "Product category",
    "olist_estimated_days": "Olist promised lead time",
}


# --------------------------------------------------------------------------- geo


def normalize_text(s: pd.Series) -> pd.Series:
    """Lowercase and strip accents so 'São Paulo' == 'sao paulo'."""

    def _one(x: object) -> str:
        if not isinstance(x, str):
            return ""
        x = unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode("ascii")
        return " ".join(x.lower().strip().split())

    return s.map(_one)


def haversine_km(lat1: np.ndarray, lng1: np.ndarray, lat2: np.ndarray, lng2: np.ndarray) -> np.ndarray:
    lat1, lng1, lat2, lng2 = (np.radians(np.asarray(a, dtype=float)) for a in (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def manhattan_km(lat1: np.ndarray, lng1: np.ndarray, lat2: np.ndarray, lng2: np.ndarray) -> np.ndarray:
    """North-south leg plus east-west leg, each measured with haversine."""
    return haversine_km(lat1, lng1, lat2, lng1) + haversine_km(lat2, lng1, lat2, lng2)


def dist_to_capital(lat: np.ndarray, lng: np.ndarray, states: pd.Series) -> np.ndarray:
    cap = states.map(STATE_CAPITALS)
    cap_lat = cap.map(lambda c: c[0] if isinstance(c, tuple) else np.nan).to_numpy(dtype=float)
    cap_lng = cap.map(lambda c: c[1] if isinstance(c, tuple) else np.nan).to_numpy(dtype=float)
    return haversine_km(lat, lng, cap_lat, cap_lng)


@dataclass
class GeoLookup:
    """Zip-prefix -> coordinates, with a state-median fallback for unknown prefixes."""

    prefix_lat: dict[int, float] = field(default_factory=dict)
    prefix_lng: dict[int, float] = field(default_factory=dict)
    prefix_city: dict[int, str] = field(default_factory=dict)
    prefix_state: dict[int, str] = field(default_factory=dict)
    state_lat: dict[str, float] = field(default_factory=dict)
    state_lng: dict[str, float] = field(default_factory=dict)
    known_prefixes: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    known_states: np.ndarray = field(default_factory=lambda: np.array([], dtype=object))

    @classmethod
    def build(cls, geolocation: pd.DataFrame, customers: pd.DataFrame, sellers: pd.DataFrame) -> "GeoLookup":
        g = geolocation.rename(
            columns={
                "geolocation_zip_code_prefix": "prefix",
                "geolocation_lat": "lat",
                "geolocation_lng": "lng",
                "geolocation_city": "city",
                "geolocation_state": "state",
            }
        )
        # Drop points outside Brazil's bounding box.
        g = g[g["lat"].between(-34, 6) & g["lng"].between(-74, -34)].copy()
        g["prefix"] = g["prefix"].astype(int)
        g["city"] = normalize_text(g["city"])
        coords = g.groupby("prefix")[["lat", "lng"]].median()
        state_mode = g.groupby(["prefix", "state"]).size().reset_index(name="n").sort_values("n").drop_duplicates("prefix", keep="last")
        city_mode = g.groupby(["prefix", "city"]).size().reset_index(name="n").sort_values("n").drop_duplicates("prefix", keep="last")
        state_of = state_mode.set_index("prefix")["state"]
        per_state = coords.join(state_of).groupby("state")[["lat", "lng"]].median()

        # Prefix -> state for every prefix we have ever seen (geo + customers + sellers),
        # used to guess the state of an unseen prefix from its numeric neighbour.
        seen = pd.concat(
            [
                state_of.rename("state").reset_index(),
                customers.rename(columns={"customer_zip_code_prefix": "prefix", "customer_state": "state"})[["prefix", "state"]],
                sellers.rename(columns={"seller_zip_code_prefix": "prefix", "seller_state": "state"})[["prefix", "state"]],
            ]
        ).drop_duplicates("prefix").sort_values("prefix")
        return cls(
            prefix_lat=coords["lat"].to_dict(),
            prefix_lng=coords["lng"].to_dict(),
            prefix_city=city_mode.set_index("prefix")["city"].to_dict(),
            prefix_state=state_of.to_dict(),
            state_lat=per_state["lat"].to_dict(),
            state_lng=per_state["lng"].to_dict(),
            known_prefixes=seen["prefix"].to_numpy(dtype=int),
            known_states=seen["state"].to_numpy(dtype=object),
        )

    def guess_state(self, prefix: int) -> str:
        """State of the numerically nearest known prefix (CEP ranges are contiguous per state)."""
        i = int(np.searchsorted(self.known_prefixes, prefix))
        cands = [j for j in (i - 1, i) if 0 <= j < len(self.known_prefixes)]
        j = min(cands, key=lambda k: abs(int(self.known_prefixes[k]) - prefix))
        return str(self.known_states[j])

    def coords(self, prefixes: pd.Series, states: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return lat, lng and an imputed flag for each (prefix, state) pair."""
        lat = prefixes.map(self.prefix_lat)
        lng = prefixes.map(self.prefix_lng)
        imputed = lat.isna().to_numpy()
        lat = lat.fillna(states.map(self.state_lat))
        lng = lng.fillna(states.map(self.state_lng))
        return lat.to_numpy(dtype=float), lng.to_numpy(dtype=float), imputed.astype(int)


# ----------------------------------------------------------------------- history


def _to_seconds(ts: pd.Series) -> np.ndarray:
    return (pd.to_datetime(ts).astype("datetime64[ns]").astype("int64") // 10**9).to_numpy()


_KEY_SCALE = np.int64(10**10)  # larger than any epoch-seconds value we will see


def known_stats(
    q_keys: np.ndarray, q_times: np.ndarray, e_keys: np.ndarray, e_times: np.ndarray, e_vals: np.ndarray, inclusive: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Count and sum of event values per key with known_time <= query time (vectorised).

    Each event is placed on a single sorted axis `key * 1e10 + known_time_seconds`.
    For a query (key, t), events of that key known by t form a contiguous block
    that we find with two binary searches, and cumulative sums give its total.
    `inclusive=False` uses `< t` instead of `<= t`.
    """
    e_comp = e_keys.astype(np.int64) * _KEY_SCALE + e_times.astype(np.int64)
    order = np.argsort(e_comp, kind="stable")
    e_comp = e_comp[order]
    csum = np.concatenate([[0.0], np.cumsum(e_vals[order].astype(float))])
    q_keys = q_keys.astype(np.int64)
    hi = np.searchsorted(e_comp, q_keys * _KEY_SCALE + q_times.astype(np.int64), side="right" if inclusive else "left")
    lo = np.searchsorted(e_comp, q_keys * _KEY_SCALE, side="left")
    n = (hi - lo).astype(float)
    return n, csum[hi] - csum[lo]


def smoothed_history(
    q_keys: np.ndarray, q_times: np.ndarray, e_keys: np.ndarray, e_times: np.ndarray, e_vals: np.ndarray, k: float = config.SMOOTHING_K
) -> tuple[np.ndarray, np.ndarray]:
    """Bayesian-smoothed group mean using only events known at query time.

    Returns (smoothed mean, n known). The prior is the global mean known at the same
    time, under the same availability rule.
    """
    n, s = known_stats(q_keys, q_times, e_keys, e_times, e_vals)
    gn, gs = known_stats(np.zeros_like(q_keys), q_times, np.zeros_like(e_keys), e_times, e_vals)
    with np.errstate(invalid="ignore", divide="ignore"):
        prior = np.where(gn > 0, gs / gn, np.nan)
        smooth = (s + k * prior) / (n + k)
    return smooth, n


def _encode_keys(*series: pd.Series) -> list[np.ndarray]:
    """Factorize several key columns with one shared vocabulary (codes start at 1)."""
    codes, _ = pd.factorize(pd.concat(series, ignore_index=True), use_na_sentinel=True)
    out, start = [], 0
    for s in series:
        out.append(codes[start : start + len(s)] + 1)
        start += len(s)
    return out


def history_block(rows: pd.DataFrame, group: str, prefix: str, delivery_events: pd.DataFrame, dispatch_events: pd.DataFrame) -> pd.DataFrame:
    """Leak-free smoothed delivery/dispatch history for one grouping key.

    rows: order_purchase_timestamp and the `group` column.
    *_events: `group`, known_at (when the value became observable) and value (days).
    Delivery events use known_at = delivered_customer_date and dispatch events use
    known_at = delivered_carrier_date, so an order bought before t that arrives
    after t is not counted.
    """
    t = _to_seconds(rows["order_purchase_timestamp"])
    out = pd.DataFrame(index=rows.index)
    for events, name in ((delivery_events, "delivery_days"), (dispatch_events, "dispatch_days")):
        qk, ek = _encode_keys(rows[group], events[group])
        smooth, n = smoothed_history(qk, t, ek, _to_seconds(events["known_at"]), events["value"].to_numpy())
        out[f"{prefix}_hist_{name}"] = smooth
        if name == "delivery_days":
            out[f"{prefix}_hist_n"] = n
    if "late" in delivery_events:
        qk, ek = _encode_keys(rows[group], delivery_events[group])
        out[f"{prefix}_hist_late_rate"], _ = smoothed_history(qk, t, ek, _to_seconds(delivery_events["known_at"]), delivery_events["late"].to_numpy())
    return out


def recent_global(rows: pd.DataFrame, delivery_events: pd.DataFrame, days: int = 14) -> pd.DataFrame:
    """Mean delivery days and late rate over deliveries that became known in (t - days, t]."""
    t = _to_seconds(rows["order_purchase_timestamp"])
    et = _to_seconds(delivery_events["known_at"])
    zq, ze = np.zeros(len(t), dtype=np.int64), np.zeros(len(et), dtype=np.int64)
    out = pd.DataFrame(index=rows.index)
    for col, name in (("value", "recent_delivery_days_14d"), ("late", "recent_late_rate_14d")):
        vals = delivery_events[col].to_numpy(dtype=float)
        n1, s1 = known_stats(zq, t, ze, et, vals)
        n0, s0 = known_stats(zq, t - days * 86400, ze, et, vals)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[name] = np.where(n1 - n0 > 0, (s1 - s0) / (n1 - n0), np.nan)
    return out


def add_classifier_features(df: pd.DataFrame) -> pd.DataFrame:
    """Promise-slack features: Olist's promised days minus historical delivery times."""
    df["est_minus_route_hist_days"] = df["olist_estimated_days"] - df["route_hist_delivery_days"]
    df["est_minus_seller_hist_days"] = df["olist_estimated_days"] - df["seller_hist_delivery_days"]
    return df


def seller_volume_30d(rows: pd.DataFrame, volume_events: pd.DataFrame) -> np.ndarray:
    """Orders per seller purchased in [t - 30d, t).

    Purchases are visible at checkout, so purchase time is the known time here.
    The order itself and simultaneous orders are excluded.
    """
    t = _to_seconds(rows["order_purchase_timestamp"])
    qk, ek = _encode_keys(rows["seller_id"], volume_events["seller_id"])
    et = _to_seconds(volume_events["order_purchase_timestamp"])
    ones = np.ones(len(et))
    n_now, _ = known_stats(qk, t, ek, et, ones, inclusive=False)
    n_before, _ = known_stats(qk, t - 30 * 86400, ek, et, ones, inclusive=False)
    return n_now - n_before


@dataclass
class HistorySnapshot:
    """History statistics frozen at a cutoff time, used at serving time."""

    cutoff: pd.Timestamp
    k: float
    global_delivery_mean: float
    global_dispatch_mean: float
    global_late_mean: float
    recent: dict[str, float]
    seller: dict[str, dict[str, float]]
    route: dict[str, dict[str, float]]

    def lookup(self, seller_id: str | None, corridor: str) -> dict[str, float]:
        def _smooth(stats: dict[str, float] | None, name: str, prior: float) -> tuple[float, float]:
            n = stats.get(f"n_{name}", 0.0) if stats else 0.0
            s = stats.get(f"sum_{name}", 0.0) if stats else 0.0
            return (s + self.k * prior) / (n + self.k), n

        sel = self.seller.get(seller_id) if seller_id else None
        rte = self.route.get(corridor)
        out: dict[str, float] = {}
        for prefix, stats in (("seller", sel), ("route", rte)):
            out[f"{prefix}_hist_delivery_days"], out[f"{prefix}_hist_n"] = _smooth(stats, "delivery", self.global_delivery_mean)
            out[f"{prefix}_hist_dispatch_days"], _ = _smooth(stats, "dispatch", self.global_dispatch_mean)
            out[f"{prefix}_hist_late_rate"], _ = _smooth(stats, "late", self.global_late_mean)
        out.update(self.recent)
        out["seller_orders_30d"] = float(sel.get("orders_30d", 0.0)) if sel else 0.0
        return out


def _snapshot_stats(cutoff: pd.Timestamp, group: str, delivery: pd.DataFrame, dispatch: pd.DataFrame) -> pd.DataFrame:
    d = delivery[delivery["known_at"] <= cutoff]
    p = dispatch[dispatch["known_at"] <= cutoff]
    return pd.concat(
        [
            d.groupby(group)["value"].agg(n_delivery="size", sum_delivery="sum"),
            d.groupby(group)["late"].agg(n_late="size", sum_late="sum"),
            p.groupby(group)["value"].agg(n_dispatch="size", sum_dispatch="sum"),
        ],
        axis=1,
    ).fillna(0.0)


def build_history_snapshot(cutoff: pd.Timestamp, ev: "HistoryEvents") -> HistorySnapshot:
    """Aggregate every event known at `cutoff` (same availability rule as training)."""
    seller = _snapshot_stats(cutoff, "seller_id", ev.delivery_seller, ev.dispatch_seller)
    v = ev.volume
    recent = v[(v["order_purchase_timestamp"] < cutoff) & (v["order_purchase_timestamp"] >= cutoff - pd.Timedelta(days=30))]
    seller = seller.join(recent.groupby("seller_id").size().rename("orders_30d"), how="outer").fillna(0.0)
    route = _snapshot_stats(cutoff, "corridor", ev.delivery_route, ev.dispatch_route)

    def _to_dict(stats: pd.DataFrame) -> dict[str, dict[str, float]]:
        return {str(k): {c: float(x) for c, x in row.items()} for k, row in stats.iterrows()}

    return HistorySnapshot(
        cutoff=cutoff,
        k=config.SMOOTHING_K,
        global_delivery_mean=float(ev.delivery_route.loc[ev.delivery_route["known_at"] <= cutoff, "value"].mean()),
        global_dispatch_mean=float(ev.dispatch_route.loc[ev.dispatch_route["known_at"] <= cutoff, "value"].mean()),
        global_late_mean=float(ev.delivery_route.loc[ev.delivery_route["known_at"] <= cutoff, "late"].mean()),
        recent={k: float(v) for k, v in recent_global(pd.DataFrame({"order_purchase_timestamp": [cutoff]}), ev.delivery_route).iloc[0].items()},
        seller=_to_dict(seller),
        route=_to_dict(route),
    )


@dataclass
class HistoryEvents:
    """Event pools for the history features; one row per observable past value."""

    delivery_seller: pd.DataFrame  # seller_id, known_at, value (one row per order-seller pair)
    dispatch_seller: pd.DataFrame
    delivery_route: pd.DataFrame  # corridor, known_at, value (one row per order)
    dispatch_route: pd.DataFrame
    volume: pd.DataFrame  # seller_id, order_purchase_timestamp


def add_history_features(rows: pd.DataFrame, ev: HistoryEvents) -> pd.DataFrame:
    """Append seller and route history plus seller 30-day volume to `rows`."""
    out = rows.copy()
    out = out.join(history_block(rows, "seller_id", "seller", ev.delivery_seller, ev.dispatch_seller))
    out = out.join(history_block(rows, "corridor", "route", ev.delivery_route, ev.dispatch_route))
    out["seller_orders_30d"] = seller_volume_30d(rows, ev.volume)
    out = out.join(recent_global(rows, ev.delivery_route))
    return out


# ---------------------------------------------------------------------- calendar


def black_friday(year: int) -> pd.Timestamp:
    """Day after the fourth Thursday of November."""
    nov1 = pd.Timestamp(year=year, month=11, day=1)
    first_thu = nov1 + pd.Timedelta(days=(3 - nov1.weekday()) % 7)
    return first_thu + pd.Timedelta(days=22)


def calendar_features(ts: pd.Series) -> pd.DataFrame:
    ts = pd.to_datetime(ts)
    years = range(int(ts.dt.year.min()), int(ts.dt.year.max()) + 2)
    hol = np.array(sorted(pd.Timestamp(d) for d in holidays.BR(years=years).keys()), dtype="datetime64[ns]")
    bf = {black_friday(y).normalize() for y in years}
    day = ts.dt.normalize()
    hour = ts.dt.hour + ts.dt.minute / 60.0
    dow = ts.dt.day_of_week
    doy = ts.dt.day_of_year
    nxt = np.searchsorted(hol, day.to_numpy(dtype="datetime64[ns]"), side="left")
    nxt = np.clip(nxt, 0, len(hol) - 1)
    days_to = (hol[nxt] - day.to_numpy(dtype="datetime64[ns]")).astype("timedelta64[D]").astype(float)
    return pd.DataFrame(
        {
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "dow_sin": np.sin(2 * np.pi * dow / 7),
            "dow_cos": np.cos(2 * np.pi * dow / 7),
            "doy_sin": np.sin(2 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2 * np.pi * doy / 365.25),
            "is_weekend": (dow >= 5).astype(int),
            "is_br_holiday": day.isin(pd.DatetimeIndex(hol)).astype(int),
            "is_black_friday": day.isin(list(bf)).astype(int),
            "days_to_next_holiday": days_to,
        },
        index=ts.index,
    )


# ----------------------------------------------------------------- order table


def build_order_table(tables: dict[str, pd.DataFrame], geo: GeoLookup) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per order with checkout-time physical, order and geo features.

    Returns (order table, order-seller pairs). Every order that has items is included,
    whatever its status, because non-delivered orders still feed the dispatch and
    volume history.
    """
    orders, items, products = tables["orders"], tables["items"], tables["products"].copy()
    sellers, customers = tables["sellers"], tables["customers"]

    dims = ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]
    products["dims_missing"] = products[dims].isna().any(axis=1).astype(int)
    products["product_category_name"] = products["product_category_name"].fillna("unknown")
    for c in dims:
        # Impute from the product catalogue (no target information involved).
        products[c] = products[c].fillna(products.groupby("product_category_name")[c].transform("median")).fillna(products[c].median())

    it = items.merge(products[["product_id", "product_category_name", "dims_missing", *dims]], on="product_id", how="left")
    it = it.merge(sellers, on="seller_id", how="left")
    it["dims_missing"] = it["dims_missing"].fillna(1)
    for c in dims:
        it[c] = it[c].fillna(products[c].median())
    it["product_category_name"] = it["product_category_name"].fillna("unknown")
    it["vol_weight_kg"] = it["product_length_cm"] * it["product_height_cm"] * it["product_width_cm"] / 6000.0
    it["weight_kg"] = it["product_weight_g"] / 1000.0

    # Primary seller = seller of the highest-priced item (ties -> lowest item id).
    prim = it.sort_values(["order_id", "price", "order_item_id"], ascending=[True, False, True]).drop_duplicates("order_id")
    agg = it.groupby("order_id").agg(
        n_items=("order_item_id", "size"),
        n_sellers=("seller_id", "nunique"),
        price_sum=("price", "sum"),
        freight_sum=("freight_value", "sum"),
        total_weight_kg=("weight_kg", "sum"),
        total_vol_weight_kg=("vol_weight_kg", "sum"),
        dims_missing=("dims_missing", "max"),
    )
    prim = prim.set_index("order_id")[["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state", "product_category_name"]]
    df = orders.merge(agg, left_on="order_id", right_index=True).merge(prim, left_on="order_id", right_index=True)
    df = df.merge(customers[["customer_id", "customer_zip_code_prefix", "customer_city", "customer_state"]], on="customer_id", how="left")
    df["freight_to_price_ratio"] = df["freight_sum"] / df["price_sum"].clip(lower=0.01)
    df = df.rename(columns={"product_category_name": "product_category_raw"})

    df["seller_lat"], df["seller_lng"], s_imp = geo.coords(df["seller_zip_code_prefix"], df["seller_state"])
    df["customer_lat"], df["customer_lng"], c_imp = geo.coords(df["customer_zip_code_prefix"], df["customer_state"])
    df["geo_imputed"] = np.maximum(s_imp, c_imp)
    df = add_geo_features(df)

    # Distance for every (order, seller) pair, then max/mean across the order's sellers.
    pairs = it[["order_id", "seller_id", "seller_zip_code_prefix", "seller_state"]].drop_duplicates(["order_id", "seller_id"])
    pairs = pairs.merge(df[["order_id", "customer_lat", "customer_lng", "corridor", "order_purchase_timestamp"]], on="order_id")
    plat, plng, _ = geo.coords(pairs["seller_zip_code_prefix"], pairs["seller_state"])
    pairs["dist"] = haversine_km(plat, plng, pairs["customer_lat"], pairs["customer_lng"])
    dist = pairs.groupby("order_id")["dist"].agg(max_distance_km="max", mean_distance_km="mean")
    df = df.merge(dist, left_on="order_id", right_index=True, how="left")
    return df, pairs[["order_id", "seller_id", "order_purchase_timestamp"]]


def add_geo_features(df: pd.DataFrame) -> pd.DataFrame:
    """Distance/same-city/corridor features from seller and customer coordinates."""
    df["haversine_distance_km"] = haversine_km(df["seller_lat"], df["seller_lng"], df["customer_lat"], df["customer_lng"])
    df["manhattan_distance_km"] = manhattan_km(df["seller_lat"], df["seller_lng"], df["customer_lat"], df["customer_lng"])
    df["is_same_city"] = (normalize_text(df["seller_city"]) == normalize_text(df["customer_city"])).astype(int)
    df["is_same_state"] = (df["seller_state"] == df["customer_state"]).astype(int)
    df["corridor"] = df["seller_state"].astype(str) + ">" + df["customer_state"].astype(str)
    df["seller_dist_to_capital_km"] = dist_to_capital(df["seller_lat"], df["seller_lng"], df["seller_state"])
    df["customer_dist_to_capital_km"] = dist_to_capital(df["customer_lat"], df["customer_lng"], df["customer_state"])
    return df


def collapse_categories(raw: pd.Series, keep: list[str]) -> pd.Series:
    return raw.where(raw.isin(keep), "other")


# ------------------------------------------------------------------------ build


@dataclass
class FeatureMeta:
    """Everything serving needs to rebuild a feature row exactly like training did."""

    features: list[str]
    categorical: list[str]
    classifier_features: list[str]
    category_levels: dict[str, list[str]]
    top_categories: list[str]
    geo: GeoLookup
    history: HistorySnapshot
    train_end: pd.Timestamp


def to_model_frame(df: pd.DataFrame, meta: FeatureMeta, cols: list[str] | None = None) -> pd.DataFrame:
    """Select feature columns and give categoricals the fixed training levels."""
    X = df[cols or meta.features].copy()
    for c in meta.categorical:
        X[c] = pd.Categorical(X[c].astype(str), categories=meta.category_levels[c])
    return X


def build_features(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, FeatureMeta, dict]:
    clean, events, report = clean_orders(tables["orders"], tables["items"])
    geo = GeoLookup.build(tables["geolocation"], tables["customers"], tables["sellers"])
    order_table, pairs = build_order_table(tables, geo)

    # Event pools for history features (each value becomes visible at its own known time).
    ev = events.assign(late=(events["order_delivered_customer_date"] > events["order_estimated_delivery_date"]).astype(float))
    ev = ev[["order_id", "order_delivered_customer_date", "actual_delivery_days", "late"]].merge(order_table[["order_id", "corridor"]], on="order_id")
    ev = ev.rename(columns={"order_delivered_customer_date": "known_at", "actual_delivery_days": "value"})
    disp = order_table[order_table["order_delivered_carrier_date"].notna()].copy()
    disp["value"] = delivery_days(disp["order_delivered_carrier_date"], disp["order_purchase_timestamp"])
    disp = disp[disp["value"] >= 0].rename(columns={"order_delivered_carrier_date": "known_at"})[["order_id", "corridor", "known_at", "value"]]
    hist_events = HistoryEvents(
        delivery_seller=pairs[["order_id", "seller_id"]].merge(ev, on="order_id"),
        dispatch_seller=pairs[["order_id", "seller_id"]].merge(disp, on="order_id"),
        delivery_route=ev,
        dispatch_route=disp,
        volume=pairs[["seller_id", "order_purchase_timestamp"]],
    )

    keep_cols = ["order_id", "order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date", "actual_delivery_days"]
    drop_cols = [c for c in order_table.columns if c.startswith("order_") and c != "order_id"] + ["customer_id"]
    df = clean[keep_cols].merge(order_table.drop(columns=drop_cols), on="order_id")
    df = df.sort_values("order_purchase_timestamp").reset_index(drop=True)
    df = add_history_features(df, hist_events)

    df = pd.concat([df, calendar_features(df["order_purchase_timestamp"])], axis=1)
    df["olist_estimated_days"] = delivery_days(df["order_estimated_delivery_date"], df["order_purchase_timestamp"])
    df = add_classifier_features(df)
    df["is_late"] = (df["order_delivered_customer_date"] > df["order_estimated_delivery_date"]).astype(int)
    df["split"] = assign_split(df)

    train = df[df["split"] == "train"]
    top = train["product_category_raw"].value_counts().head(config.TOP_N_CATEGORIES).index.tolist()
    df["product_category"] = collapse_categories(df["product_category_raw"], top)
    levels = {c: sorted(train[c].astype(str).unique().tolist() if c != "product_category" else top + ["other"]) for c in CATEGORICAL_FEATURES}

    train_end = train["order_purchase_timestamp"].max()
    snapshot = build_history_snapshot(train_end, hist_events)
    meta = FeatureMeta(
        features=FEATURES,
        categorical=CATEGORICAL_FEATURES,
        classifier_features=CLASSIFIER_FEATURES,
        category_levels=levels,
        top_categories=top,
        geo=geo,
        history=snapshot,
        train_end=train_end,
    )
    tr, va, te = chronological_split(df)
    audit = report.__dict__ | {
        "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)},
        "split_ranges": {
            name: [str(part["order_purchase_timestamp"].min()), str(part["order_purchase_timestamp"].max())] for name, part in (("train", tr), ("val", va), ("test", te))
        },
        "late_rate": {name: float(part["is_late"].mean()) for name, part in (("train", tr), ("val", va), ("test", te))},
        "geo_imputed_share": float(df["geo_imputed"].mean()),
    }
    return df, meta, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tables = load_raw()
    df, meta, audit = build_features(tables)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.PROCESSED_DIR / "features.parquet", index=False)
    joblib.dump(meta, config.MODELS_DIR / "feature_meta.joblib")
    (config.REPORTS_DIR).mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "data_audit.json").write_text(json.dumps(audit, indent=2, default=str))
    log.info("Cleaning: %s", {k: v for k, v in audit.items() if k not in ("orders_per_month", "weekly_delivered_share_tail")})
    log.info("Orders per month (delivered, pre-trim): %s", audit["orders_per_month"])
    log.info("Saved %d feature rows to %s", len(df), config.PROCESSED_DIR / "features.parquet")


if __name__ == "__main__":
    # Re-import under the package name so pickled dataclasses reference
    # `src.features.*` instead of `__main__.*` and can be loaded elsewhere.
    from src.features import main as _main

    _main()
