"""Generate a small synthetic dataset with the Olist schema (demo mode / CI only).

Delivery time grows with distance, varies by seller and has a seasonal bump.
Results on this data say nothing about real Olist performance.

Usage: python scripts/make_synthetic_olist.py [--out data/raw] [--orders 20000] [--force]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import STATE_CAPITALS, haversine_km  # noqa: E402

# (state, first zip prefix, last zip prefix, share of customers)
STATES = [
    ("SP", 1000, 19999, 0.42),
    ("RJ", 20000, 28999, 0.13),
    ("ES", 29000, 29999, 0.02),
    ("MG", 30000, 39999, 0.12),
    ("BA", 40000, 48999, 0.04),
    ("PE", 50000, 56999, 0.02),
    ("CE", 60000, 63999, 0.02),
    ("PA", 66000, 68899, 0.01),
    ("DF", 70000, 72799, 0.02),
    ("GO", 72800, 76799, 0.02),
    ("MT", 78000, 78899, 0.01),
    ("MS", 79000, 79999, 0.01),
    ("PR", 80000, 87999, 0.06),
    ("SC", 88000, 89999, 0.04),
    ("RS", 90000, 99999, 0.06),
]
CATEGORIES = [
    "cama_mesa_banho", "beleza_saude", "esporte_lazer", "moveis_decoracao", "informatica_acessorios",
    "utilidades_domesticas", "relogios_presentes", "telefonia", "ferramentas_jardim", "automotivo",
    "brinquedos", "cool_stuff", "perfumaria", "bebes", "eletronicos", "papelaria", "fashion_bolsas_e_acessorios",
    "pet_shop", "moveis_escritorio", "consoles_games", "malas_acessorios", "construcao_ferramentas_construcao",
    "eletrodomesticos", "instrumentos_musicais", "livros_interesse_geral",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "raw")
    ap.add_argument("--orders", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="overwrite real Olist files if present")
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "olist_orders_dataset.csv").exists() and not (out / "SYNTHETIC").exists() and not args.force:
        sys.exit(f"{out} already holds real Olist data; refusing to overwrite (use --force).")
    rng = np.random.default_rng(args.seed)
    n = args.orders

    # Zip prefixes, each with a city and jittered coordinates around its state capital.
    zips = []
    for st, lo, hi, _ in STATES:
        lat0, lng0 = STATE_CAPITALS[st]
        for i, p in enumerate(np.sort(rng.choice(np.arange(lo, hi + 1), size=60, replace=False))):
            zips.append((int(p), st, f"cidade {st.lower()} {i % 6}", lat0 + rng.normal(0, 0.8), lng0 + rng.normal(0, 0.8)))
    zdf = pd.DataFrame(zips, columns=["prefix", "state", "city", "lat", "lng"])
    # Hold back ~3% of prefixes from geolocation to exercise the state-level fallback.
    in_geo = rng.random(len(zdf)) > 0.03
    geo = zdf[in_geo].loc[lambda d: d.index.repeat(5)].reset_index(drop=True)
    geo = pd.DataFrame(
        {
            "geolocation_zip_code_prefix": geo["prefix"],
            "geolocation_lat": geo["lat"] + rng.normal(0, 0.01, len(geo)),
            "geolocation_lng": geo["lng"] + rng.normal(0, 0.01, len(geo)),
            "geolocation_city": geo["city"],
            "geolocation_state": geo["state"],
        }
    )

    state_w = np.array([s[3] for s in STATES])
    state_w /= state_w.sum()
    state_names = [s[0] for s in STATES]

    def pick_zips(k: int, weights: np.ndarray) -> pd.DataFrame:
        states = rng.choice(state_names, size=k, p=weights)
        idx = np.empty(k, dtype=int)
        for st in state_names:
            mask = states == st
            idx[mask] = rng.choice(np.flatnonzero(zdf["state"].to_numpy() == st), size=mask.sum())
        return zdf.iloc[idx].reset_index(drop=True)

    seller_w = np.where(np.array(state_names) == "SP", 4.0, 1.0) * state_w
    sz = pick_zips(300, seller_w / seller_w.sum())
    sellers = pd.DataFrame(
        {
            "seller_id": [f"s{i:05d}" for i in range(len(sz))],
            "seller_zip_code_prefix": sz["prefix"],
            "seller_city": sz["city"],
            "seller_state": sz["state"],
        }
    )
    seller_dispatch = rng.lognormal(mean=0.8, sigma=0.5, size=len(sellers))  # seller effect, days

    cz = pick_zips(n, state_w)
    customers = pd.DataFrame(
        {
            "customer_id": [f"c{i:06d}" for i in range(n)],
            "customer_unique_id": [f"u{i:06d}" for i in range(n)],
            "customer_zip_code_prefix": cz["prefix"],
            "customer_city": cz["city"],
            "customer_state": cz["state"],
        }
    )

    n_prod = 2000
    products = pd.DataFrame(
        {
            "product_id": [f"p{i:05d}" for i in range(n_prod)],
            "product_category_name": rng.choice(CATEGORIES, size=n_prod),
            "product_name_lenght": rng.integers(10, 60, n_prod),
            "product_description_lenght": rng.integers(50, 2000, n_prod),
            "product_photos_qty": rng.integers(1, 6, n_prod),
            "product_weight_g": np.round(rng.lognormal(6.5, 1.0, n_prod)),
            "product_length_cm": rng.integers(10, 80, n_prod).astype(float),
            "product_height_cm": rng.integers(2, 60, n_prod).astype(float),
            "product_width_cm": rng.integers(8, 60, n_prod).astype(float),
        }
    )
    miss = rng.random(n_prod) < 0.01
    products.loc[miss, ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]] = np.nan

    # Purchases ramp up over time, with a Black-Friday spike.
    start, end = pd.Timestamp("2017-01-01"), pd.Timestamp("2018-08-31")
    span = (end - start).total_seconds()
    u = np.sqrt(rng.random(n))  # more orders later
    purchase = start + pd.to_timedelta(u * span, unit="s")
    bf = rng.random(n) < 0.01
    purchase = pd.Series(purchase).where(~bf, pd.Timestamp("2017-11-24") + pd.to_timedelta(rng.random(n) * 86400, unit="s"))
    purchase = purchase.dt.floor("s")

    order_ids = [f"o{i:06d}" for i in range(n)]
    n_items = rng.choice([1, 1, 1, 1, 2, 3], size=n)
    seller_idx = rng.integers(0, len(sellers), size=n)
    items = []
    for i in range(n):
        for j in range(n_items[i]):
            s = seller_idx[i] if rng.random() > 0.05 else rng.integers(0, len(sellers))
            items.append((order_ids[i], j + 1, f"p{rng.integers(0, n_prod):05d}", sellers["seller_id"].iloc[s]))
    items = pd.DataFrame(items, columns=["order_id", "order_item_id", "product_id", "seller_id"])
    items["shipping_limit_date"] = ""
    items["price"] = np.round(rng.lognormal(4.3, 0.8, len(items)), 2)
    items["freight_value"] = np.round(rng.lognormal(2.8, 0.4, len(items)), 2)

    # Delivery process: dispatch (seller effect) + transit (distance + season) + noise.
    sz_full = zdf.set_index("prefix")
    s_pref = sellers["seller_zip_code_prefix"].to_numpy()[seller_idx]
    c_pref = customers["customer_zip_code_prefix"].to_numpy()
    dist = haversine_km(sz_full.loc[s_pref, "lat"], sz_full.loc[s_pref, "lng"], sz_full.loc[c_pref, "lat"], sz_full.loc[c_pref, "lng"])
    month = purchase.dt.month.to_numpy()
    season = np.where(np.isin(month, [11, 12]), 3.0, 0.0) + np.where(np.isin(month, [2, 3]), 1.5, 0.0)
    dispatch = seller_dispatch[seller_idx] * rng.gamma(2.0, 0.5, n)
    transit = 2.0 + dist / 220.0 + season + rng.gamma(2.0, 1.2, n)
    expected = seller_dispatch[seller_idx] + 2.0 + dist / 220.0 + season + 2.4
    est_days = np.ceil(1.15 * expected + 3 + rng.normal(0, 2.5, n)).clip(min=3)

    status = np.where(rng.random(n) < 0.97, "delivered", rng.choice(["shipped", "canceled"], size=n))
    carrier = purchase + pd.to_timedelta(dispatch * 86400, unit="s")
    delivered = purchase + pd.to_timedelta((dispatch + transit) * 86400, unit="s")
    orders = pd.DataFrame(
        {
            "order_id": order_ids,
            "customer_id": customers["customer_id"],
            "order_status": status,
            "order_purchase_timestamp": purchase,
            "order_approved_at": purchase + pd.to_timedelta(rng.random(n) * 3600, unit="s"),
            "order_delivered_carrier_date": carrier.where(status != "canceled"),
            "order_delivered_customer_date": delivered.where(status == "delivered"),
            "order_estimated_delivery_date": (purchase.dt.normalize() + pd.to_timedelta(est_days, unit="D")),
        }
    )
    for c in orders.columns:
        if c.startswith("order_") and c not in ("order_id", "order_status"):
            orders[c] = pd.to_datetime(orders[c]).dt.floor("s")

    orders.to_csv(out / "olist_orders_dataset.csv", index=False)
    items[["order_id", "order_item_id", "product_id", "seller_id", "shipping_limit_date", "price", "freight_value"]].to_csv(out / "olist_order_items_dataset.csv", index=False)
    products.to_csv(out / "olist_products_dataset.csv", index=False)
    sellers.to_csv(out / "olist_sellers_dataset.csv", index=False)
    customers.to_csv(out / "olist_customers_dataset.csv", index=False)
    geo.to_csv(out / "olist_geolocation_dataset.csv", index=False)
    (out / "SYNTHETIC").write_text("Synthetic Olist-schema data generated by scripts/make_synthetic_olist.py. NOT real Olist data.\n")
    print(f"Wrote synthetic dataset ({n} orders) to {out}")


if __name__ == "__main__":
    main()
