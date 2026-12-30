"""Download the public data and build the three demo tables (same output on every run):

1. `data/holiday_warehouse.csv` (+ `data/holiday_warehouse_truth.json`, hidden from the agent):
   Real UK gift-shop sales in 36 two-week periods (Jul 2010 - Dec 2011) from UCI Online Retail II
   (CC BY 4.0, https://archive.ics.uci.edu/dataset/502/online+retail+ii), including Dec 2010
   year-over-year holiday surge features and the held-out final pre-Christmas dispatch window
   (`2011-11-26` .. `2011-12-09`) where `units_sold_14d` is blank (`NaN`) in the sheet and
   actual recorded outcomes live only in `holiday_warehouse_truth.json`.
   UCI has no inventory, so `stock_on_hand` and `inbound_confirmed` are SIMULATED from trailing sales,
   and `post_period_restock_audit` is a planted leak that the preflight check has to catch.

2. `data/used_cars_market.csv`:
   804 real Kelley Blue Book retail used-car listings (Kuiper 2005, OpenML `data_id=44994`),
   100% filled (`0` missing cells, `0` timestamps) — demonstrating zero-NaN counterfactual
   fair-value auditing (`=TINSEL("Is this car overpriced?")`) vs. exact SQL lookups.

3. `data/house_listings.csv` (+ `data/house_listings_truth.json`):
   500 Ames house sales (De Cock 2011, OpenML `data_id=42165`); the price of 40 is blanked. This tab
   stands for "your own table": the backend knows nothing about it and reads it from the sheet.
"""

from __future__ import annotations

import io
import json
import urllib.request
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DATA_DIR = ROOT / "data"

UCI_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
NON_PRODUCT_CODES = {
    "POST",
    "DOT",
    "M",
    "BANK CHARGES",
    "AMAZONFEE",
    "CRUK",
    "D",
    "S",
    "PADS",
    "C2",
    "ADJUST",
    "ADJUST2",
}


def categorize_gift_item(desc: str) -> str:
    u = desc.upper()
    if any(k in u for k in ("WOODEN", "WOOD ", "DOMINO", "GAME", "PUZZLE", "TOY", "DOLL", "SKITTLES", "SPINNING")):
        return "Wooden Toys & Games"
    if any(k in u for k in ("CHRISTMAS", "XMAS", "SANTA", "REINDEER", "STAR", "ADVENT", "TREE", "BAUBLE", "GARLAND")):
        return "Christmas Decor"
    if any(k in u for k in ("CAKE", "MUG", "TEA", "CUP", "PLATE", "BOWL", "JAR", "TIN", "BAKING", "KITCHEN", "BOTTLE")):
        return "Kitchen & Tea Gifts"
    if any(k in u for k in ("PAPER", "CARD", "NOTEBOOK", "PENCIL", "WRAP", "RIBBON", "STICKER", "CRAFT", "COLOURING")):
        return "Craft & Wrapping"
    return "Home & Lantern Gifts"


def download_uci_online_retail() -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / "online_retail_ii.zip"
    if not zip_path.exists():
        print(f"Downloading UCI Online Retail II from {UCI_URL} ...")
        req = urllib.request.Request(UCI_URL, headers={"User-Agent": "tinsel-grid-prep/0.1"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            zip_path.write_bytes(resp.read())
    return zip_path


def load_uci_transactions(zip_path: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        xlsx_names = [n for n in names if n.lower().endswith(".xlsx")]
        csv_names = [n for n in names if n.lower().endswith(".csv")]
        if xlsx_names:
            raw_bytes = zf.read(xlsx_names[0])
            xls = pd.ExcelFile(io.BytesIO(raw_bytes))
            for sheet in xls.sheet_names:
                print(f"  Reading UCI sheet: {sheet} ...")
                frames.append(xls.parse(sheet))
        elif csv_names:
            for cn in csv_names:
                frames.append(pd.read_csv(io.BytesIO(zf.read(cn)), encoding="latin1"))
        else:
            raise RuntimeError(f"Unexpected files in UCI zip: {names}")

    df = pd.concat(frames, ignore_index=True)
    col_rename = {}
    for c in df.columns:
        cl = c.strip().lower().replace(" ", "")
        if cl == "invoice" or cl == "invoiceno":
            col_rename[c] = "invoice"
        elif cl == "stockcode":
            col_rename[c] = "sku"
        elif cl == "description":
            col_rename[c] = "description"
        elif cl == "quantity":
            col_rename[c] = "quantity"
        elif cl == "invoicedate":
            col_rename[c] = "invoice_date"
        elif cl in ("price", "unitprice"):
            col_rename[c] = "price"
        elif cl == "customerid":
            col_rename[c] = "customer_id"
        elif cl == "country":
            col_rename[c] = "country"
    df = df.rename(columns=col_rename)
    df["invoice"] = df["invoice"].astype(str).str.strip()
    df["sku"] = df["sku"].astype(str).str.strip().str.upper()
    df["description"] = df["description"].fillna("").astype(str).str.strip()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["is_return"] = df["invoice"].str.startswith("C") | (df["quantity"] < 0)
    df = df[~df["sku"].isin(NON_PRODUCT_CODES)]
    df = df[df["sku"].str.len() >= 4]
    df = df[df["price"] > 0.05]
    df = df[df["description"].str.len() >= 4]
    return df


def build_holiday_warehouse(tx: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    sales = tx[~tx["is_return"] & (tx["quantity"] > 0)].copy()
    returns = tx[tx["is_return"]].copy()
    returns["ret_qty"] = returns["quantity"].abs()

    sales["day"] = sales["invoice_date"].dt.floor("D")
    returns["day"] = returns["invoice_date"].dt.floor("D")

    # Define 36 contiguous 14-day periods ending on 2011-12-09 (covering Jul 2010 .. Dec 2011,
    # so training includes the full real Oct-Dec 2010 holiday curve from UCI Online Retail II!).
    # Period 35 (0-indexed) = 2011-11-26 .. 2011-12-09 (held-out pre-Christmas dispatch window).
    final_end = pd.Timestamp("2011-12-09")
    n_periods = 36
    period_starts = [final_end - pd.to_timedelta(14 * (n_periods - k) - 1, unit="D") for k in range(n_periods)]

    # Canonical clean item name per SKU (most frequent description in 2011)
    s2011 = sales[sales["day"] >= pd.Timestamp("2011-01-01")]
    canonical_name = (
        s2011.groupby(["sku", "description"])["quantity"]
        .sum()
        .reset_index()
        .sort_values(["sku", "quantity"], ascending=[True, False])
        .drop_duplicates("sku")
        .set_index("sku")["description"]
        .to_dict()
    )

    # Pick 120 real SKUs active in Autumn 2011, ensuring strong representation of Wooden Toys & Christmas items
    autumn = sales[(sales["day"] >= pd.Timestamp("2011-09-01")) & (sales["day"] <= pd.Timestamp("2011-11-25"))]
    sku_stats = (
        autumn.groupby("sku")
        .agg(autumn_units=("quantity", "sum"), autumn_orders=("invoice", "nunique"))
        .reset_index()
    )
    sku_stats = sku_stats[sku_stats["autumn_orders"] >= 12].copy()
    sku_stats["item_name"] = sku_stats["sku"].map(canonical_name).fillna("")
    sku_stats = sku_stats[sku_stats["item_name"].str.len() >= 5]
    sku_stats["category"] = sku_stats["item_name"].map(categorize_gift_item)

    wooden_xmas = sku_stats[sku_stats["category"].isin(["Wooden Toys & Games", "Christmas Decor"])].nlargest(
        50, "autumn_units"
    )
    other_top = sku_stats[~sku_stats["sku"].isin(wooden_xmas["sku"])].nlargest(
        120 - len(wooden_xmas), "autumn_units"
    )
    selected_skus = pd.concat([wooden_xmas, other_top], ignore_index=True).sort_values("sku").reset_index(drop=True)
    sku_list = list(selected_skus["sku"])
    cat_map = dict(zip(selected_skus["sku"], selected_skus["category"]))
    name_map = dict(zip(selected_skus["sku"], selected_skus["item_name"]))

    sub_sales = sales[sales["sku"].isin(sku_list)].copy()
    sub_ret = returns[returns["sku"].isin(sku_list)].copy()

    # Daily aggregation for fast exact window slicing
    daily = (
        sub_sales.groupby(["sku", "day"])
        .agg(
            units=("quantity", "sum"),
            orders=("invoice", "nunique"),
            buyers=("customer_id", lambda s: int(s.dropna().nunique())),
            median_price=("price", "median"),
        )
        .reset_index()
    )
    daily_ret = sub_ret.groupby(["sku", "day"])["ret_qty"].sum().reset_index()

    rows: list[dict] = []
    truth_by_sku: dict[str, dict] = {}
    rng = np.random.default_rng(20261210)

    for p_idx, p_start in enumerate(period_starts):
        p_end = p_start + pd.to_timedelta(13, unit="D")
        is_open_window = p_idx == (n_periods - 1)
        p_start_str = p_start.strftime("%Y-%m-%d")
        p_end_str = p_end.strftime("%Y-%m-%d")
        p_month = p_start.strftime("%Y-%m")
        week_of_year = int(p_start.isocalendar().week)
        month_of_year = int(p_start.month)

        # Slices strictly BEFORE p_start (zero look-ahead!)
        w_cur = daily[(daily["day"] >= p_start) & (daily["day"] <= p_end)]
        w_14 = daily[(daily["day"] >= p_start - pd.to_timedelta(14, unit="D")) & (daily["day"] < p_start)]
        w_28 = daily[(daily["day"] >= p_start - pd.to_timedelta(28, unit="D")) & (daily["day"] < p_start)]
        w_56 = daily[(daily["day"] >= p_start - pd.to_timedelta(56, unit="D")) & (daily["day"] < p_start)]
        # Exact same 14-day calendar window 1 year earlier (real YoY holiday curve!)
        yoy_start = p_start - pd.to_timedelta(364, unit="D")
        yoy_end = p_end - pd.to_timedelta(364, unit="D")
        w_yoy = daily[(daily["day"] >= yoy_start) & (daily["day"] <= yoy_end)]
        r_56 = daily_ret[(daily_ret["day"] >= p_start - pd.to_timedelta(56, unit="D")) & (daily_ret["day"] < p_start)]

        cur_u = w_cur.groupby("sku")["units"].sum().to_dict()
        u_14 = w_14.groupby("sku")["units"].sum().to_dict()
        o_14 = w_14.groupby("sku")["orders"].sum().to_dict()
        u_28 = w_28.groupby("sku")["units"].sum().to_dict()
        b_28 = w_28.groupby("sku")["buyers"].sum().to_dict()
        u_56 = w_56.groupby("sku")["units"].sum().to_dict()
        p_28 = w_28.groupby("sku")["median_price"].median().to_dict()
        p_all = daily[daily["day"] < p_start].groupby("sku")["median_price"].median().to_dict()
        u_yoy = w_yoy.groupby("sku")["units"].sum().to_dict()
        ret_u56 = r_56.groupby("sku")["ret_qty"].sum().to_dict()

        for sku in sku_list:
            prev14 = int(u_14.get(sku, 0))
            prev28 = int(u_28.get(sku, 0))
            prev56 = int(u_56.get(sku, 0))
            # UCI Online Retail II begins on 2009-12-01; earlier YoY windows are unrecorded (native NaN, not 0!)
            yoy14 = None if yoy_start < pd.Timestamp("2009-12-01") else int(u_yoy.get(sku, 0))
            price = round(float(p_28.get(sku, p_all.get(sku, 2.95))), 2)
            orders14 = int(o_14.get(sku, 0))
            buyers28 = int(b_28.get(sku, 0))
            ret_rate = round(float(ret_u56.get(sku, 0)) / max(prev56, 1), 4)
            true_units = int(cur_u.get(sku, 0))

            # Realistic pre-period warehouse stock & confirmed inbound delivery policy
            # Standard linear warehouse rule holds ~1.05x trailing 14d average + modest inbound buffer,
            # which naturally under-stocks seasonal items that surge in late Nov / Dec!
            trailing_avg_14d = 0.5 * prev28 if prev28 > 0 else max(prev56 / 4.0, 12.0)
            policy_mult = float(rng.uniform(0.72, 1.32))
            stock_on_hand = int(max(5, round(trailing_avg_14d * policy_mult)))
            inbound_confirmed = int(round(trailing_avg_14d * 0.25)) if (zlib.crc32(f"{sku}:{p_idx}".encode()) % 3 == 0) else 0
            available_total = stock_on_hand + inbound_confirmed
            did_stock_out = bool(true_units > available_total)

            # Post-outcome audit column: recorded ONLY after the 14-day period closes (blank on open window!).
            # Also near-deterministically leaks outcome on historical rows — testing preflight quarantine!
            post_audit = (
                None
                if is_open_window
                else ("EMERGENCY_AIRFREIGHT" if did_stock_out else f"OK_LEFT_{available_total - true_units}")
            )

            row_idx = len(rows)
            rows.append(
                {
                    "sku": sku,
                    "item_name": name_map[sku],
                    "category": cat_map[sku],
                    "period_start": p_start_str,
                    "period_end": p_end_str,
                    "period_month": p_month,
                    "window_status": "OPEN_PRE_XMAS" if is_open_window else "COMPLETED",
                    "month_of_year": month_of_year,
                    "week_of_year": week_of_year,
                    "unit_price_gbp": price,
                    "stock_on_hand": stock_on_hand,
                    "inbound_confirmed": inbound_confirmed,
                    "prev_14d_units": prev14,
                    "prev_28d_units": prev28,
                    "prev_56d_units": prev56,
                    "yoy_2010_window_units": yoy14,
                    "orders_prev_14d": orders14,
                    "buyers_prev_28d": buyers28,
                    "return_rate_56d": ret_rate,
                    "post_period_restock_audit": post_audit,
                    "units_sold_14d": None if is_open_window else float(true_units),
                }
            )

            if is_open_window:
                truth_by_sku[sku] = {
                    "row_index": row_idx,
                    "sku": sku,
                    "item_name": name_map[sku],
                    "category": cat_map[sku],
                    "stock_on_hand": stock_on_hand,
                    "inbound_confirmed": inbound_confirmed,
                    "available_supply": available_total,
                    "true_units_sold_14d": true_units,
                    "true_stockout": did_stock_out,
                    "true_shortfall_units": max(0, true_units - available_total),
                }

    out_df = pd.DataFrame(rows)
    n_stockouts = sum(1 for v in truth_by_sku.values() if v["true_stockout"])
    truth_meta = {
        "dataset": "UCI Online Retail II (CC BY 4.0)",
        "as_of_cutoff": "2011-11-25",
        "forecast_window": ["2011-11-26", "2011-12-09"],
        "n_open_skus": len(truth_by_sku),
        "n_true_stockouts": n_stockouts,
        "stockout_rate": round(n_stockouts / max(len(truth_by_sku), 1), 4),
        "items": truth_by_sku,
    }
    return out_df, truth_meta


def build_used_cars_market() -> pd.DataFrame:
    print("Fetching OpenML 44994 (Kelley Blue Book retail used-car listings) ...")
    ds = fetch_openml(data_id=44994, as_frame=True, parser="auto")
    raw = ds.frame.copy()

    makes = ["Buick", "Cadillac", "Chevy", "Pontiac", "Saab", "Saturn"]
    bodies = ["convertible", "coupe", "hatchback", "sedan", "wagon"]

    def pick_one_hot(df_in: pd.DataFrame, cols: list[str]) -> list[str]:
        arr = df_in[cols].to_numpy(dtype=float)
        idx = np.argmax(arr, axis=1)
        return [cols[i] for i in idx]

    out = pd.DataFrame(
        {
            "listing_id": [f"KBB-{i + 1:04d}" for i in range(len(raw))],
            "make": pick_one_hot(raw, makes),
            "body_style": [b.capitalize() for b in pick_one_hot(raw, bodies)],
            "cylinders": pd.to_numeric(raw["Cylinder"]).astype(int),
            "doors": pd.to_numeric(raw["Doors"]).astype(int),
            "mileage_mi": pd.to_numeric(raw["Mileage"]).astype(int),
            "cruise_control": np.where(pd.to_numeric(raw["Cruise"]) > 0.5, "Yes", "No"),
            "premium_sound": np.where(pd.to_numeric(raw["Sound"]) > 0.5, "Yes", "No"),
            "leather_seats": np.where(pd.to_numeric(raw["Leather"]) > 0.5, "Yes", "No"),
            "price_usd": pd.to_numeric(raw["Price"]).round(2),
        }
    )
    assert int(out.isna().sum().sum()) == 0, "Expected 0 NaNs in Used-Car Market sheet!"
    return out


def build_house_listings() -> tuple[pd.DataFrame, dict[str, float]]:
    print("Fetching OpenML 42165 (Ames house prices) ...")
    raw = fetch_openml(data_id=42165, as_frame=True, parser="auto").frame.sample(500, random_state=7)
    out = pd.DataFrame(
        {
            "house_id": [f"AMES-{int(i):04d}" for i in raw["Id"]],
            "neighborhood": raw["Neighborhood"].astype(str).to_numpy(),
            "house_style": raw["HouseStyle"].astype(str).to_numpy(),
            "year_built": raw["YearBuilt"].astype(int).to_numpy(),
            "overall_quality": raw["OverallQual"].astype(int).to_numpy(),
            "living_area_sqft": raw["GrLivArea"].astype(int).to_numpy(),
            "lot_area_sqft": raw["LotArea"].astype(int).to_numpy(),
            "bedrooms": raw["BedroomAbvGr"].astype(int).to_numpy(),
            "full_baths": raw["FullBath"].astype(int).to_numpy(),
            "garage_cars": raw["GarageCars"].astype(int).to_numpy(),
            "central_air": raw["CentralAir"].map({"Y": "Yes", "N": "No"}).to_numpy(),
            "sale_price_usd": raw["SalePrice"].astype(float).to_numpy(),
        }
    )
    truth = dict(zip(out["house_id"][:40], out["sale_price_usd"][:40]))
    out.loc[:39, "sale_price_usd"] = np.nan  # the 40 rows on top are "not sold yet"
    return out, truth


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = download_uci_online_retail()
    tx = load_uci_transactions(zip_path)
    warehouse_df, truth_meta = build_holiday_warehouse(tx)
    cars_df = build_used_cars_market()
    houses_df, houses_truth = build_house_listings()
    houses_df.to_csv(DATA_DIR / "house_listings.csv", index=False)
    (DATA_DIR / "house_listings_truth.json").write_text(json.dumps(houses_truth, indent=2))

    wh_csv = DATA_DIR / "holiday_warehouse.csv"
    wh_truth = DATA_DIR / "holiday_warehouse_truth.json"
    cars_csv = DATA_DIR / "used_cars_market.csv"

    warehouse_df.to_csv(wh_csv, index=False)
    wh_truth.write_text(json.dumps(truth_meta, indent=2))
    cars_df.to_csv(cars_csv, index=False)

    print(f"\nSaved {wh_csv.name}: shape={warehouse_df.shape}")
    print(
        f"  Open pre-Xmas SKUs: {truth_meta['n_open_skus']} | "
        f"True stockouts: {truth_meta['n_true_stockouts']} ({truth_meta['stockout_rate']:.1%})"
    )
    print(f"Saved {cars_csv.name}: shape={cars_df.shape}, nulls={int(cars_df.isna().sum().sum())}")


if __name__ == "__main__":
    main()
