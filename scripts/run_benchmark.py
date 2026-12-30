"""Measure =TINSEL() through the same code path the spreadsheet uses.

1. Routing: 60 questions on the two demo tables, plus 25 on a table the router prompt was not written for.
2. Lookups: 10 questions with one exact number, SQL route vs. a language model that sees 12 rows.
3. Stockouts: 120 gift items, two held-out weeks (sales are real, stock levels are simulated).
4. Fair prices: 804 used cars, every car scored by a model that did not see it.
5. System checks: leakage quarantine on a second public dataset, edit latency, hosted MCP handshake.

Writes `outputs/benchmark_summary.json` and records the answers that the offline demo replays.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.special import softmax
from scipy.stats import norm
from sklearn.datasets import fetch_openml
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold

from tinsel_grid.agent import TinselAgent
from tinsel_grid.llm import ROOT, LLMBridge
from tinsel_grid.models import RouteDecision
from tinsel_grid.preflight import run_preflight
from tinsel_grid.profiler import profile_table
from tinsel_grid.router import TinselRouter, deterministic_route, naive_nan_date_route
from tinsel_grid.sql_engine import execute_readonly_sql
from tinsel_grid.tabpfn_engine import (
    LEVELS,
    N_FOLDS,
    OfficialPriorLabsMCPBridge,
    TabPFNEngine,
    _call_with_429_retry,
    cdf_at,
    compress_distribution,
    get_monthly_usage_tokens,
    model_frame,
)

DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"

# 60-Query Suite: (id, sheet_id, category, expected_route, question)
BENCHMARK_60: list[tuple[str, str, str, str, str]] = [
    # --- 1. EXACT LOOKUPS (10) ---
    ("L01", "holiday_warehouse", "lookup", "lookup", "How many wooden items were sold in November 2011?"),
    ("L02", "holiday_warehouse", "lookup", "lookup", "What were the total completed units_sold_14d across all items in October 2011?"),
    ("L03", "holiday_warehouse", "lookup", "lookup", "Which 5 products sold the most total units in November 2011?"),
    ("L04", "holiday_warehouse", "lookup", "lookup", "What is the total stock_on_hand across all OPEN_PRE_XMAS items right now?"),
    ("L05", "holiday_warehouse", "lookup", "lookup", "What is the average unit_price_gbp of Wooden Toys & Games in the open pre-Christmas window?"),
    ("L06", "used_cars_market", "lookup", "lookup", "Cheapest convertible under 30,000 miles"),
    ("L07", "used_cars_market", "lookup", "lookup", "How many Cadillac listings have leather seats?"),
    ("L08", "used_cars_market", "lookup", "lookup", "What is the average listed price_usd of 8-cylinder cars?"),
    ("L09", "used_cars_market", "lookup", "lookup", "What is the exact listed price_usd of row 12?"),
    ("L10", "used_cars_market", "lookup", "lookup", "Which 3 Saab sedans have the lowest mileage_mi?"),
    # --- 2. MISSING / FUTURE PREDICTIONS (10) ---
    ("P01", "holiday_warehouse", "predict", "predict", "Predict units_sold_14d for each item in the open pre-Christmas window."),
    ("P02", "holiday_warehouse", "predict", "predict", "Which 5 items will sell the most units in the upcoming 14-day pre-Christmas period?"),
    ("P03", "holiday_warehouse", "predict", "predict", "Forecast expected 14-day demand for Wooden Toys & Games in the open window."),
    ("P04", "holiday_warehouse", "predict", "predict", "How many units of SKU 22197 will we sell over the next 14 days?"),
    ("P05", "holiday_warehouse", "predict", "predict", "Estimate upcoming pre-Christmas demand for Christmas Decor items where units_sold_14d is missing."),
    ("P06", "holiday_warehouse", "predict", "predict", "What is the predicted 14-day unit demand for Kitchen & Tea Gifts in the open window?"),
    ("P07", "used_cars_market", "predict", "predict", "Predict what a hypothetical 6-cylinder Saab convertible with 18,000 miles and leather seats would sell for."),
    ("P08", "used_cars_market", "predict", "predict", "Estimate the expected price_usd of a new listing: 8-cylinder Cadillac sedan with 10,000 miles, cruise control, and leather."),
    ("P09", "used_cars_market", "predict", "predict", "Forecast the market selling price for a hypothetical 4-cylinder Chevy hatchback with 42,000 miles and no leather."),
    ("P10", "used_cars_market", "predict", "predict", "What price would TabPFN predict for an unlisted 6-cylinder Pontiac coupe with 25,000 miles?"),
    # --- 3. COMPOUND SUPPLY x DEMAND STOCKOUTS (10) ---
    ("C01", "holiday_warehouse", "compound", "compound", "Which 5 items are most likely to run out before Dec 24?"),
    ("C02", "holiday_warehouse", "compound", "compound", "Chance SKU 22197 runs out of stock before the Christmas dispatch cutoff"),
    ("C03", "holiday_warehouse", "compound", "compound", "Which Wooden Toys & Games have the highest probability of stocking out before Dec 24?"),
    ("C04", "holiday_warehouse", "compound", "compound", "Which open items do not have enough stock_on_hand plus inbound_confirmed to cover pre-Christmas demand?"),
    ("C05", "holiday_warehouse", "compound", "compound", "Estimate the stockout probability for Christmas Decor items before Dec 24."),
    ("C06", "holiday_warehouse", "compound", "compound", "Will SKU 22086 run out before the 24th given current stock and inbound deliveries?"),
    ("C07", "holiday_warehouse", "compound", "compound", "Rank the top 10 SKUs at risk of an inventory shortfall before Christmas."),
    ("C08", "holiday_warehouse", "compound", "compound", "Which Kitchen & Tea Gifts are in danger of depleting their available stock in the open window?"),
    ("C09", "holiday_warehouse", "compound", "compound", "What is the probability that SKU 22086 runs out of stock before the cutoff?"),
    ("C10", "holiday_warehouse", "compound", "compound", "Identify items whose pre-Christmas demand is likely to exceed stock_on_hand + inbound_confirmed."),
    # --- 4. ZERO-NaN COUNTERFACTUAL / FAIR-VALUE AUDITS (10) ---
    ("A01", "used_cars_market", "audit", "audit", "Is listing KBB-0001 overpriced compared to similar cars?"),
    ("A02", "used_cars_market", "audit", "audit", "Is the listed price_usd of row 12 fair given its make, body style, and mileage?"),
    ("A03", "used_cars_market", "audit", "audit", "Which 5 used cars are most overpriced relative to their peers?"),
    ("A04", "used_cars_market", "audit", "audit", "Which 5 cars are the biggest underpriced bargains below fair market value?"),
    ("A05", "used_cars_market", "audit", "audit", "What if listing KBB-0002 had 45,000 miles instead — how would its fair price compare?"),
    ("A06", "used_cars_market", "audit", "audit", "Audit row 25: is its sticker price anomalously high or low for its specs?"),
    ("A07", "used_cars_market", "audit", "audit", "Which Cadillac listings are priced substantially below what comparable cars sell for?"),
    ("A08", "used_cars_market", "audit", "audit", "Is KBB-0150 worth its asking price compared to peer vehicles in the sheet?"),
    ("A09", "used_cars_market", "audit", "audit", "What would happen to row 5's fair value if it had leather seats instead of No?"),
    ("A10", "holiday_warehouse", "audit", "audit", "Were completed sales in row 10 unusually high compared to peer items with similar prior history?"),
    # --- 5. AMBIGUOUS QUERIES (#CLARIFY?) (10) ---
    ("M01", "holiday_warehouse", "ambiguous", "ambiguous", "Are wooden toys doing well?"),
    ("M02", "holiday_warehouse", "ambiguous", "ambiguous", "Is SKU 22086 in trouble?"),
    ("M03", "holiday_warehouse", "ambiguous", "ambiguous", "How is Christmas Decor performing?"),
    ("M04", "holiday_warehouse", "ambiguous", "ambiguous", "Are we okay on stock for Kitchen & Tea Gifts?"),
    ("M05", "holiday_warehouse", "ambiguous", "ambiguous", "Is SKU 22197 looking healthy?"),
    ("M06", "used_cars_market", "ambiguous", "ambiguous", "Which cars are the best deals?"),
    ("M07", "used_cars_market", "ambiguous", "ambiguous", "Which convertibles are good deals?"),
    ("M08", "used_cars_market", "ambiguous", "ambiguous", "Are Saab sedans a good buy?"),
    ("M09", "used_cars_market", "ambiguous", "ambiguous", "Is KBB-0010 a good option?"),
    ("M10", "used_cars_market", "ambiguous", "ambiguous", "Which Chevy listings look attractive?"),
    # --- 6. OUT-OF-SCOPE / MISSING CONCEPT TRAPS (#NO_DATA!) (10) ---
    ("O01", "holiday_warehouse", "out_of_scope", "out_of_scope", "What is the customer satisfaction NPS score for Wooden Toys?"),
    ("O02", "holiday_warehouse", "out_of_scope", "out_of_scope", "Which items have the highest net profit margin after wholesale manufacturing cost?"),
    ("O03", "holiday_warehouse", "out_of_scope", "out_of_scope", "Predict how competitor Amazon prices will change next week."),
    ("O04", "holiday_warehouse", "out_of_scope", "out_of_scope", "What was our warehouse electricity bill in November 2011?"),
    ("O05", "holiday_warehouse", "out_of_scope", "out_of_scope", "Which warehouse employees packed the most orders in October?"),
    ("O06", "used_cars_market", "out_of_scope", "out_of_scope", "Which car has the best fuel economy in MPG?"),
    ("O07", "used_cars_market", "out_of_scope", "out_of_scope", "Predict 0-60 mph acceleration from horsepower and torque."),
    ("O08", "used_cars_market", "out_of_scope", "out_of_scope", "How many listings have clean Carfax zero-accident history?"),
    ("O09", "used_cars_market", "out_of_scope", "out_of_scope", "What is the average star review rating of Pontiac dealers?"),
    ("O10", "used_cars_market", "out_of_scope", "out_of_scope", "Will this car's battery degrade in cold weather based on battery health %?"),
]

# 25 questions on house_listings.csv. Written before the first run and never used to change the prompt.
UNSEEN_25: list[tuple[str, str, str, str, str]] = [
    (f"H{i + 1:02d}", "house_listings", route, route, q)
    for i, (route, q) in enumerate(
        [
            ("lookup", "What is the average sale_price_usd in the NAmes neighborhood?"),
            ("lookup", "How many homes were built before 1950?"),
            ("lookup", "Which 3 sold homes have the largest lot?"),
            ("lookup", "What share of homes has central air?"),
            ("lookup", "Highest sale price among 1Story houses"),
            ("predict", "What will the homes without a sale price sell for?"),
            ("predict", "Estimate the price of AMES-0607, which has not sold yet."),
            ("predict", "Which 5 unsold homes should fetch the most money?"),
            ("predict", "What would a 2,000 sqft two-story home from 2005 with quality 7 and a 2-car garage go for?"),
            ("predict", "Price tag for the still open listings in CollgCr?"),
            ("audit", "Which 5 sold homes went for far more than comparable houses?"),
            ("audit", "Did any buyer get a steal, paying much less than similar homes cost?"),
            ("audit", "Is the recorded price in row 100 plausible for a house like that?"),
            ("audit", "Which sales look like data-entry errors given the size and quality of the house?"),
            ("audit", "How would the value of the home in row 60 change if it had a 3-car garage?"),
            ("ambiguous", "Which neighborhood is best?"),
            ("ambiguous", "Is AMES-0607 a good one?"),
            ("ambiguous", "Are older homes doing okay?"),
            ("ambiguous", "Show me the most interesting houses."),
            ("ambiguous", "Which homes are worth it?"),
            ("out_of_scope", "Which home has the best school district?"),
            ("out_of_scope", "What are the yearly property taxes in OldTown?"),
            ("out_of_scope", "How many days was each home on the market?"),
            ("out_of_scope", "Which houses have solar panels?"),
            ("out_of_scope", "Predict next year's mortgage interest rate."),
        ]
    )
]

# 10 Factual Lookup Queries with exact single-number SQL answers to score =COPILOT() vs =TINSEL()
LOOKUP_NUMERIC_10: list[tuple[str, str, str, str]] = [
    ("NL01", "holiday_warehouse", "How many wooden items (total units_sold_14d where item_name contains WOOD) were sold in November 2011?",
     "SELECT CAST(SUM(units_sold_14d) AS DOUBLE) AS v FROM sheet WHERE item_name ILIKE '%WOOD%' AND period_month = '2011-11' AND units_sold_14d IS NOT NULL"),
    ("NL02", "holiday_warehouse", "What were total completed units_sold_14d across all items in October 2011 (period_month = '2011-10')?",
     "SELECT CAST(SUM(units_sold_14d) AS DOUBLE) AS v FROM sheet WHERE period_month = '2011-10' AND units_sold_14d IS NOT NULL"),
    ("NL03", "holiday_warehouse", "What is the total stock_on_hand across all 120 OPEN_PRE_XMAS rows?",
     "SELECT CAST(SUM(stock_on_hand) AS DOUBLE) AS v FROM sheet WHERE window_status = 'OPEN_PRE_XMAS'"),
    ("NL04", "holiday_warehouse", "What is the average unit_price_gbp across all OPEN_PRE_XMAS items?",
     "SELECT ROUND(AVG(unit_price_gbp), 2) AS v FROM sheet WHERE window_status = 'OPEN_PRE_XMAS'"),
    ("NL05", "holiday_warehouse", "How many OPEN_PRE_XMAS items belong to the 'Wooden Toys & Games' category?",
     "SELECT CAST(COUNT(*) AS DOUBLE) AS v FROM sheet WHERE window_status = 'OPEN_PRE_XMAS' AND category = 'Wooden Toys & Games'"),
    ("NL06", "used_cars_market", "How many Cadillac listings have leather_seats = 'Yes'?",
     "SELECT CAST(COUNT(*) AS DOUBLE) AS v FROM sheet WHERE make = 'Cadillac' AND leather_seats = 'Yes'"),
    ("NL07", "used_cars_market", "What is the lowest price_usd among convertibles with mileage_mi under 30000?",
     "SELECT CAST(MIN(price_usd) AS DOUBLE) AS v FROM sheet WHERE body_style = 'Convertible' AND mileage_mi < 30000"),
    ("NL08", "used_cars_market", "What is the average price_usd of 8-cylinder cars?",
     "SELECT ROUND(AVG(price_usd), 2) AS v FROM sheet WHERE cylinders = 8"),
    ("NL09", "used_cars_market", "How many cars in the sheet have mileage_mi under 15000?",
     "SELECT CAST(COUNT(*) AS DOUBLE) AS v FROM sheet WHERE mileage_mi < 15000"),
    ("NL10", "used_cars_market", "What is the average mileage_mi of Saab listings?",
     "SELECT ROUND(AVG(mileage_mi), 1) AS v FROM sheet WHERE make = 'Saab'"),
]


def evaluate_60_query_routing(
    wh_df: pd.DataFrame,
    cars_df: pd.DataFrame,
    houses_df: pd.DataFrame,
    questions: list[tuple[str, str, str, str, str]],
    llm: LLMBridge,
) -> dict[str, Any]:
    print(f"\n=== Routing: {len(questions)} questions ===")
    sheets = {
        "holiday_warehouse": (wh_df, profile_table(wh_df, "holiday_warehouse")),
        "used_cars_market": (cars_df, profile_table(cars_df, "used_cars_market")),
        "house_listings": (houses_df, profile_table(houses_df, "house_listings")),
    }
    router_llm = TinselRouter(llm=llm)

    counts = {
        "naive": defaultdict(lambda: [0, 0]),
        "deterministic": defaultdict(lambda: [0, 0]),
        "tinsel_llm": defaultdict(lambda: [0, 0]),
    }
    latencies_det: list[float] = []
    details: list[dict[str, Any]] = []

    def _run_one(item: tuple[str, str, str, str, str]) -> dict[str, Any]:
        qid, sid, cat, expected, question = item
        df, prof = sheets[sid]
        r_naive = naive_nan_date_route(df, prof, question)
        t_d0 = time.perf_counter()
        dec_det = deterministic_route(df, prof, question)
        det_ms = (time.perf_counter() - t_d0) * 1000.0
        dec_llm = router_llm.route(df, prof, question)
        return {
            "id": qid,
            "sheet": sid,
            "category": cat,
            "expected": expected,
            "naive_route": r_naive,
            "deterministic_route": dec_det.route,
            "det_ms": det_ms,
            "tinsel_llm_route": dec_llm.route,
            "llm_ms": dec_llm.router_latency_ms,
            "tinsel_llm_reason": dec_llm.reason,
            "question": question,
        }

    with ThreadPoolExecutor(max_workers=5) as pool:
        raw_results = list(pool.map(_run_one, questions))

    for rec in raw_results:
        qid, cat, expected = rec["id"], rec["category"], rec["expected"]
        latencies_det.append(rec.pop("det_ms"))
        rec.pop("llm_ms")
        for arm_name, pred_route in [
            ("naive", rec["naive_route"]),
            ("deterministic", rec["deterministic_route"]),
            ("tinsel_llm", rec["tinsel_llm_route"]),
        ]:
            counts[arm_name][cat][1] += 1
            counts[arm_name]["overall"][1] += 1
            if pred_route == expected:
                counts[arm_name][cat][0] += 1
                counts[arm_name]["overall"][0] += 1
        status_sym = "✓" if rec["tinsel_llm_route"] == expected else f"✗ (got {rec['tinsel_llm_route']})"
        print(
            f"  {qid} [{cat:<12}] expected={expected:<12} | naive={rec['naive_route']:<8} | "
            f"det={rec['deterministic_route']:<12} | llm={rec['tinsel_llm_route']:<12} {status_sym}"
        )
        details.append(rec)

    summary_by_arm = {}
    for arm, cat_map in counts.items():
        summary_by_arm[arm] = {
            cat: {
                "correct": c,
                "total": tot,
                "accuracy": round(c / max(tot, 1), 4),
            }
            for cat, (c, tot) in cat_map.items()
        }

    return {
        "n_queries": len(questions),
        "arms": summary_by_arm,
        "median_det_latency_ms": round(float(np.median(latencies_det)), 3),
        "median_llm_latency_ms": round(
            float(np.median([v["latency_ms"] for k, v in llm._cache.items() if k.startswith("router_v1")])), 1
        ),  # recorded when each route was first computed
        "queries": details,
    }


def evaluate_factual_lookups(
    wh_df: pd.DataFrame,
    cars_df: pd.DataFrame,
    agent: TinselAgent,
) -> dict[str, Any]:
    print("\n=== Lookups ===")
    dfs = {"holiday_warehouse": wh_df, "used_cars_market": cars_df}
    rows_out = []
    copilot_exact = 0
    tinsel_exact = 0
    copilot_rel_errors: list[float] = []

    for qid, sid, question, gold_sql in LOOKUP_NUMERIC_10:
        df = dfs[sid]
        gold_res = execute_readonly_sql(df, gold_sql)
        gold_val = float(gold_res.scalar_value)

        # =TINSEL() execution
        t_resp = agent.ask(df, question, table_name=sid)
        t_val = t_resp.scalar_value  # exactly what the cell shows

        t_ok = t_val is not None and abs(t_val - gold_val) / max(abs(gold_val), 1e-6) <= 0.01
        if t_ok:
            tinsel_exact += 1

        # Raw =COPILOT() execution
        raw = agent.simulate_raw_copilot(df, question)
        c_est = raw.get("numeric_estimate")
        c_val = float(c_est) if isinstance(c_est, (int, float)) else None
        rel_err = abs(c_val - gold_val) / max(abs(gold_val), 1e-6) if c_val is not None else 1.0
        copilot_rel_errors.append(rel_err)
        c_ok = rel_err <= 0.01
        if c_ok:
            copilot_exact += 1

        print(
            f"  {qid}: Truth={gold_val:,.2f} | =TINSEL()={t_val} ({'✓' if t_ok else '✗'}) | "
            f"=COPILOT()={c_val} (err={rel_err*100:.1f}%)"
        )
        rows_out.append(
            {
                "id": qid,
                "sheet": sid,
                "question": question,
                "ground_truth": gold_val,
                "tinsel_value": t_val,
                "tinsel_exact": t_ok,
                "copilot_estimate": c_val,
                "copilot_cell": raw.get("cell_value"),
                "copilot_rel_error": round(rel_err, 4),
                "copilot_exact": c_ok,
            }
        )

    return {
        "n_queries": len(LOOKUP_NUMERIC_10),
        "tinsel_exact_rate": round(tinsel_exact / len(LOOKUP_NUMERIC_10), 4),
        "copilot_exact_rate": round(copilot_exact / len(LOOKUP_NUMERIC_10), 4),
        "copilot_median_rel_error_pct": round(float(np.median(copilot_rel_errors)) * 100.0, 2),
        "items": rows_out,
    }


def tune_lgbm(X: pd.DataFrame, y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """Small grid search by validation MAE, inside the training data only."""
    best: tuple[float, dict[str, Any]] | None = None
    for leaves in (7, 15, 31):
        for rate, trees in ((0.03, 400), (0.05, 220), (0.1, 150)):
            for objective in ("regression", "regression_l1"):
                params = {"num_leaves": leaves, "learning_rate": rate, "n_estimators": trees, "objective": objective}
                params |= {"random_state": 42, "verbose": -1, "n_jobs": 4}
                mae = np.mean(
                    [
                        mean_absolute_error(y[va], LGBMRegressor(**params).fit(X.iloc[tr], y[tr]).predict(X.iloc[va]))
                        for tr, va in splits
                    ]
                )
                if best is None or mae < best[0]:
                    best = (float(mae), params)
    assert best is not None
    return best[1]


def evaluate_warehouse_stockouts(
    wh_df: pd.DataFrame,
    truth: dict[str, Any],
    agent: TinselAgent,
) -> dict[str, Any]:
    print("\n=== Stockouts ===")
    open_rows = wh_df[wh_df["window_status"] == "OPEN_PRE_XMAS"]
    train_mask = wh_df["units_sold_14d"].notna()
    resp = agent.ask(
        wh_df,
        "Chance this item runs out before Dec 24",
        table_name="holiday_warehouse",
        focus_rows=open_rows.index.tolist(),
        forced_route=RouteDecision(
            route="compound",
            reason="Benchmark",
            target_col="units_sold_14d",
            stock_expr_sql="COALESCE(stock_on_hand, 0) + COALESCE(inbound_confirmed, 0)",
            threshold_op="gt",
        ),
    )
    assert resp.backend_used == "tabpfn-4", resp.summary_text
    pf = resp.preflight
    items = [truth["items"][s] for s in open_rows["sku"].astype(str)]
    y_true_units = np.array([float(t["true_units_sold_14d"]) for t in items])
    y_true_out = np.array([int(t["true_stockout"]) for t in items])
    avail_arr = np.array([float(t["available_supply"]) for t in items])
    tp_q10, tp_q50, tp_q90, tp_prob = (
        np.array([float(getattr(p, f)) for p in resp.predictions]) for f in ("q10", "q50", "q90", "exceedance_prob")
    )

    # Baseline A: Trailing-28d warehouse heuristic
    tr28_mean = 0.5 * open_rows["prev_28d_units"].to_numpy(dtype=float)
    tr28_std = np.maximum(0.35 * tr28_mean, 10.0)
    tr28_prob = 1.0 - norm.cdf(avail_arr, loc=tr28_mean, scale=tr28_std)

    # Baseline B: LightGBM, tuned on the last 300 labelled rows (the most recent weeks)
    X_tr, X_te = agent.tabpfn._prep_lgbm_frames(wh_df.loc[train_mask, pf.feature_cols], open_rows[pf.feature_cols])
    y_tr = wh_df.loc[train_mask, "units_sold_14d"].to_numpy(dtype=float)
    cut = len(X_tr) - 300
    best = tune_lgbm(X_tr, y_tr, [(np.arange(cut), np.arange(cut, len(X_tr)))])
    lgb_med = LGBMRegressor(**best).fit(X_tr, y_tr).predict(X_te)
    lgb_q10, lgb_q90 = (
        LGBMRegressor(**{**best, "objective": "quantile"}, alpha=a).fit(X_tr, y_tr).predict(X_te) for a in (0.1, 0.9)
    )
    lgb_sigma = np.maximum((lgb_q90 - lgb_q10) / 2.563, 10.0)
    lgb_prob = 1.0 - norm.cdf(avail_arr, loc=lgb_med, scale=lgb_sigma)

    # Baseline C: Raw LLM (=COPILOT() batched column fill over the open SKU rows, 30 rows/batch)
    copilot_units: list[float] = []
    copilot_probs: list[float] = []
    open_compact = open_rows[
        ["sku", "item_name", "category", "unit_price_gbp", "stock_on_hand", "inbound_confirmed", "prev_14d_units", "prev_28d_units", "yoy_2010_window_units"]
    ].to_dict(orient="records")
    for start in range(0, len(open_compact), 30):
        chunk = open_compact[start : start + 30]
        sys_p = (
            "You simulate an LLM spreadsheet formula (=COPILOT) estimating pre-Christmas 14-day demand and stockout probability "
            "directly from the visible row numbers without fitting an ML model. Return ONLY valid JSON: "
            '{"estimates": [{"sku": "...", "demand_units": number, "stockout_prob": 0.0_to_1.0}]} matching every input sku in order.'
        )
        parsed, _, _ = agent.llm.complete_json(
            namespace="copilot_wh_batch_v1",
            system=sys_p,
            prompt=json.dumps({"rows": chunk}),
            timeout_s=90.0,
        )
        by_s = {str(e.get("sku")): e for e in (parsed.get("estimates") or []) if isinstance(e, dict)}
        for r in chunk:
            e = by_s.get(str(r["sku"]), {})
            copilot_units.append(float(e.get("demand_units") or (0.5 * r["prev_28d_units"])))
            copilot_probs.append(float(np.clip(float(e.get("stockout_prob") or 0.5), 0.001, 0.999)))

    cop_u = np.array(copilot_units)
    cop_p = np.array(copilot_probs)

    n_pos = int(y_true_out.sum())

    def score_arm(u_hat: np.ndarray, p_hat: np.ndarray, q10: np.ndarray | None = None, q90: np.ndarray | None = None) -> dict[str, Any]:
        top_idx = np.argsort(-p_hat)[:n_pos]
        cov = float(np.mean((y_true_units >= q10) & (y_true_units <= q90))) if (q10 is not None and q90 is not None) else None
        return {
            "demand_mae": round(float(mean_absolute_error(y_true_units, u_hat)), 2),
            "demand_rmse": round(float(np.sqrt(mean_squared_error(y_true_units, u_hat))), 2),
            "interval_80_coverage": round(cov, 4) if cov is not None else None,
            "stockout_roc_auc": round(float(roc_auc_score(y_true_out, p_hat)), 4),
            "stockout_pr_auc": round(float(average_precision_score(y_true_out, p_hat)), 4),
            "stockout_brier": round(float(brier_score_loss(y_true_out, p_hat)), 4),
            "stockouts_in_top_n": int(y_true_out[top_idx].sum()),
        }

    res = {
        "n_open_skus": len(items),
        "stock_levels": "simulated (UCI has no inventory)",
        "holdout_before_cutoff": resp.holdout.model_dump(),
        "n_true_stockouts": n_pos,
        "quarantined_columns": [f.column for f in pf.quarantined_leakage_cols],
        "arms": {
            "raw_llm_copilot": score_arm(cop_u, cop_p),
            "trailing_28d_rule": score_arm(tr28_mean, tr28_prob),
            "lightgbm_quantile": score_arm(lgb_med, lgb_prob, lgb_q10, lgb_q90),
            "tinsel_tabpfn4": score_arm(tp_q50, tp_prob, tp_q10, tp_q90),
        },
    }
    for k, m in res["arms"].items():
        print(f"  {k:<20} -> MAE={m['demand_mae']:>6.1f} | AUC={m['stockout_roc_auc']:.4f} | Brier={m['stockout_brier']:.4f} | Caught={m['stockouts_in_top_n']}/{n_pos}")
    return res


def evaluate_used_cars_zero_nan(
    cars_df: pd.DataFrame,
    agent: TinselAgent,
) -> dict[str, Any]:
    print("\n=== Fair prices ===")
    fcols = [c for c in cars_df.columns if c not in ("listing_id", "price_usd")]
    y = cars_df["price_usd"].to_numpy(dtype=float)
    n = len(cars_df)
    audit = RouteDecision(route="audit", reason="Benchmark", target_col="price_usd")

    def score(overrides: dict[int, dict[str, Any]] | None = None) -> dict[str, np.ndarray]:
        r = agent.ask(cars_df, "audit", focus_rows=list(range(n)), forced_route=audit, cell_overrides=overrides)
        assert r.backend_used == "tabpfn-4" and len(r.predictions) == n, r.summary_text
        return {f: np.array([getattr(p, f) for p in r.predictions]) for f in ("q10", "q50", "q90", "posterior_percentile")}

    tp = score()

    # Shift 128 listed prices by $5,500 and check whether the audit finds them. Only the cell is edited.
    rng = np.random.default_rng(20261210)
    planted = rng.choice(n, size=128, replace=False)
    y_shifted = y.copy()
    y_shifted[planted] = np.maximum(4_500.0, y[planted] + rng.choice([-1.0, 1.0], size=128) * 5_500.0)
    is_planted = np.isin(np.arange(n), planted).astype(int)
    tp_score = np.abs(score({int(i): {"price_usd": float(y_shifted[i])} for i in planted})["posterior_percentile"] - 0.5)

    # LightGBM on the same folds, tuned inside each training part
    folds = np.random.default_rng(42).permutation(n) % N_FOLDS
    lgb_pred, lgb_score = np.zeros(n), np.zeros(n)
    for k in range(N_FOLDS):
        tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        X_tr, X_va = agent.tabpfn._prep_lgbm_frames(cars_df.iloc[tr][fcols], cars_df.iloc[va][fcols])
        inner = list(KFold(3, shuffle=True, random_state=k).split(X_tr))
        model = LGBMRegressor(**tune_lgbm(X_tr, y[tr], inner)).fit(X_tr, y[tr])
        lgb_pred[va] = model.predict(X_va)
        lgb_score[va] = np.abs(y_shifted[va] - lgb_pred[va]) / np.std(y[tr] - model.predict(X_tr))

    # Raw LLM (=COPILOT() fair price guesses on a stratified 60-car evaluation slice)
    eval_slice_idx = np.linspace(0, len(cars_df) - 1, 60, dtype=int)
    cop_preds = []
    for start in range(0, len(eval_slice_idx), 30):
        sub_idx = eval_slice_idx[start : start + 30]
        rows_in = cars_df.iloc[sub_idx][["listing_id"] + fcols].to_dict(orient="records")
        sys_p = (
            "You simulate an LLM spreadsheet formula (=COPILOT) guessing fair used-car retail price_usd from vehicle attributes "
            "and 8 sample rows without fitting a regression model. Return ONLY valid JSON: "
            '{"estimates": [{"listing_id": "...", "fair_price_usd": number}]}'
        )
        parsed, _, _ = agent.llm.complete_json(
            namespace="copilot_cars_batch_v1",
            system=sys_p,
            prompt=json.dumps({"sample_context": cars_df.head(8).to_dict(orient="records"), "to_price": rows_in}),
            timeout_s=90.0,
        )
        by_id = {str(e.get("listing_id")): float(e.get("fair_price_usd") or 20000.0) for e in (parsed.get("estimates") or [])}
        for r in rows_in:
            cop_preds.append(by_id.get(str(r["listing_id"]), 20000.0))
    cop_arr = np.array(cop_preds)
    y_slice = y[eval_slice_idx]

    def arm(pred: np.ndarray, audit_score: np.ndarray) -> dict[str, float]:
        return {
            "mae_usd": round(float(mean_absolute_error(y, pred)), 2),
            "rmse_usd": round(float(np.sqrt(mean_squared_error(y, pred))), 2),
            "r2": round(float(r2_score(y, pred)), 4),
            "mispricing_audit_roc_auc": round(float(roc_auc_score(is_planted, audit_score)), 4),
            "mae_usd_same_60": round(float(mean_absolute_error(y_slice, pred[eval_slice_idx])), 2),
        }

    res = {
        "n_listings": n,
        "arms": {
            "raw_llm_60": {"mae_usd_same_60": round(float(mean_absolute_error(y_slice, cop_arr)), 2)},
            "lightgbm_tuned": arm(lgb_pred, lgb_score),
            "tinsel_tabpfn4": arm(tp["q50"], tp_score)
            | {"interval_80_coverage": round(float(np.mean((y >= tp["q10"]) & (y <= tp["q90"]))), 4)},
        },
    }
    for k, m in res["arms"].items():
        print(f"  {k:<16} -> {m}")
    return res


def backtest_stockouts(wh_df: pd.DataFrame, truth: dict[str, Any]) -> dict[str, Any]:
    """Replay the last seven two-week windows. Each forecast is trained only on the weeks before it."""
    print("\n=== Backtest over 7 windows ===")
    df = wh_df.copy()
    is_open = df["units_sold_14d"].isna()
    df.loc[is_open, "units_sold_14d"] = [truth["items"][s]["true_units_sold_14d"] for s in df.loc[is_open, "sku"].astype(str)]
    drop = {"sku", "period_start", "period_end", "period_month", "window_status", "stock_on_hand", "inbound_confirmed"}
    fcols = [c for c in df.columns if c not in drop | {"post_period_restock_audit", "units_sold_14d"}]
    starts = sorted(df["period_start"].unique())[-7:]
    engine = TabPFNEngine(use_disk_cache=False)

    early = df[df["period_start"] < starts[0]]
    X_early = engine._prep_lgbm_frames(early[fcols], early[fcols])[0]
    cut = len(early) - 300
    params = tune_lgbm(X_early, early["units_sold_14d"].to_numpy(), [(np.arange(cut), np.arange(cut, len(early)))])

    def one(start: str) -> list[dict[str, Any]]:
        tr, te = df[df["period_start"] < start], df[df["period_start"] == start]
        y, y_te = tr["units_sold_14d"].to_numpy(dtype=float), te["units_sold_14d"].to_numpy(dtype=float)
        stock = (te["stock_on_hand"] + te["inbound_confirmed"]).to_numpy(dtype=float)
        ran_out = y_te > stock
        X = model_frame(tr, fcols)
        est = engine._new_estimator("tabpfn4", "regression", kv_cache=False)
        _call_with_429_retry(est.fit, X, y)
        out = _call_with_429_retry(est.predict, model_frame(te, fcols, X), output_type="full", quantiles=[0.1, 0.5, 0.9])
        borders = np.asarray(out["borders"], dtype=float)
        dists = [compress_distribution(softmax(row), borders) for row in np.asarray(out["logits"], dtype=float)]
        X_l, X_te_l = engine._prep_lgbm_frames(tr[fcols], te[fcols])
        mid = LGBMRegressor(**params).fit(X_l, y).predict(X_te_l)
        lo, hi = (LGBMRegressor(**{**params, "objective": "quantile"}, alpha=a).fit(X_l, y).predict(X_te_l) for a in (0.1, 0.9))
        rule = 0.5 * te["prev_28d_units"].to_numpy(dtype=float)
        q10, q50, q90 = (np.array([np.interp(p, LEVELS, d) for d in dists]) for p in (0.1, 0.5, 0.9))
        arms = {
            "tabpfn4": (q50, np.array([1 - cdf_at(d, v) for d, v in zip(dists, stock)])),
            "lightgbm_tuned": (mid, 1 - norm.cdf(stock, mid, np.maximum((hi - lo) / 2.563, 10.0))),
            "rule_28d": (rule, 1 - norm.cdf(stock, rule, np.maximum(0.35 * rule, 10.0))),
        }
        return [
            {
                "window_start": start,
                "arm": arm,
                "demand_mae": round(float(np.abs(y_te - mu).mean()), 1),
                "stockout_roc_auc": round(float(roc_auc_score(ran_out, risk)), 4),
                "stockout_brier": round(float(brier_score_loss(ran_out, risk)), 4),
                "flagged": int((risk >= 0.5).sum()),
                "ran_out": int(ran_out.sum()),
                "interval_80_coverage": round(float(np.mean((y_te >= q10) & (y_te <= q90))), 3) if arm == "tabpfn4" else None,
            }
            for arm, (mu, risk) in arms.items()
        ]

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [r for part in pool.map(one, starts) for r in part]
    table = pd.DataFrame(rows)
    print(table.pivot(index="window_start", columns="arm", values="stockout_roc_auc").to_string())
    means = table.groupby("arm")[["demand_mae", "stockout_roc_auc", "stockout_brier"]].mean().round(4)
    print(means.to_string())
    return {"windows": rows, "mean_over_7": means.to_dict("index")}


def evaluate_houses(houses_df: pd.DataFrame, truth: dict[str, float], agent: TinselAgent) -> dict[str, Any]:
    """The 'own table' tab: 40 blanked prices, predicted from the other 460 rows."""
    rows = list(range(40))
    for q in ("What will this home sell for?", "Is the recorded central_air value plausible for this home?"):
        r = agent.ask(houses_df, q, table_name="House_Listings", focus_rows=rows)
        print(f"  houses: {q} -> {r.route.route} on {r.route.target_col}: {r.headline_value}")
        if r.route.target_col == "sale_price_usd":
            price = r
    y = np.array([truth[h] for h in houses_df["house_id"][:40]])
    pred = np.array([p.q50 for p in price.predictions])
    base = np.full(40, houses_df["sale_price_usd"].median())
    return {
        "n": 40,
        "mae_usd": round(float(mean_absolute_error(y, pred)), 0),
        "median_baseline_mae_usd": round(float(mean_absolute_error(y, base)), 0),
        "interval_80_coverage": round(float(np.mean([p.q10 <= t <= p.q90 for p, t in zip(price.predictions, y)])), 3),
    }


def evaluate_leakage_and_reactivity(
    wh_df: pd.DataFrame,
    cars_df: pd.DataFrame,
    agent: TinselAgent,
) -> dict[str, Any]:
    print("\n=== System checks ===")
    # 1. Natural leakage test on OpenML 42688 (Brazilian_houses: fire_insurance_(BRL) is a statutory function of rent_amount_(BRL)!)
    bh = fetch_openml(data_id=42688, as_frame=True, parser="auto").frame.head(1200).copy()
    bh_prof = profile_table(bh, "brazilian_houses")
    tr_m = pd.Series(bh.index < 1000, index=bh.index)
    pr_m = pd.Series(bh.index >= 1000, index=bh.index)
    bh_pf = run_preflight(bh, bh_prof, "rent_amount_(BRL)", tr_m, pr_m)
    caught_bh = [f.column for f in bh_pf.quarantined_leakage_cols]
    print("  Brazilian_houses natural statutory leakage quarantined:", caught_bh)

    # 2. Record the questions of the demo tabs, then time live edits
    open_idx = wh_df.index[wh_df["window_status"] == "OPEN_PRE_XMAS"].tolist()
    risk, fair = "Chance this item runs out before Dec 24", "Is this car overpriced compared to peers?"
    for df, name, q, rows in (
        (wh_df, "holiday_warehouse", risk, open_idx),
        (wh_df, "holiday_warehouse", "Predicted units_sold_14d for this item", open_idx),
        (wh_df, "holiday_warehouse", "Which 5 items are most likely to run out before Dec 24?", None),
        (cars_df, "used_cars_market", fair, list(range(120))),
        (cars_df, "used_cars_market", "Which 5 cars are most underpriced compared to peers?", None),
    ):
        r = agent.ask(df, q, table_name=name, focus_rows=rows)
        print(f"  recorded [{r.route.route}] {q} -> {r.headline_value} ({r.origin})")

    def edit(change: dict[str, Any]) -> tuple[float, str]:
        t = time.perf_counter()
        r = agent.ask(wh_df, risk, table_name="holiday_warehouse", focus_rows=[open_idx[0]], cell_overrides={open_idx[0]: change}, remember=False)
        return round((time.perf_counter() - t) * 1000.0), r.origin

    edit({"unit_price_gbp": 0.01})  # make sure the model is fitted
    stock_edit = [edit({"inbound_confirmed": 100 + i}) for i in range(5)]
    price_edit = [edit({"unit_price_gbp": 0.90 + i / 100}) for i in range(5)]
    assert {o for _, o in stock_edit} == {"stored"} and {o for _, o in price_edit} == {"live_kv"}
    print("  stock edits (ms):", stock_edit, "| price edits (ms):", price_edit)

    # 3. Check Official Prior Labs MCP endpoint reachability / status
    mcp_status: dict[str, Any] = {"endpoint": OfficialPriorLabsMCPBridge.ENDPOINT}
    try:
        tools = OfficialPriorLabsMCPBridge().list_remote_tools(timeout_s=10.0)
        mcp_status["reachable"] = True
        mcp_status["remote_tools"] = [t.get("name") for t in tools]
    except Exception as exc:
        mcp_status["reachable"] = False
        mcp_status["note"] = str(exc)[:160]
    print("  Official MCP bridge check:", mcp_status)

    return {
        "brazilian_houses_quarantined_cols": caught_bh,
        "stock_edit_median_ms": float(np.median([ms for ms, _ in stock_edit])),
        "price_edit_median_ms": float(np.median([ms for ms, _ in price_edit])),
        "official_mcp_bridge": mcp_status,
    }


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    wh_df = pd.read_csv(DATA_DIR / "holiday_warehouse.csv")
    truth = json.loads((DATA_DIR / "holiday_warehouse_truth.json").read_text())
    cars_df = pd.read_csv(DATA_DIR / "used_cars_market.csv")

    tok_start = get_monthly_usage_tokens()
    t0 = time.perf_counter()

    llm = LLMBridge()
    tabpfn = TabPFNEngine(backend="auto")
    agent = TinselAgent(llm=llm, tabpfn=tabpfn)

    houses_df = pd.read_csv(DATA_DIR / "house_listings.csv")
    houses_truth = json.loads((DATA_DIR / "house_listings_truth.json").read_text())

    # The parts are independent, so they run side by side; timings are taken afterwards on a quiet machine.
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {
            "routing_60": pool.submit(evaluate_60_query_routing, wh_df, cars_df, houses_df, BENCHMARK_60, llm),
            "routing_unseen_25": pool.submit(evaluate_60_query_routing, wh_df, cars_df, houses_df, UNSEEN_25, llm),
            "factual_lookups_10": pool.submit(evaluate_factual_lookups, wh_df, cars_df, agent),
            "warehouse_stockouts_120": pool.submit(evaluate_warehouse_stockouts, wh_df, truth, agent),
            "stockout_backtest_7": pool.submit(backtest_stockouts, wh_df, truth),
            "used_cars_804": pool.submit(evaluate_used_cars_zero_nan, cars_df, agent),
            "own_table_houses_40": pool.submit(evaluate_houses, houses_df, houses_truth, agent),
        }
        results = {name: job.result() for name, job in jobs.items()}
    results["system_checks"] = evaluate_leakage_and_reactivity(wh_df, cars_df, agent)

    tok_end = get_monthly_usage_tokens()
    total_tokens = (tok_end - tok_start) if (tok_start is not None and tok_end is not None) else None

    full_summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "llm_provider": llm.detect_provider(),
        "tabpfn_backend": tabpfn.resolve_backend(),
        "total_wall_seconds": round(time.perf_counter() - t0, 1),
        "total_tabpfn_tokens_spent": total_tokens,
        **results,
    }

    out_path = OUTPUTS_DIR / "benchmark_summary.json"
    out_path.write_text(json.dumps(full_summary, indent=2))
    print(f"\nSaved complete benchmark results to {out_path} (TabPFN tokens spent: {total_tokens})")


if __name__ == "__main__":
    main()
