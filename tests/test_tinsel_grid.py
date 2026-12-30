"""Offline, zero-API-key test suite verifying =TINSEL()'s SQL sandbox, leakage firewall,
BarDistribution CDF calculus, 5-route epistemic router, zero-NaN out-of-context isolation,
FastAPI spreadsheet endpoints, XLSX export, and MCP tool layer.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tinsel_grid.agent import TinselAgent
from tinsel_grid.llm import ROOT, LLMBridge
from tinsel_grid.mcp_server import evaluate_tinsel_cell, execute_sql_lookup, inspect_workbook, route_formula
from tinsel_grid.preflight import run_preflight
from tinsel_grid.profiler import profile_table
from tinsel_grid.router import deterministic_route, naive_nan_date_route
from tinsel_grid.server import app
from tinsel_grid.sql_engine import UnsafeSQLError, execute_readonly_sql, validate_readonly_select
from tinsel_grid.tabpfn_engine import TabPFNEngine, bar_distribution_cdf


def test_readonly_sql_sandbox_blocks_mutations_and_file_reads():
    df = pd.DataFrame({"sku": ["A", "B"], "units": [10, 25]})
    res = execute_readonly_sql(df, "SELECT SUM(units) AS total FROM sheet")
    assert res.scalar_value == 35
    assert res.formatted_value == "35"

    for bad_sql in [
        "DROP TABLE sheet",
        "DELETE FROM sheet WHERE units = 10",
        "SELECT * FROM sheet; DROP TABLE sheet",
        "COPY sheet TO '/tmp/leak.csv'",
        "SELECT * FROM read_csv('/etc/passwd')",
        "ATTACH ':memory:' AS db2",
    ]:
        with pytest.raises(UnsafeSQLError):
            validate_readonly_select(bad_sql)


def test_bar_distribution_cdf_exact_piecewise_interpolation():
    borders = np.array([0.0, 10.0, 20.0, 40.0])
    probs = np.array([0.20, 0.50, 0.30])
    assert bar_distribution_cdf(probs, borders, -5.0) == pytest.approx(0.0)
    assert bar_distribution_cdf(probs, borders, 0.0) == pytest.approx(0.0)
    assert bar_distribution_cdf(probs, borders, 5.0) == pytest.approx(0.10)
    assert bar_distribution_cdf(probs, borders, 10.0) == pytest.approx(0.20)
    assert bar_distribution_cdf(probs, borders, 15.0) == pytest.approx(0.45)
    assert bar_distribution_cdf(probs, borders, 30.0) == pytest.approx(0.85)
    assert bar_distribution_cdf(probs, borders, 50.0) == pytest.approx(1.0)


def test_preflight_quarantines_post_outcome_and_statistical_twin_leakage():
    rng = np.random.default_rng(7)
    n = 120
    x1 = rng.normal(50, 10, size=n)
    y = 2.5 * x1 + rng.normal(0, 8, size=n)
    df = pd.DataFrame(
        {
            "sku": [f"SKU-{i:04d}" for i in range(n)],
            "feature_clean": x1,
            "post_audit_flag": ["OK"] * 100 + [None] * 20,
            "twin_leak": y * 1.0001,  # near-deterministic statistical twin (R^2 > 0.999)
            "target_demand": list(y[:100]) + [np.nan] * 20,
        }
    )
    prof = profile_table(df, "test_leak")
    tr_mask = df["target_demand"].notna()
    pr_mask = df["target_demand"].isna()
    pf = run_preflight(df, prof, "target_demand", tr_mask, pr_mask)

    assert pf.ok
    assert "sku" in pf.dropped_id_cols
    q_cols = {f.column for f in pf.quarantined_leakage_cols}
    assert "post_audit_flag" in q_cols
    assert "twin_leak" in q_cols
    assert pf.feature_cols == ["feature_clean"]


def test_epistemic_router_beats_naive_on_zero_nan_and_compound():
    cars_path = ROOT / "data" / "used_cars_market.csv"
    wh_path = ROOT / "data" / "holiday_warehouse.csv"
    assert cars_path.exists() and wh_path.exists()

    cars = pd.read_csv(cars_path)
    wh = pd.read_csv(wh_path)
    cars_prof = profile_table(cars, "used_cars_market")
    wh_prof = profile_table(wh, "holiday_warehouse")

    # Zero-NaN fair-value question: naive router misroutes to lookup because there are 0 NaNs & 0 future words!
    q_audit = "Is listing KBB-0001 overpriced compared to similar cars?"
    assert naive_nan_date_route(cars, cars_prof, q_audit) == "lookup"
    assert deterministic_route(cars, cars_prof, q_audit).route == "audit"

    # Compound stockout question
    q_comp = "Which 5 items are most likely to run out before Dec 24?"
    assert deterministic_route(wh, wh_prof, q_comp).route == "compound"

    # Ambiguous & Out-of-scope
    assert deterministic_route(cars, cars_prof, "Which cars are the best deals?").route == "ambiguous"
    assert deterministic_route(cars, cars_prof, "Which car has the best fuel economy in MPG?").route == "out_of_scope"


def test_agent_offline_end_to_end_and_live_cell_edit_reactivity():
    wh = pd.read_csv(ROOT / "data" / "holiday_warehouse.csv")
    cars = pd.read_csv(ROOT / "data" / "used_cars_market.csv")

    llm = LLMBridge(provider="none", use_cache=False, allow_live=False)
    engine = TabPFNEngine(backend="surrogate", use_disk_cache=False)
    agent = TinselAgent(llm=llm, tabpfn=engine)

    # 1. Exact lookup
    r_look = agent.ask(wh, "How many wooden items were sold in November 2011?")
    assert r_look.route.route == "lookup"
    assert r_look.tokens_used == 0

    # 2. Compound stockout + live inbound stock edit lowers stockout probability!
    open_row = int(wh.index[wh["window_status"] == "OPEN_PRE_XMAS"][0])
    r_base = agent.ask(wh, "Chance this item runs out before Dec 24", focus_rows=[open_row])
    r_more_stock = agent.ask(
        wh,
        "Chance this item runs out before Dec 24",
        focus_rows=[open_row],
        cell_overrides={open_row: {"inbound_confirmed": 5000}},
    )
    assert r_base.route.route == "compound"
    assert r_more_stock.origin == "stored"  # a stock edit is arithmetic on the stored distribution
    assert (r_more_stock.predictions[0].exceedance_prob or 0.0) < (r_base.predictions[0].exceedance_prob or 1.0)

    # 3. Zero-NaN audit holds queried row out of context
    r_car = agent.ask(cars, "Is this car overpriced compared to peers?", focus_rows=[0])
    assert r_car.route.route == "audit"
    assert r_car.predictions[0].observed_value == pytest.approx(float(cars.loc[0, "price_usd"]))


def test_fastapi_spreadsheet_and_mcp_tools():
    client = TestClient(app)
    r_wb = client.get("/api/workbooks")
    assert r_wb.status_code == 200
    ids = [w["id"] for w in r_wb.json()["workbooks"]]
    assert "holiday_warehouse" in ids and "used_cars_market" in ids

    r_sheet = client.get("/api/workbook/holiday_warehouse?reveal_truth=true")
    assert r_sheet.status_code == 200
    assert 25 <= r_sheet.json()["ground_truth"]["n_true_stockouts"] <= 50

    r_xlsx = client.post(
        "/api/export_xlsx",
        json={"sheet_id": "used_cars_market", "formula": '=TINSEL("Is this car overpriced?")', "evaluated_cells": {"0": "FAIR"}},
    )
    assert r_xlsx.status_code == 200
    parsed_xls = pd.ExcelFile(io.BytesIO(r_xlsx.content))
    assert "Tinsel_Sheet" in parsed_xls.sheet_names
    assert "Tinsel_Audit_Receipt" in parsed_xls.sheet_names

    # MCP tools direct contract check
    wh_file = str(ROOT / "data" / "holiday_warehouse.csv")
    prof = inspect_workbook(wh_file)
    assert prof["n_rows"] == 4320
    rt = route_formula(wh_file, "How many wooden items were sold in November 2011?")
    assert rt["route"] == "lookup"
    sq = execute_sql_lookup(wh_file, "SELECT COUNT(*) AS n FROM sheet WHERE window_status = 'OPEN_PRE_XMAS'")
    assert sq["rows"][0]["n"] == 120
    ev = evaluate_tinsel_cell(wh_file, "What is the customer satisfaction NPS score?")
    assert ev["status_code"] == "#NO_DATA!"


def test_google_sheets_custom_function_and_sidebar_endpoints():
    client = TestClient(app)

    # 1. Sheet-wide lookup from Google Sheets =TINSEL("...")
    r1 = client.post(
        "/api/gsheets/formula",
        json={
            "question": "How many wooden items were sold in November 2011?",
            "sheet_name": "Holiday_Warehouse",
            "headers": ["sku", "item_name", "category", "unit_price_gbp", "stock_on_hand", "inbound_confirmed"],
            "target_rows": [],
            "mode": "tinsel",
        },
    )
    assert r1.status_code == 200
    assert r1.json()["values"] == [[14052]]  # a real number, so =TINSEL(...)*2 works

    # 2. Multi-row spill formula =TINSEL("Chance each item runs out before Dec 24", A2:F4, TRUE)
    r2 = client.post(
        "/api/gsheets/formula",
        json={
            "question": "Chance each item runs out before Dec 24",
            "sheet_name": "Holiday_Warehouse",
            "headers": ["sku", "item_name", "category", "unit_price_gbp", "stock_on_hand", "inbound_confirmed"],
            "target_rows": [
                ["16014", "SMALL CHINESE STYLE SCISSOR", "Home & Lantern Gifts", 0.42, 1334, 0],
                ["17003", "BROCADE RING PURSE", "Home & Lantern Gifts", 0.39, 560, 0],
            ],
            "spill_columns": True,
            "mode": "tinsel",
        },
    )
    assert r2.status_code == 200
    vals2 = r2.json()["values"]
    assert len(vals2) == 2 and len(vals2[0]) == 3

    # 3. Live Google Sheets cell edit on inbound_confirmed triggers delta badge!
    r3 = client.post(
        "/api/gsheets/formula",
        json={
            "question": "Chance each item runs out before Dec 24",
            "sheet_name": "Holiday_Warehouse",
            "headers": ["sku", "item_name", "category", "unit_price_gbp", "stock_on_hand", "inbound_confirmed"],
            "target_rows": [
                ["17003", "BROCADE RING PURSE", "Home & Lantern Gifts", 0.39, 560, 1500],
            ],
            "mode": "tinsel",
        },
    )
    assert r3.status_code == 200
    assert "▼" in r3.json()["values"][0][0]

    # 4. Arbitrary custom user tab in Google Sheets + Sidebar inspect
    r4 = client.post(
        "/api/gsheets/formula",
        json={
            "question": "How many rows are in this sheet?",
            "sheet_name": "My_Custom_Tab",
            "headers": ["product", "qty"],
            "target_rows": [],
            "full_sheet_values": [["product", "qty"], ["Train", 12], ["Bear", 19], ["Puzzle", 8]],
        },
    )
    assert r4.json()["values"] == [[3]]

    r_insp = client.post(
        "/api/gsheets/inspect",
        json={
            "sheet_name": "Holiday_Warehouse",
            "headers": ["sku", "item_name", "category", "unit_price_gbp", "stock_on_hand", "inbound_confirmed"],
            "active_row": ["17003", "BROCADE RING PURSE", "Home & Lantern Gifts", 0.39, 560, 0],
        },
    )
    assert r_insp.status_code == 200
    assert "response" in r_insp.json()

