"""One test per bug that once produced a wrong or misleading cell."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from tinsel_grid.agent import TinselAgent
from tinsel_grid.gsheets import GSheetsBridge, GSheetsFormulaRequest, GSheetsInspectRequest
from tinsel_grid.llm import ROOT, LLMBridge
from tinsel_grid.models import RouteDecision
from tinsel_grid.sql_engine import UnsafeSQLError, execute_readonly_sql, validate_readonly_select
from tinsel_grid.tabpfn_engine import LEVELS, TabPFNEngine, _ordinal, cdf_at, compress_distribution

WH = pd.read_csv(ROOT / "data/holiday_warehouse.csv")
CARS = pd.read_csv(ROOT / "data/used_cars_market.csv")
HOUSES = pd.read_csv(ROOT / "data/house_listings.csv")
WH_COLS = ["sku", "item_name", "category", "unit_price_gbp", "stock_on_hand", "inbound_confirmed"]
OPEN = WH[WH.window_status == "OPEN_PRE_XMAS"]
RISK = "Chance this item runs out before Dec 24"
FAIR = "Is this car overpriced compared to peers?"


def make_agent() -> TinselAgent:
    llm = LLMBridge(provider="none", cache_path=None)
    return TinselAgent(llm=llm, tabpfn=TabPFNEngine(backend="surrogate", use_disk_cache=False))


@pytest.fixture(scope="module")
def agent() -> TinselAgent:
    return make_agent()


@pytest.fixture(scope="module")
def bridge(agent) -> GSheetsBridge:
    return GSheetsBridge(agent)


def rows_of(df: pd.DataFrame) -> list[list]:
    return [[None if pd.isna(v) else v for v in r] for r in df.values.tolist()]


def ask_sheet(bridge, question, rows=(), headers=WH_COLS, name="Holiday_Warehouse", **kw):
    req = GSheetsFormulaRequest(question=question, sheet_name=name, headers=headers, target_rows=list(rows), **kw)
    return bridge.evaluate_formula(req)["values"]


def test_editing_the_listed_price_changes_the_verdict(agent):
    before = agent.ask(CARS, FAIR, focus_rows=[2]).predictions[0]
    after = agent.ask(CARS, FAIR, focus_rows=[2], cell_overrides={2: {"price_usd": 60000}}).predictions[0]
    assert after.observed_value == 60000 and after.verdict_badge == "OVERPRICED"
    assert after.q50 == before.q50  # the car's own price never influences its fair value


def test_dragging_an_audit_over_many_cars_needs_five_models_not_one_per_car():
    a = make_agent()
    for i in range(25):
        a.ask(CARS, FAIR, focus_rows=[i])
    assert len(a.tabpfn._models) == 5


def test_an_audited_row_is_never_in_its_own_training_data():
    a = make_agent()
    seen = []
    original = a.tabpfn._get_model

    def spy(key, backend, task, train_df, y, fcols):
        seen.append((key.split("@")[1], set(train_df.index)))
        return original(key, backend, task, train_df, y, fcols)

    a.tabpfn._get_model = spy
    a.ask(CARS, FAIR, focus_rows=[7])
    assert len(seen) == 1 and 7 not in seen[0][1] and len(seen[0][1]) > 600


def test_answers_follow_the_sheet_order_and_skip_blank_rows(agent):
    rows = rows_of(OPEN[WH_COLS].head(3))
    fwd = ask_sheet(GSheetsBridge(agent), RISK, rows)
    assert ask_sheet(GSheetsBridge(agent), RISK, rows[::-1]) == fwd[::-1]
    gap = ask_sheet(GSheetsBridge(agent), RISK, [rows[0], [""] * 6, rows[2]])
    assert gap == [fwd[0], [""], fwd[2]]


def test_thirty_edited_cells_share_a_few_model_calls():
    a = make_agent()
    b = GSheetsBridge(a)
    calls = []
    original = a.ask
    a.ask = lambda *args, **kw: calls.append(kw["focus_rows"]) or original(*args, **kw)
    rows = rows_of(OPEN[WH_COLS].head(30))
    for r in rows:
        r[4] = r[4] * 2 + 1  # every row has its own edited stock
    with ThreadPoolExecutor(30) as pool:
        together = list(pool.map(lambda r: ask_sheet(b, RISK, [r])[0][0], rows))
    alone = GSheetsBridge(a)
    assert len(calls) <= 5
    assert together == [ask_sheet(alone, RISK, [r])[0][0] for r in rows]


def test_same_row_with_two_different_edits_gets_two_answers():
    b = GSheetsBridge(make_agent())
    row = rows_of(OPEN[WH_COLS].head(1))[0]
    variants = [[*row[:4], stock, row[5]] for stock in (0, 100_000)] * 5
    with ThreadPoolExecutor(10) as pool:
        cells = list(pool.map(lambda r: ask_sheet(b, RISK, [r])[0][0], variants))
    assert all("has 0" not in c for c in cells[1::2]) and all("100,00" not in c for c in cells[0::2])


def test_cheapest_shows_the_price():
    r = execute_readonly_sql(CARS, "SELECT * FROM sheet WHERE body_style='Convertible' ORDER BY price_usd LIMIT 1")
    assert "price_usd" in r.formatted_value


def test_forecast_says_when_the_data_ends_before_the_asked_date(agent):
    r = agent.ask(WH, RISK, focus_rows=[int(OPEN.index[0])])
    assert any("09 Dec 2011" in w for w in r.warning_triangles)
    r = agent.ask(WH, "Predicted units_sold_14d for this item", focus_rows=[int(OPEN.index[0])])
    assert not any("09 Dec" in w for w in r.warning_triangles)


def test_unknown_item_is_reported(bridge):
    assert ask_sheet(bridge, RISK, [["NOPE", "x", "y", 1, 2, 3]]) == [["#ROW_NOT_FOUND!"]]


def test_ranking_names_the_items(bridge):
    cells = ask_sheet(bridge, "Which 5 items are most likely to run out before Dec 24?")
    names = set(OPEN.item_name)
    assert len(cells) == 5 and all(any(n in c[0] for n in names) for c in cells)


def test_sidebar_shows_the_same_answer_as_the_cell(bridge):
    q = "How many wooden items were sold from 12 to 25 November 2011?"
    cell = ask_sheet(bridge, q)[0][0]
    row = rows_of(OPEN[WH_COLS].head(1))[0]
    snap = bridge.inspect_for_sidebar(
        GSheetsInspectRequest(sheet_name="Holiday_Warehouse", question=q, headers=WH_COLS, active_row=row)
    )
    assert snap["response"]["scalar_value"] == cell == 14052


def test_sidebar_tells_tinsel_and_copilot_raw_cells_apart(bridge):
    q = "How many wooden items were sold from 12 to 25 November 2011?"
    ask = {"question": q, "sheet_name": "Holiday_Warehouse", "headers": WH_COLS}
    for mode in ("tinsel", "copilot_raw"):
        bridge.evaluate_formula(GSheetsFormulaRequest(**ask, mode=mode))
    assert "response" in bridge.inspect_for_sidebar(GSheetsInspectRequest(**ask))
    assert "raw_copilot" in bridge.inspect_for_sidebar(GSheetsInspectRequest(**ask, mode="copilot_raw"))


def test_sidebar_explains_a_cell_inside_a_filled_block(bridge):
    rows = rows_of(OPEN[WH_COLS].head(4))
    ask_sheet(bridge, RISK, rows)
    snap = bridge.inspect_for_sidebar(
        GSheetsInspectRequest(sheet_name="Holiday_Warehouse", headers=WH_COLS, active_row=[*rows[2], "cell text"])
    )
    assert snap["selected_prediction"]["entity_label"] == rows[2][1]


def test_own_table_with_repeating_first_column_and_a_misleading_name(agent):
    table = pd.DataFrame({"team": ["A", "B"] * 30, "x": range(60), "score": [2.0 * i + 1 for i in range(60)]})
    table.loc[:3, "score"] = np.nan
    values = [list(table), *rows_of(table)]
    sheet = GSheetsBridge(agent)._resolve("Scorecard", values[0], values[1:4], values)
    assert sheet.table_id == "Scorecard" and sheet.rows == [0, 1, 2]


def test_own_table_end_to_end(agent):
    head = HOUSES.head(140)
    values = [list(head), *rows_of(head)]
    cells = ask_sheet(GSheetsBridge(agent), "Predict sale_price_usd for this home", values[1:4], list(head), "Homes", full_sheet_values=values)
    assert len(cells) == 3 and all("$" in c[0] for c in cells)


def test_small_tables_work(agent):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"product": [f"p{i}" for i in range(24)], "size": rng.normal(10, 2, 24)})
    df["price/unit"] = df["size"] * 5 + rng.normal(0, 1, 24)
    df.loc[20:, "price/unit"] = np.nan
    r = agent.ask(df, "Predict price/unit for the missing values")
    assert len(r.predictions) == 4 and r.preflight.target_col == "price/unit"


def test_text_target_is_classified(agent):
    r = agent.ask(HOUSES, "x", focus_rows=[60], forced_route=RouteDecision(route="predict", reason="", target_col="central_air", task_type="regression"))
    assert r.preflight.task_type == "classification" and "Yes" in r.headline_value


def test_sql_accepts_keywords_inside_text_but_not_as_commands():
    validate_readonly_select("SELECT SUM(units_sold_14d) FROM sheet WHERE item_name LIKE '%SET OF%; x'")
    with pytest.raises(UnsafeSQLError):
        validate_readonly_select("SELECT 'a'; SET threads=1")
    assert execute_readonly_sql(CARS, "SELECT AVG(price_usd) FROM sheet WHERE make='Ferrari'").formatted_value == "No matching data"


def test_row_filter_cannot_read_files(agent):
    evil = "price_usd > 0 AND (SELECT count(*) FROM read_text('/etc/hosts')) > 0"
    r = agent.ask(CARS, "x", forced_route=RouteDecision(route="audit", reason="", target_col="price_usd", row_filter_sql=evil))
    assert any("filter could not be applied" in w for w in r.warning_triangles)


def test_filter_without_matches_does_not_fall_back_to_all_rows(agent):
    r = agent.ask(CARS, "x", forced_route=RouteDecision(route="audit", reason="", target_col="price_usd", row_filter_sql="make = 'Ferrari'"))
    assert r.status_code == "#EMPTY_QUERY!"


def test_broken_sql_fails_visibly(agent):
    r = agent.ask(CARS, "x", forced_route=RouteDecision(route="lookup", reason="", sql_query="SELECT nope FROM sheet"))
    assert r.status_code == "#SQL_ERROR!"


def test_offline_rules_admit_what_they_do_not_understand(agent):
    assert agent.ask(HOUSES, "Who is the tallest supplier?").status_code == "#NO_DATA!"


def test_stand_in_model_is_never_labelled_tabpfn(agent, bridge):
    r = agent.ask(CARS, FAIR, focus_rows=[1])
    assert "TABPFN" not in r.badge and "LIGHTGBM" in r.badge and "TabPFN-4 (" not in r.preflight.model_version
    assert "LightGBM" in ask_sheet(bridge, RISK, rows_of(OPEN[WH_COLS].head(1)))[0][0]


def test_hypothetical_item_is_not_named_after_a_real_one(agent):
    d = RouteDecision(route="predict", reason="", target_col="price_usd", what_if_overrides={"make": "Saab", "mileage_mi": 18000})
    r = agent.ask(CARS, "x", forced_route=d)
    assert r.predictions[0].entity_label == "Hypothetical row"
    assert any("typical values" in w for w in r.warning_triangles)


def test_range_risk_and_percentile_come_from_one_distribution(agent):
    p = agent.ask(WH, RISK, focus_rows=[int(OPEN.index[0])]).predictions[0]
    at_q90 = agent.ask(WH, RISK, focus_rows=[p.row_index], cell_overrides={p.row_index: {"stock_on_hand": p.q90, "inbound_confirmed": 0}})
    assert at_q90.predictions[0].exceedance_prob == pytest.approx(0.10, abs=0.01)


def test_compressed_distribution_keeps_the_probabilities():
    rng = np.random.default_rng(1)
    probs = rng.dirichlet(np.full(4992, 0.3))
    borders = np.linspace(-50, 900, 4993)
    xs = compress_distribution(probs, borders)
    cum = np.concatenate([[0], np.cumsum(probs)])
    for v in (0, 120, 400, 777):
        assert cdf_at(xs, v) == pytest.approx(np.interp(v, borders, cum), abs=0.004)
    assert len(xs) == len(LEVELS)


def test_ordinals():
    assert [_ordinal(n) for n in (1, 2, 3, 11, 22, 93)] == ["1st", "2nd", "3rd", "11th", "22nd", "93rd"]
