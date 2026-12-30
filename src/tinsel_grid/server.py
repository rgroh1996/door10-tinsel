"""FastAPI backend for the Google Sheets add-on and the local browser demo."""

from __future__ import annotations

import io
import json
import os
import threading
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from tinsel_grid.agent import TinselAgent
from tinsel_grid.gsheets import GSheetsBridge, GSheetsFormulaRequest, GSheetsInspectRequest, clean_question
from tinsel_grid.llm import ROOT
from tinsel_grid.profiler import _json_safe_records, profile_table
from tinsel_grid.tabpfn_engine import ensure_tabpfn_token

APP_DIR = ROOT / "app"
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"


def prewarm() -> None:
    """Fit the warehouse model up front, so the first live edit does not wait for a cold fit."""
    if not ensure_tabpfn_token():
        print("🎄 No TABPFN_TOKEN: replaying recorded TabPFN-4 answers.", flush=True)
        return
    df = pd.read_csv(DATA_DIR / "holiday_warehouse.csv")
    row = len(df) - 1
    # An edited price has no stored answer, which forces the live fit.
    resp = _AGENT.ask(
        df,
        "Chance this item runs out before Dec 24",
        table_name="holiday_warehouse",
        focus_rows=[row],
        cell_overrides={row: {"unit_price_gbp": 0.01}},
        remember=False,
    )
    print(f"🎄 TabPFN-4 is warm: {resp.headline_value} ({resp.wall_ms / 1000:.0f} s)", flush=True)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    if os.environ.get("TINSEL_PREWARM") == "1":
        threading.Thread(target=prewarm, daemon=True).start()
    yield


app = FastAPI(title="=TINSEL() Predictive Spreadsheet", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
if APP_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(APP_DIR)), name="static")

_AGENT = TinselAgent()
_GSHEETS = GSheetsBridge(_AGENT)
_CUSTOM_SHEETS: dict[str, tuple[str, pd.DataFrame]] = {}


@lru_cache(maxsize=4)
def _read_demo_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def _load_builtin_sheets() -> dict[str, dict[str, Any]]:
    wh_path = DATA_DIR / "holiday_warehouse.csv"
    cars_path = DATA_DIR / "used_cars_market.csv"
    sheets: dict[str, dict[str, Any]] = {}

    if wh_path.exists():
        wh_df = _read_demo_csv(str(wh_path))
        # Put the 120 OPEN_PRE_XMAS rows at the top of the visible grid view index list for instant clarity,
        # while keeping the full 4,320-row table intact for DuckDB historical lookups & TabPFN-4 training!
        open_idx = wh_df.index[wh_df["window_status"] == "OPEN_PRE_XMAS"].tolist()
        sheets["holiday_warehouse"] = {
            "id": "holiday_warehouse",
            "title": "🎄 Gift Warehouse (UCI Online Retail II)",
            "subtitle": "4,200 past two-week sales records + 120 open items (26 Nov–9 Dec 2011). Sales are real, stock levels are simulated.",
            "df": wh_df,
            "default_view_indices": open_idx[:40],
            "has_ground_truth": (DATA_DIR / "holiday_warehouse_truth.json").exists(),
            "display_cols": [
                "sku",
                "item_name",
                "unit_price_gbp",
                "stock_on_hand",
                "inbound_confirmed",
                "units_sold_14d",
            ],
            "editable_cols": ["unit_price_gbp", "stock_on_hand", "inbound_confirmed", "prev_14d_units"],
            "preset_formulas": [
                {
                    "id": "wh_lookup_nov",
                    "label": "🔵 Lookup: Wooden items sold 12–25 Nov",
                    "formula": '=TINSEL("How many wooden items were sold from 12 to 25 November 2011?")',
                    "mode": "summary",
                },
                {
                    "id": "wh_compound_drag",
                    "label": "🟣 Drag-Fill: Stockout risk before Dec 24",
                    "formula": '=TINSEL("Chance this item runs out before Dec 24")',
                    "mode": "drag_column",
                },
                {
                    "id": "wh_predict_demand",
                    "label": "🟣 Drag-Fill: Expected 14-day demand",
                    "formula": '=TINSEL("Predicted units_sold_14d for this item")',
                    "mode": "drag_column",
                },
                {
                    "id": "wh_ambiguous",
                    "label": "🟠 Ambiguous: Are wooden toys doing well?",
                    "formula": '=TINSEL("Are wooden toys doing well?")',
                    "mode": "summary",
                },
                {
                    "id": "wh_oos",
                    "label": "🔴 Out-of-Scope: Customer NPS score?",
                    "formula": '=TINSEL("What is the customer satisfaction NPS score?")',
                    "mode": "summary",
                },
            ],
        }

    if cars_path.exists():
        cars_df = _read_demo_csv(str(cars_path))
        sheets["used_cars_market"] = {
            "id": "used_cars_market",
            "title": "🚗 Used Cars (Kelley Blue Book)",
            "subtitle": "804 real listings, every cell filled: nothing looks like a prediction task",
            "df": cars_df,
            "default_view_indices": list(range(min(35, len(cars_df)))),
            "has_ground_truth": False,
            "display_cols": ["listing_id", "make", "body_style", "cylinders", "mileage_mi", "leather_seats", "price_usd"],
            "editable_cols": ["cylinders", "mileage_mi", "leather_seats", "price_usd"],
            "preset_formulas": [
                {
                    "id": "car_lookup",
                    "label": "🔵 Lookup: Cheapest convertible < 30k mi",
                    "formula": '=TINSEL("Cheapest convertible under 30,000 miles")',
                    "mode": "summary",
                },
                {
                    "id": "car_audit_drag",
                    "label": "🟣 Drag-Fill: Is this car overpriced?",
                    "formula": '=TINSEL("Is this car overpriced compared to peers?")',
                    "mode": "drag_column",
                },
                {
                    "id": "car_ambiguous",
                    "label": "🟠 Ambiguous: Which cars are the best deals?",
                    "formula": '=TINSEL("Which cars are the best deals?")',
                    "mode": "summary",
                },
                {
                    "id": "car_oos",
                    "label": "🔴 Out-of-Scope: Best fuel economy in MPG?",
                    "formula": '=TINSEL("Which car has the best fuel economy in MPG?")',
                    "mode": "summary",
                },
            ],
        }

    houses_path = DATA_DIR / "house_listings.csv"
    if houses_path.exists():
        homes = _read_demo_csv(str(houses_path))
        sheets["House_Listings"] = {
            "id": "House_Listings",
            "title": "🏠 House Listings (Ames)",
            "subtitle": "500 real sales, 40 prices blanked. Tinsel has no built-in knowledge of this table.",
            "df": homes,
            "default_view_indices": list(range(40)),
            "has_ground_truth": False,
            "display_cols": ["house_id", "neighborhood", "year_built", "overall_quality", "living_area_sqft", "garage_cars", "sale_price_usd"],
            "editable_cols": ["overall_quality", "living_area_sqft", "garage_cars"],
            "preset_formulas": [
                {
                    "id": "home_price",
                    "label": "🟣 Drag-Fill: What will it sell for?",
                    "formula": '=TINSEL("What will this home sell for?")',
                    "mode": "drag_column",
                },
                {
                    "id": "home_lookup",
                    "label": "🔵 Lookup: Average price in NAmes",
                    "formula": '=TINSEL("What is the average sale_price_usd in the NAmes neighborhood?")',
                    "mode": "summary",
                },
            ],
        }

    for cid, (title, cdf) in _CUSTOM_SHEETS.items():
        sheets[cid] = {
            "id": cid,
            "title": f"📄 {title}",
            "subtitle": f"{len(cdf):,} rows × {len(cdf.columns)} columns (Uploaded workbook)",
            "df": cdf,
            "default_view_indices": list(range(min(40, len(cdf)))),
            "has_ground_truth": False,
            "display_cols": list(cdf.columns)[:14],
            "editable_cols": list(cdf.columns)[:14],
            "preset_formulas": [
                {
                    "id": "custom_count",
                    "label": "🔵 Lookup: Row count & summary",
                    "formula": '=TINSEL("How many rows are in this sheet?")',
                    "mode": "summary",
                }
            ],
        }

    return sheets


class EvalRequest(BaseModel):
    sheet_id: str
    formula: str
    focus_rows: list[int] | None = None
    cell_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    include_copilot: bool = False


class ExportRequest(BaseModel):
    sheet_id: str
    formula: str | None = None
    evaluated_cells: dict[str, str] = Field(default_factory=dict)
    audit_notes: list[str] = Field(default_factory=list)


@app.get("/")
def serve_index():
    idx = APP_DIR / "index.html"
    if not idx.exists():
        return {"message": "The =TINSEL() API is running."}
    return FileResponse(str(idx))


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    bench_file = OUTPUTS_DIR / "benchmark_summary.json"
    bench = json.loads(bench_file.read_text()) if bench_file.exists() else None
    return {
        "live_tabpfn_configured": bool(ensure_tabpfn_token()),
        "llm_provider": _AGENT.llm.detect_provider() or "recorded_cache+deterministic",
        "benchmark_summary": bench,
    }


@app.get("/api/workbooks")
def list_workbooks() -> dict[str, Any]:
    sheets = _load_builtin_sheets()
    return {
        "workbooks": [
            {
                "id": s["id"],
                "title": s["title"],
                "subtitle": s["subtitle"],
                "n_rows": len(s["df"]),
                "n_cols": len(s["df"].columns),
                "has_ground_truth": s["has_ground_truth"],
                "preset_formulas": s["preset_formulas"],
            }
            for s in sheets.values()
        ]
    }


@app.get("/api/workbook/{sheet_id}")
def get_workbook(sheet_id: str, show_all: bool = False, reveal_truth: bool = False) -> dict[str, Any]:
    sheets = _load_builtin_sheets()
    if sheet_id not in sheets:
        raise HTTPException(status_code=404, detail=f"Unknown sheet_id: {sheet_id}")
    s = sheets[sheet_id]
    df: pd.DataFrame = s["df"]
    prof = profile_table(df, name=sheet_id)

    indices = list(range(min(250, len(df)))) if show_all else s["default_view_indices"]
    sub = df.iloc[indices][s["display_cols"]].copy()
    records = _json_safe_records(sub)
    for rec, r_idx in zip(records, indices):
        rec["_row_index"] = int(r_idx)

    truth_payload = None
    if reveal_truth and sheet_id == "holiday_warehouse":
        tfile = DATA_DIR / "holiday_warehouse_truth.json"
        if tfile.exists():
            truth_payload = json.loads(tfile.read_text())

    return {
        "id": s["id"],
        "title": s["title"],
        "subtitle": s["subtitle"],
        "n_total_rows": len(df),
        "display_cols": s["display_cols"],
        "editable_cols": s["editable_cols"],
        "preset_formulas": s["preset_formulas"],
        "has_ground_truth": s["has_ground_truth"],
        "profile": prof.to_prompt_dict(),
        "rows": records,
        "ground_truth": truth_payload,
    }


@app.post("/api/evaluate")
def evaluate_formula(req: EvalRequest) -> dict[str, Any]:
    sheets = _load_builtin_sheets()
    if req.sheet_id not in sheets:
        raise HTTPException(status_code=404, detail=f"Unknown sheet_id: {req.sheet_id}")
    df = sheets[req.sheet_id]["df"]

    q = clean_question(req.formula)
    if not q:
        raise HTTPException(status_code=400, detail="Empty formula prompt.")

    int_overrides = {int(k): dict(v) for k, v in (req.cell_overrides or {}).items()}
    resp = _AGENT.ask(
        df,
        q,
        table_name=req.sheet_id,
        focus_rows=req.focus_rows,
        cell_overrides=int_overrides or None,
    )
    out = resp.model_dump()
    if req.include_copilot:
        out["raw_copilot"] = _AGENT.simulate_raw_copilot(df, q, focus_rows=req.focus_rows)
    return out


@app.post("/api/upload")
async def upload_sheet(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Upload exceeds 15 MB limit.")
    fname = file.filename or "uploaded.csv"
    try:
        if fname.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(raw))
        else:
            df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse tabular file: {exc}") from exc

    cid = f"upload_{uuid.uuid4().hex[:8]}"
    _CUSTOM_SHEETS[cid] = (Path(fname).stem, df)
    return {"sheet_id": cid, "title": Path(fname).stem, "n_rows": len(df), "n_cols": len(df.columns)}


@app.post("/api/export_xlsx")
def export_xlsx(req: ExportRequest):
    sheets = _load_builtin_sheets()
    if req.sheet_id not in sheets:
        raise HTTPException(status_code=404, detail=f"Unknown sheet_id: {req.sheet_id}")
    s = sheets[req.sheet_id]
    df = s["df"].iloc[s["default_view_indices"]][s["display_cols"]].copy()
    if req.evaluated_cells:
        col_title = req.formula or "=TINSEL()"
        df[col_title] = [req.evaluated_cells.get(str(idx), "") for idx in s["default_view_indices"]]

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Tinsel_Sheet", index=False)
        audit_df = pd.DataFrame(
            {"Audit_Log": req.audit_notes or ["Generated by =TINSEL() (DuckDB + TabPFN-4)"]}
        )
        audit_df.to_excel(writer, sheet_name="Tinsel_Audit_Receipt", index=False)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{req.sheet_id}_tinsel.xlsx"'},
    )


@app.post("/api/gsheets/formula")
def gsheets_formula(req: GSheetsFormulaRequest) -> dict[str, Any]:
    """Called by `=TINSEL()` and `=COPILOT_RAW()` cells."""
    return _GSHEETS.evaluate_formula(req)


@app.post("/api/gsheets/inspect")
def gsheets_inspect(req: GSheetsInspectRequest) -> dict[str, Any]:
    """Called by the inspector sidebar."""
    return _GSHEETS.inspect_for_sidebar(req)


@app.get("/api/gsheets/truth")
def gsheets_truth(table: Literal["holiday_warehouse", "house_listings"] = "holiday_warehouse") -> dict[str, Any]:
    """Held-out outcomes for the "Reveal actual outcomes" menu item. The model never sees them."""
    tfile = DATA_DIR / f"{table}_truth.json"
    if not tfile.exists():
        raise HTTPException(status_code=404, detail="No held-out outcomes for this table.")
    return json.loads(tfile.read_text())


def main() -> None:
    uvicorn.run("tinsel_grid.server:app", host="127.0.0.1", port=8780, reload=False)


if __name__ == "__main__":
    main()
