"""Build the .xlsx to upload as a Google Sheet: gift warehouse, used cars, house listings and a setup tab."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from tinsel_grid.llm import ROOT

DATA_DIR = ROOT / "data"
OUT_XLSX = ROOT / "outputs" / "Tinsel_TabPFN4_GoogleSheet.xlsx"

NAVY_FILL = PatternFill("solid", fgColor="101075")
PURPLE_FILL = PatternFill("solid", fgColor="EDE9FE")
ROSE_FILL = PatternFill("solid", fgColor="FFE4E6")
EDIT_FILL = PatternFill("solid", fgColor="FEF9C3")
SUBTLE_FILL = PatternFill("solid", fgColor="F8FAFC")
CARD_HEADER_FILL = PatternFill("solid", fgColor="312E81")

WHITE_BOLD = Font(name="Arial", size=10, bold=True, color="FFFFFF")
PURPLE_BOLD = Font(name="Arial", size=10, bold=True, color="5B21B6")
ROSE_BOLD = Font(name="Arial", size=10, bold=True, color="9F1239")
BODY_FONT = Font(name="Arial", size=10, color="0F172A")
MONO_FONT = Font(name="Courier New", size=10, bold=True, color="1E1B4B")
THIN_BORDER = Border(
    left=Side(style="thin", color="E2E8F0"),
    right=Side(style="thin", color="E2E8F0"),
    top=Side(style="thin", color="E2E8F0"),
    bottom=Side(style="thin", color="E2E8F0"),
)


def _style_sheet_table(ws, df: pd.DataFrame, editable_cols: set[str], widths: dict[str, int], demo_formulas: list[tuple[str, str]]) -> None:
    ws.views.sheetView[0].showGridLines = True
    ws.freeze_panes = "A2"

    cols = list(df.columns)
    n_cols = len(cols)

    # Header row
    for c_idx, col_name in enumerate(cols, start=1):
        cell = ws.cell(row=1, column=c_idx, value=col_name)
        cell.fill = NAVY_FILL
        cell.font = WHITE_BOLD
        cell.alignment = Alignment(horizontal="center" if c_idx > 2 else "left", vertical="center")
        ws.column_dimensions[get_column_letter(c_idx)].width = widths.get(col_name, 15)

    # Two output columns next to the table. The headers must not start with "=": that would be a formula.
    k_col = n_cols + 1
    l_col = n_cols + 2
    c_k = ws.cell(row=1, column=k_col, value="Tinsel answer")
    c_k.fill = PURPLE_FILL
    c_k.font = PURPLE_BOLD
    ws.column_dimensions[get_column_letter(k_col)].width = 44

    c_l = ws.cell(row=1, column=l_col, value="Copilot raw (LLM alone)")
    c_l.fill = ROSE_FILL
    c_l.font = ROSE_BOLD
    ws.column_dimensions[get_column_letter(l_col)].width = 34
    ws.row_dimensions[1].height = 24

    # Data rows
    for r_offset, (_, row) in enumerate(df.iterrows(), start=2):
        for c_idx, col_name in enumerate(cols, start=1):
            val = None if pd.isna(row[col_name]) else row[col_name]
            cell = ws.cell(row=r_offset, column=c_idx, value=val)
            cell.font = BODY_FONT
            cell.border = THIN_BORDER
            if col_name in editable_cols:
                cell.fill = EDIT_FILL
            if "gbp" in col_name:
                cell.number_format = "£#,##0.00"
            elif "usd" in col_name:
                cell.number_format = "$#,##0.00"
            elif isinstance(val, (int, float)):
                cell.number_format = "#,##0"

        ck_body = ws.cell(row=r_offset, column=k_col)
        ck_body.fill = SUBTLE_FILL
        ck_body.border = THIN_BORDER
        cl_body = ws.cell(row=r_offset, column=l_col)
        cl_body.border = THIN_BORDER

    # Formulas to copy, far enough right that filled blocks and the outcome column do not touch them
    n_card = n_cols + 7
    ws.column_dimensions[get_column_letter(n_card)].width = 30
    ws.column_dimensions[get_column_letter(n_card + 1)].width = 74
    hdr = ws.cell(row=1, column=n_card, value="Try these")
    hdr.fill = CARD_HEADER_FILL
    hdr.font = WHITE_BOLD
    hdr2 = ws.cell(row=1, column=n_card + 1, value="Copy into the 'Tinsel answer' column")
    hdr2.fill = CARD_HEADER_FILL
    hdr2.font = WHITE_BOLD

    for idx, (label, f_txt) in enumerate(demo_formulas, start=2):
        c1 = ws.cell(row=idx, column=n_card, value=label)
        c1.font = Font(name="Arial", size=9.5, bold=True, color="1E293B")
        c1.fill = SUBTLE_FILL
        c1.border = THIN_BORDER
        c2 = ws.cell(row=idx, column=n_card + 1, value=f_txt)
        c2.data_type = "s"  # shown as text, not evaluated
        c2.quotePrefix = True
        c2.font = MONO_FONT
        c2.fill = SUBTLE_FILL
        c2.border = THIN_BORDER


def main() -> None:
    wh_all = pd.read_csv(DATA_DIR / "holiday_warehouse.csv")
    wh_open = wh_all[wh_all["window_status"] == "OPEN_PRE_XMAS"][
        [
            "sku",
            "item_name",
            "category",
            "unit_price_gbp",
            "stock_on_hand",
            "inbound_confirmed",
            "prev_14d_units",
            "prev_28d_units",
            "yoy_2010_window_units",
            "units_sold_14d",
        ]
    ].copy()

    cars_all = pd.read_csv(DATA_DIR / "used_cars_market.csv").head(120).copy()

    wb = Workbook()
    ws_wh = wb.active
    ws_wh.title = "Holiday_Warehouse"

    _style_sheet_table(
        ws_wh,
        wh_open,
        editable_cols={"unit_price_gbp", "stock_on_hand", "inbound_confirmed"},
        widths={
            "sku": 11,
            "item_name": 34,
            "category": 21,
            "unit_price_gbp": 14,
            "stock_on_hand": 14,
            "inbound_confirmed": 17,
            "prev_14d_units": 14,
            "prev_28d_units": 14,
            "yoy_2010_window_units": 18,
            "units_sold_14d": 15,
        },
        demo_formulas=[
            ("🔵 Fact", '=TINSEL("How many wooden items were sold from 12 to 25 November 2011?")'),
            ("⚔ Same, language model alone", '=COPILOT_RAW("How many wooden items were sold from 12 to 25 November 2011?")'),
            ("🟣 Risk, one row (drag down)", '=TINSEL("Chance this item runs out before Dec 24", A2:J2)'),
            ("🟣 25 rows at once", '=TINSEL("Chance this item runs out before Dec 24", A2:J26)'),
            ("🟣 With range and drivers", '=TINSEL("Chance this item runs out before Dec 24", A2:J26, TRUE)'),
            ("🟣 Ranking", '=TINSEL("Which 5 items are most likely to run out before Dec 24?")'),
            ("🟠 Ambiguous", '=TINSEL("Are wooden toys doing well?")'),
            ("🔴 Not in the data", '=TINSEL("What is the customer satisfaction NPS score?")'),
        ],
    )

    ws_cars = wb.create_sheet("Used_Cars")
    _style_sheet_table(
        ws_cars,
        cars_all,
        editable_cols={"mileage_mi", "leather_seats", "price_usd"},
        widths={
            "listing_id": 12,
            "make": 12,
            "body_style": 14,
            "cylinders": 11,
            "doors": 8,
            "mileage_mi": 13,
            "cruise_control": 14,
            "premium_sound": 15,
            "leather_seats": 14,
            "price_usd": 14,
        },
        demo_formulas=[
            ("🔵 Fact", '=TINSEL("Cheapest convertible under 30,000 miles")'),
            ("🟣 Fair price, one row (drag down)", '=TINSEL("Is this car overpriced compared to peers?", A2:J2)'),
            ("🟣 25 rows, range and drivers", '=TINSEL("Is this car overpriced compared to peers?", A2:J26, TRUE)'),
            ("🟠 Ambiguous", '=TINSEL("Which cars are the best deals?")'),
            ("🔴 Not in the data", '=TINSEL("Which car has the best fuel economy in MPG?")'),
        ],
    )

    homes = pd.read_csv(DATA_DIR / "house_listings.csv")
    ws_homes = wb.create_sheet("House_Listings")
    _style_sheet_table(
        ws_homes,
        homes,
        editable_cols={"overall_quality", "living_area_sqft", "garage_cars"},
        widths={"living_area_sqft": 17, "sale_price_usd": 16},
        demo_formulas=[
            ("🟣 Price, one row (drag down)", '=TINSEL("What will this home sell for?", A2:L2)'),
            ("🟣 40 rows at once", '=TINSEL("What will this home sell for?", A2:L41)'),
            ("🔵 Fact", '=TINSEL("What is the average sale_price_usd in the NAmes neighborhood?")'),
        ],
    )

    ws_help = wb.create_sheet("Setup")
    ws_help.column_dimensions["A"].width = 100
    steps = [
        "Set up =TINSEL() in this sheet",
        "",
        "1. In a terminal, run `uv run tinsel-sheets` and keep it open. It prints an https address.",
        "2. Here: Extensions → Apps Script. Replace Code.gs with google_sheets/Code.gs.",
        "3. Next to Files: + → HTML, name it Sidebar, and paste google_sheets/Sidebar.html.",
        "4. Save, go back to this sheet and reload the page. A Tinsel menu appears.",
        "5. Tinsel → Open inspector. Google asks once for permission.",
        "6. Copy a formula from 'Try these' into the 'Tinsel answer' column.",
        "",
        "Set File → Settings → Locale to United States. In a German sheet, formulas need ; instead of , between arguments.",
        "Yellow cells can be edited: change one and the formula in that row answers again.",
        "In the warehouse, sales are real but stock levels are simulated.",
        "House_Listings stands for your own table: Tinsel reads it from the sheet and has no built-in knowledge of it.",
    ]
    for i, line in enumerate(steps, start=1):
        c = ws_help.cell(row=i, column=1, value=line)
        c.data_type = "s"
        c.font = Font(name="Arial", size=13 if i == 1 else 11, bold=(i == 1), color="101075" if i == 1 else "1E293B")

    OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT_XLSX)
    print(f"Saved {OUT_XLSX}")


if __name__ == "__main__":
    main()
