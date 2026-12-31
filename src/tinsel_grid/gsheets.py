"""Bridge between the Google Sheets add-on and the agent.

A formula sends its question, the referenced rows and, on your own tabs, the table itself.
The answer keeps the order of the rows as they appear in the sheet, however the sheet is sorted.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from tinsel_grid.agent import TinselAgent
from tinsel_grid.llm import ROOT
from tinsel_grid.models import CellPrediction, TinselResponse

DATA_DIR = ROOT / "data"


@dataclass(frozen=True)
class DemoTable:
    """A demo tab that shows a few rows of a larger table stored next to the backend."""

    table_id: str
    file: str
    key: str
    signature: tuple[str, ...]
    open_only: bool = False


DEMO_TABLES = (
    DemoTable("holiday_warehouse", "holiday_warehouse.csv", "sku", ("sku", "stock_on_hand", "inbound_confirmed"), True),
    DemoTable("used_cars_market", "used_cars_market.csv", "listing_id", ("listing_id", "mileage_mi", "price_usd")),
)


class GSheetsFormulaRequest(BaseModel):
    question: str
    sheet_name: str = "Sheet1"
    cell_a1: str = ""
    headers: list[Any] = Field(default_factory=list)
    target_rows: list[list[Any]] = Field(default_factory=list)
    full_sheet_values: list[list[Any]] | None = None
    spill_columns: bool = False
    mode: str = "tinsel"  # "tinsel" | "copilot_raw"


class GSheetsInspectRequest(BaseModel):
    sheet_name: str = "Sheet1"
    cell_a1: str = ""
    question: str | None = None
    row_scoped: bool = False
    mode: str = "tinsel"  # which formula the cell holds; both can ask the same question
    headers: list[Any] = Field(default_factory=list)
    active_row: list[Any] | None = None


@dataclass
class ResolvedSheet:
    df: pd.DataFrame
    table_id: str
    rows: list[int | None] = field(default_factory=list)  # one entry per referenced sheet row; None = no match
    overrides: dict[int, dict[str, Any]] = field(default_factory=dict)


@dataclass(eq=False)
class _Ticket:
    """One formula waiting for its answer."""

    sheet: ResolvedSheet
    focus: list[int] | None
    resp: TinselResponse | None = None


def clean_question(q: str) -> str:
    s = (q or "").strip()
    if s.upper().startswith("=TINSEL(") and s.endswith(")"):
        s = s[8:-1].strip().strip('"').strip("'")
    return s


def _coerce(v: Any) -> Any:
    if v is None or (isinstance(v, str) and v.strip().upper() in ("", "NULL", "NAN", "N/A")):
        return None
    if isinstance(v, str) and v.strip()[:1] in ("$", "£", "€"):
        try:
            return float(v.strip()[1:].replace(",", ""))
        except ValueError:
            return v
    return v


def _sig(row: list[Any]) -> tuple[str, ...]:
    """Row fingerprint; 400 and 400.0 are the same cell value."""
    out = []
    for v in row:
        v = _coerce(v)
        numeric = isinstance(v, (int, float)) and not isinstance(v, bool)
        out.append("" if v is None else repr(float(v)) if numeric else str(v).strip())
    return tuple(out)


class GSheetsBridge:
    """Answers formulas and remembers each answer for the inspector sidebar."""

    def __init__(self, agent: TinselAgent) -> None:
        self.agent = agent
        self._lock = threading.Lock()
        self._queue_lock = threading.Lock()
        self._waiting: dict[tuple, list[_Ticket]] = {}
        self._tables: dict[str, pd.DataFrame] = {}
        self._previous: dict[str, float] = {}  # last number per row and question, for the ▲/▼ badge
        self._snapshots: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
        self._latest: dict[str, dict[str, Any]] = {}

    # ---- sheet -> table ------------------------------------------------------------------------

    def _demo_table(self, spec: DemoTable) -> pd.DataFrame:
        if spec.table_id not in self._tables:
            self._tables[spec.table_id] = pd.read_csv(DATA_DIR / spec.file)
        return self._tables[spec.table_id]

    def _resolve(
        self, sheet_name: str, headers: list[Any], target_rows: list[list[Any]], full: list[list[Any]] | None
    ) -> ResolvedSheet:
        names = [str(h).strip() for h in headers]
        lower = {h.lower() for h in names}
        spec = next((t for t in DEMO_TABLES if set(t.signature) <= lower), None)
        if spec:
            return self._resolve_demo(spec, names, target_rows)
        if full and len(full) >= 2:
            return self._resolve_custom(sheet_name, target_rows, full)
        raise ValueError("This tab has no table: put column names in row 1 and data below.")

    def _resolve_demo(self, spec: DemoTable, names: list[str], target_rows: list[list[Any]]) -> ResolvedSheet:
        df = self._demo_table(spec)
        candidates = df[df["window_status"] == "OPEN_PRE_XMAS"] if spec.open_only else df
        by_key = {str(k).upper(): int(i) for i, k in candidates[spec.key].items()}
        real = {c.lower(): c for c in df.columns}
        out = ResolvedSheet(df, spec.table_id)
        for values in target_rows:
            cells = {real[n.lower()]: _coerce(v) for n, v in zip(names, values) if n.lower() in real}
            idx = by_key.get(_id_text(cells.get(spec.key)))
            out.rows.append(idx)
            if idx is None:
                continue
            edits: dict[str, Any] = {}
            for col, new in cells.items():
                old = df.at[idx, col]
                if col == spec.key or pd.isna(old):
                    continue
                if new is None:
                    edits[col] = None  # a cleared cell is a missing value, not the old one
                elif pd.api.types.is_numeric_dtype(df[col]):
                    num = pd.to_numeric(new, errors="coerce")
                    if pd.isna(num) or abs(float(num) - float(old)) > 1e-4:
                        edits[col] = new
                elif str(new).strip() != str(old).strip():
                    edits[col] = str(new).strip()
            if edits:
                out.overrides[idx] = edits
        return out

    @staticmethod
    def _resolve_custom(sheet_name: str, target_rows: list[list[Any]], full: list[list[Any]]) -> ResolvedSheet:
        header = [str(c).strip() for c in full[0]]
        keep = [i for i, h in enumerate(header) if h]
        names: list[str] = []
        for i in keep:
            h = header[i]
            names.append(h if h not in names else f"{h}_{i + 1}")
        body = [r for r in full[1:] if any(_coerce(v) is not None for v in r)]
        df = pd.DataFrame([[_coerce(r[i]) if i < len(r) else None for i in keep] for r in body], columns=names)
        for c in df.columns:
            present = df[c].notna()
            if present.any() and not df[c].map(lambda v: isinstance(v, bool)).any():
                num = pd.to_numeric(df[c], errors="coerce")
                if num[present].notna().all():
                    df[c] = num
        # Match rows by their full content: the first column alone may repeat.
        width = min((len(r) for r in target_rows), default=0)
        by_sig: dict[tuple[str, ...], int] = {}
        for i, r in enumerate(body):
            by_sig.setdefault(_sig(r[:width]), i)
        rows = [by_sig.get(_sig(r[:width])) if any(_sig(r)) else None for r in target_rows]
        return ResolvedSheet(df, sheet_name.strip() or "sheet", rows)

    # ---- formulas ------------------------------------------------------------------------------

    def evaluate_formula(self, req: GSheetsFormulaRequest) -> dict[str, Any]:
        q = clean_question(req.question)
        if not q:
            return {"values": [["#EMPTY_QUESTION!"]], "badge": "ERROR"}
        try:
            sheet = self._resolve(req.sheet_name, req.headers, req.target_rows, req.full_sheet_values)
        except ValueError as exc:
            return {"values": [[f"#NO_TABLE! {exc}"]], "badge": "ERROR"}

        focus = list(dict.fromkeys(i for i in sheet.rows if i is not None)) or None
        if req.target_rows and focus is None:
            blank = not any(any(_sig(r)) for r in req.target_rows)
            return {"values": [["" if blank else "#ROW_NOT_FOUND!"]] * len(req.target_rows), "badge": "ERROR"}

        if req.mode == "copilot_raw":
            raw = self.agent.simulate_raw_copilot(sheet.df, q, focus_rows=focus)
            self._remember(req, q, {"raw_copilot": raw}, None)
            return {"values": [[raw["cell_value"]]], "raw_copilot": raw}

        resp = self._answer(sheet, focus, q, req.full_sheet_values)
        with self._lock:
            values = self._cells(resp, sheet, q, req.spill_columns)

        payload = {"response": resp.model_dump()}
        by_row = {p.row_index: p for p in resp.predictions}
        if focus is None or not by_row:
            first = resp.predictions[0].model_dump() if resp.predictions else None
            self._remember(req, q, {**payload, "selected_prediction": first}, None)
            for r in req.target_rows:
                self._remember(req, q, {**payload, "selected_prediction": first}, r)
        for r, idx in reversed(list(zip(req.target_rows, sheet.rows))):
            if idx in by_row:
                self._remember(req, q, {**payload, "selected_prediction": by_row[idx].model_dump()}, r)
        return {
            "values": values,
            "badge": resp.badge,
            "status_code": resp.status_code,
            "wall_ms": resp.wall_ms,
            "origin": resp.origin,
        }

    def _ask(self, sheet: ResolvedSheet, q: str, focus: list[int] | None, edits: dict[int, dict[str, Any]]) -> TinselResponse:
        return self.agent.ask(sheet.df, q, table_name=sheet.table_id, focus_rows=focus, cell_overrides=edits or None)

    def _answer(self, sheet: ResolvedSheet, focus: list[int] | None, q: str, full: list[list[Any]] | None) -> TinselResponse:
        """Dragging a formula sends one request per cell. Cells that wait together share one model call.

        Google stops a custom function after 30 seconds, which thirty separate live calls would exceed.
        """
        ticket = _Ticket(sheet, focus)
        content = hashlib.sha256(repr(full).encode()).hexdigest() if full else ""
        key = (sheet.table_id, content, q.lower(), focus is None)
        with self._queue_lock:
            self._waiting.setdefault(key, []).append(ticket)
        with self._lock:
            if ticket.resp is not None:
                return ticket.resp
            with self._queue_lock:
                queued = [t for t in self._waiting.pop(key, []) if t is not ticket]
                batch, later = [ticket], []
                rows, edits = list(focus or []), dict(sheet.overrides)
                for t in queued:
                    # The same row with a different edit is a different question.
                    clash = any(i in rows and t.sheet.overrides.get(i) != edits.get(i) for i in t.focus or [])
                    if clash:
                        later.append(t)
                        continue
                    batch.append(t)
                    rows += [i for i in t.focus or [] if i not in rows]
                    edits.update(t.sheet.overrides)
                if later:
                    self._waiting.setdefault(key, []).extend(later)
            resp = self._ask(sheet, q, rows or None, edits)
            for t in batch:
                if len(batch) > 1 and focus is not None and not resp.predictions:
                    t.resp = self._ask(t.sheet, q, t.focus, t.sheet.overrides)  # e.g. a fact about one row
                elif focus is not None and resp.predictions:
                    own = [p for p in resp.predictions if p.row_index in (t.focus or [])]
                    t.resp = resp.model_copy(update={"predictions": own})
                else:
                    t.resp = resp
            assert ticket.resp is not None
            return ticket.resp

    def _cells(self, resp: TinselResponse, sheet: ResolvedSheet, q: str, spill: bool) -> list[list[Any]]:
        if resp.status_code == "#CLARIFY?":
            opts = " or ".join(o.label for o in resp.route.clarify_options[:2])
            return [[f"🟠 #CLARIFY? {opts}"]]
        if resp.route.route == "lookup" and resp.status_code == "OK":
            return [[resp.scalar_value if resp.scalar_value is not None else resp.headline_value]]
        if not resp.predictions:
            return [[f"🔴 {resp.status_code} {resp.summary_text[:120]}"]]

        by_row = {p.row_index: p for p in resp.predictions}
        width = 3 if spill else 1
        if not sheet.rows:  # sheet-wide ranking: name each item
            return [self._cell(resp, p, sheet.table_id, q, spill, named=True) for p in resp.predictions]
        out = []
        for idx in sheet.rows:
            if idx in by_row:
                out.append(self._cell(resp, by_row[idx], sheet.table_id, q, spill, named=False))
            else:
                out.append([""] * width)
        return out

    def _cell(
        self, resp: TinselResponse, p: CellPrediction, table_id: str, q: str, spill: bool, named: bool
    ) -> list[Any]:
        route = resp.route.route
        delta = ""
        if not named:
            key = f"{table_id}:{p.row_index}:{q.lower()}"
            before = self._previous.get(key)
            if before is not None and round(abs(p.numeric_value - before)) >= 1:
                diff = p.numeric_value - before
                unit = " pp" if route == "compound" else ""
                delta = f"  {'▲' if diff > 0 else '▼'} {abs(diff):,.0f}{unit}"
            self._previous[key] = p.numeric_value

        if route == "compound":
            icon = {"HIGH RISK": "🔴", "TIGHT": "🟡"}.get(p.verdict_badge, "🟢")
        elif route == "audit":
            icon = {"OVERPRICED": "🔴", "UNUSUALLY HIGH": "🔴", "UNUSUAL": "🔴"}.get(p.verdict_badge)
            icon = icon or ("🟢" if p.verdict_badge in ("UNDERPRICED", "UNUSUALLY LOW") else "⚪")
        else:
            icon = "🟣"
        weak = "⚠ weak signal · " if resp.status_code == "#LOW_SIGNAL" else ""
        stand_in = "≈LightGBM · " if resp.backend_used == "lightgbm-fallback" else ""
        name = f"{p.entity_label} · " if named else ""
        text = f"{icon} {weak}{stand_in}{name}{p.display_value}{delta}"
        if not spill:
            return [text]
        rng = f"{p.q10:,.0f}–{p.q90:,.0f}" if p.q10 is not None and p.q90 is not None else ""
        return [text, rng, ", ".join(f"{d.feature}={d.feature_value}" for d in p.top_drivers[:2])]

    # ---- sidebar -------------------------------------------------------------------------------

    def _remember(self, req: GSheetsFormulaRequest, q: str, payload: dict[str, Any], row: list[Any] | None) -> None:
        snap = {"updated_at": time.time(), "sheet_name": req.sheet_name, "cell_a1": req.cell_a1, "question": q, **payload}
        width = len(row) if row is not None else 0
        sig = _sig(row or [])
        for key in ((req.sheet_name, req.mode, q.lower(), width, sig), (req.sheet_name, "", "", width, sig)):
            self._snapshots[key] = snap
            self._snapshots.move_to_end(key)
        while len(self._snapshots) > 5_000:
            self._snapshots.popitem(last=False)
        self._latest[req.sheet_name] = snap

    def inspect_for_sidebar(self, req: GSheetsInspectRequest) -> dict[str, Any]:
        """Explain the selected cell. Never triggers a new prediction, so live polling is free."""
        q = clean_question(req.question or "").lower()
        mode = req.mode if q else ""
        if q and not req.row_scoped:
            hit = self._snapshots.get((req.sheet_name, mode, q, 0, ()))
            if hit:
                return hit
        elif req.active_row:
            widths = {k[3] for k in self._snapshots if k[0] == req.sheet_name and k[3]}
            for w in sorted(widths, reverse=True):
                hit = self._snapshots.get((req.sheet_name, mode, q, w, _sig(req.active_row[:w])))
                if hit:
                    return hit
        if not q and req.sheet_name in self._latest:
            return {**self._latest[req.sheet_name], "is_latest": True}
        text = "Select a =TINSEL() cell. If it already shows an answer, use Tinsel → Recalculate once."
        return {"status": "idle", "message": text}


def _id_text(v: Any) -> str:
    return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v or "").strip().upper()
