"""MCP server with the same agent as the =TINSEL() formula (`uv run tinsel-mcp`, stdio).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from mcp.server.mcpserver import MCPServer as _MCPServerClass
except ImportError:  # mcp 1.x compatibility
    from mcp.server.fastmcp import FastMCP as _MCPServerClass

from tinsel_grid.agent import TinselAgent
from tinsel_grid.profiler import profile_table
from tinsel_grid.sql_engine import execute_readonly_sql
from tinsel_grid.tabpfn_engine import OfficialPriorLabsMCPBridge

mcp = _MCPServerClass(
    "tinsel-grid",
    instructions=(
        "Answers questions about .csv, .xlsx and .parquet tables. Use `evaluate_tinsel_cell` for a full answer: "
        "facts are read with SQL, predictions, risks and 'is this value normal?' questions go to TabPFN-4, and "
        "unclear questions come back with options. Quote only numbers the tool returned."
    ),
)

_AGENT: TinselAgent | None = None
_DF_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}


def _get_agent() -> TinselAgent:
    global _AGENT
    if _AGENT is None:
        _AGENT = TinselAgent()
    return _AGENT


def _load_sheet(file_path: str) -> tuple[pd.DataFrame, str]:
    p = Path(file_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Tabular file not found: {p}")
    mtime = p.stat().st_mtime
    key = str(p)
    if key in _DF_CACHE and _DF_CACHE[key][0] == mtime:
        return _DF_CACHE[key][1], p.stem
    if p.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(p)
    elif p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p)
    _DF_CACHE[key] = (mtime, df)
    return df, p.stem


@mcp.tool()
def inspect_workbook(file_path: str, focus_rows: list[int] | None = None) -> dict[str, Any]:
    """Profile a CSV, XLSX, or Parquet sheet: columns, dtypes, null outcomes, date range, and sample rows."""
    df, name = _load_sheet(file_path)
    prof = profile_table(df, name=name)
    return prof.to_prompt_dict(df=df, focus_rows=focus_rows)


@mcp.tool()
def route_formula(file_path: str, question: str, focus_rows: list[int] | None = None) -> dict[str, Any]:
    """Classify a spreadsheet question into lookup, predict, audit, compound, ambiguous, or out_of_scope."""
    df, name = _load_sheet(file_path)
    prof = profile_table(df, name=name)
    dec = _get_agent().router.route(df, prof, question, focus_rows=focus_rows)
    return dec.model_dump()


@mcp.tool()
def execute_sql_lookup(file_path: str, sql_query: str) -> dict[str, Any]:
    """Execute a single validated read-only DuckDB SELECT query over table `sheet`."""
    df, _ = _load_sheet(file_path)
    res = execute_readonly_sql(df, sql_query)
    return {
        "sql": res.sql,
        "formatted_value": res.formatted_value,
        "n_rows_returned": res.n_rows_returned,
        "columns": res.columns,
        "rows": res.rows,
    }


@mcp.tool()
def evaluate_tinsel_cell(
    file_path: str,
    question: str,
    focus_rows: list[int] | None = None,
    cell_overrides_json: str | None = None,
) -> dict[str, Any]:
    """Evaluate `=TINSEL(question)` end-to-end: routes it, runs SQL or TabPFN-4, and returns the answer with range and drivers."""
    df, name = _load_sheet(file_path)
    overrides: dict[int, dict[str, Any]] | None = None
    if cell_overrides_json:
        raw_ov = json.loads(cell_overrides_json)
        overrides = {int(k): dict(v) for k, v in raw_ov.items()}
    resp = _get_agent().ask(
        df,
        question,
        table_name=name,
        focus_rows=focus_rows,
        cell_overrides=overrides,
    )
    return resp.model_dump()


@mcp.tool()
def check_official_priorlabs_mcp() -> dict[str, Any]:
    """Inspect remote tools exposed by Prior Labs' official Hosted MCP (`https://api.priorlabs.ai/mcp/server`)."""
    bridge = OfficialPriorLabsMCPBridge()
    tools = bridge.list_remote_tools()
    return {
        "endpoint": bridge.ENDPOINT,
        "n_tools": len(tools),
        "tool_names": [t.get("name") for t in tools],
    }


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
