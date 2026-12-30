"""Read-only, single-SELECT DuckDB sandbox for exact spreadsheet lookups."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import duckdb
import numpy as np
import pandas as pd

_FORBIDDEN_SQL_RE = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|MERGE|"
    r"COPY|ATTACH|DETACH|INSTALL|LOAD|PRAGMA|CALL|SET|EXPORT|IMPORT|"
    r"read_csv|read_parquet|read_json|read_text|read_blob|glob|httpfs|postgres_scan|sqlite_scan"
    r")\b",
    re.IGNORECASE,
)


class UnsafeSQLError(ValueError):
    """Raised when an LLM or user query violates the read-only single-SELECT contract."""


@dataclass
class SQLResult:
    sql: str
    scalar_value: Any
    formatted_value: str
    rows: list[dict[str, Any]]
    n_rows_returned: int
    columns: list[str]


def validate_readonly_select(sql: str) -> str:
    """Ensure `sql` is a single read-only SELECT / WITH ... SELECT query with no file/network access."""
    cleaned = (sql or "").strip()
    # Strip trailing semicolon, then forbid any internal semicolons (multi-statement injection).
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        raise UnsafeSQLError("SQL query is empty.")
    # Blank out string literals first: item_name LIKE '%SET OF%' is data, not a SET statement.
    # File functions still need a bare keyword, and external access is off when the query runs.
    no_literals = re.sub(r"'(?:[^']|'')*'", "''", cleaned)
    if ";" in no_literals:
        raise UnsafeSQLError("Multiple SQL statements (';') are forbidden in the lookup sandbox.")
    # Strip SQL comments before keyword inspection so comments cannot hide tokens or confuse prefix checks.
    no_comments = re.sub(r"--[^\n]*", " ", no_literals)
    no_comments = re.sub(r"/\*.*?\*/", " ", no_comments, flags=re.DOTALL).strip()
    if not re.match(r"^(SELECT|WITH)\b", no_comments, re.IGNORECASE):
        raise UnsafeSQLError("Only read-only SELECT (or WITH ... SELECT) queries are permitted.")
    if m := _FORBIDDEN_SQL_RE.search(no_comments):
        raise UnsafeSQLError(f"Forbidden SQL keyword or function in lookup sandbox: {m.group(0)!r}")
    return cleaned


def _format_scalar(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
        return "No matching data"
    if isinstance(val, (bool, np.bool_)):
        return "Yes" if bool(val) else "No"
    if isinstance(val, (int, np.integer)):
        return f"{int(val):,}"
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if abs(f - round(f)) < 1e-9 and abs(f) >= 1.0:
            return f"{int(round(f)):,}"
        if abs(f) >= 100:
            return f"{f:,.1f}"
        return f"{f:,.2f}"
    return str(val)


def _describe_row(row: dict[str, Any], sql: str) -> str:
    """Up to four values, always including the column the result was sorted by ("cheapest" needs its price)."""
    items = [(k, _format_scalar(v)) for k, v in row.items() if k != "_row_index"]
    shown = items[:4]
    m = re.search(r'ORDER\s+BY\s+"?(\w+)', sql, re.I)
    by = next((kv for kv in items[4:] if m and kv[0].lower() == m.group(1).lower()), None)
    if by:
        shown = [*items[:3], (by[0], f"{by[0]} {by[1]}")]
    return " · ".join(text for _, text in shown)


def execute_readonly_sql(df: pd.DataFrame, sql: str, max_preview_rows: int = 100) -> SQLResult:
    """Execute a validated read-only SELECT over `df` registered as both `sheet` and `data`."""
    safe_sql = validate_readonly_select(sql)
    # Attach deterministic 0-based `_row_index` column if not already present so row queries work cleanly.
    work_df = df.copy()
    if "_row_index" not in work_df.columns:
        work_df.insert(0, "_row_index", np.arange(len(work_df), dtype=np.int64))

    con = duckdb.connect(":memory:")
    try:
        con.register("sheet", work_df)
        con.register("data", work_df)
        con.execute("SET enable_external_access = false")
        res_df = con.execute(safe_sql).df()
    finally:
        con.close()

    cols = list(res_df.columns)
    n_ret = len(res_df)
    preview = res_df.head(max_preview_rows)
    rows: list[dict[str, Any]] = []
    for rec in preview.to_dict(orient="records"):
        clean_rec: dict[str, Any] = {}
        for k, v in rec.items():
            if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
                clean_rec[k] = None
            elif isinstance(v, (np.integer,)):
                clean_rec[k] = int(v)
            elif isinstance(v, (np.floating,)):
                clean_rec[k] = round(float(v), 4)
            elif isinstance(v, (np.bool_, bool)):
                clean_rec[k] = bool(v)
            else:
                clean_rec[k] = str(v) if not isinstance(v, (int, float, str)) else v
        rows.append(clean_rec)

    if n_ret == 0:
        scalar = None
        formatted = "No matching rows"
    elif n_ret == 1 and len(cols) == 1:
        scalar = rows[0][cols[0]]
        formatted = _format_scalar(scalar)
    elif n_ret == 1:
        # A leading number is the answer (the rest is context); otherwise describe the row.
        vals = [v for k, v in rows[0].items() if k != "_row_index"]
        if vals and isinstance(vals[0], (int, float)) and not isinstance(vals[0], bool):
            scalar, formatted = vals[0], _format_scalar(vals[0])
        else:
            scalar, formatted = rows[0], _describe_row(rows[0], safe_sql)
    else:
        scalar = None
        lead = _describe_row(rows[0], safe_sql)
        formatted = f"{lead} (+{n_ret - 1} more)" if lead else f"{n_ret:,} rows"

    return SQLResult(
        sql=safe_sql,
        scalar_value=scalar,
        formatted_value=formatted,
        rows=rows,
        n_rows_returned=n_ret,
        columns=cols,
    )
