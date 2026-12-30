"""Fast schema, date-cutoff, null-pattern, and row-context profiler for tabular sheets."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

_ID_NAME_RE = re.compile(
    r"(^id$|_id$|^sku$|_sku$|^uuid$|^guid$|invoice_no|listing_id|row_id|record_id|hash_code)",
    re.IGNORECASE,
)
_DATE_NAME_RE = re.compile(r"(date|period|week|month|timestamp|day|as_of)", re.IGNORECASE)


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    semantic_kind: str  # numeric | categorical | boolean | date | identifier | text
    n_missing: int
    missing_pct: float
    n_unique: int
    min_val: Any = None
    max_val: Any = None
    sample_values: list[Any] = field(default_factory=list)


@dataclass
class TableProfile:
    name: str
    n_rows: int
    n_cols: int
    has_any_nulls: bool
    partially_null_cols: list[str]
    date_col: str | None
    min_date: str | None
    max_date: str | None
    entity_col: str | None
    id_cols: list[str]
    columns: list[ColumnProfile]

    def to_prompt_dict(self, df: pd.DataFrame | None = None, focus_rows: list[int] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "table_name": self.name,
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "has_any_nulls": self.has_any_nulls,
            "columns_with_missing_outcomes": self.partially_null_cols,
            "date_column": self.date_col,
            "date_range": [self.min_date, self.max_date] if self.date_col else None,
            "entity_label_column": self.entity_col,
            "identifier_columns": self.id_cols,
            "columns": [
                {
                    "name": c.name,
                    "kind": c.semantic_kind,
                    "dtype": c.dtype,
                    "n_missing": c.n_missing,
                    "n_unique": c.n_unique,
                    "range": [c.min_val, c.max_val] if c.min_val is not None else None,
                    "examples": c.sample_values,
                }
                for c in self.columns
            ],
        }
        if df is not None and len(df) > 0:
            out["sample_rows_head"] = _json_safe_records(df.head(3))
            if focus_rows:
                valid = [idx for idx in focus_rows if 0 <= idx < len(df)][:5]
                if valid:
                    sub = df.iloc[valid].copy()
                    sub.insert(0, "_row_index", valid)
                    out["referenced_rows"] = _json_safe_records(sub)
        return out


def _json_safe(val: Any) -> Any:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if pd.isna(val):
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return round(float(val), 4)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    return str(val) if not isinstance(val, (int, float, str)) else val


def _json_safe_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    records = []
    for row in df.to_dict(orient="records"):
        records.append({k: _json_safe(v) for k, v in row.items()})
    return records


def profile_table(df: pd.DataFrame, name: str = "sheet") -> TableProfile:
    n_rows, n_cols = df.shape
    col_profiles: list[ColumnProfile] = []
    partially_null: list[str] = []
    id_cols: list[str] = []
    date_col: str | None = None
    min_date: str | None = None
    max_date: str | None = None
    entity_col: str | None = None

    for col in df.columns:
        s = df[col]
        n_miss = int(s.isna().sum())
        miss_pct = round(100.0 * n_miss / max(n_rows, 1), 2)
        non_null = s.dropna()
        n_uniq = int(non_null.nunique())
        samples = [_json_safe(v) for v in non_null.unique()[:4]]
        min_v = max_v = None

        if 0 < n_miss < n_rows:
            partially_null.append(col)

        is_bool = pd.api.types.is_bool_dtype(s)
        is_num = pd.api.types.is_numeric_dtype(s) and not is_bool
        is_dt = pd.api.types.is_datetime64_any_dtype(s)

        # Check ISO date string columns (e.g. "2011-11-24")
        looks_iso_date = False
        if not is_num and not is_bool and len(non_null) > 0 and _DATE_NAME_RE.search(col):
            sample_str = str(non_null.iloc[0])
            if re.match(r"^\d{4}-\d{2}(-\d{2})?", sample_str):
                looks_iso_date = True

        if is_dt or looks_iso_date:
            kind = "date"
            strs = non_null.astype(str)
            if len(strs) > 0:
                min_v, max_v = str(strs.min()), str(strs.max())
                if date_col is None:
                    date_col, min_date, max_date = col, min_v, max_v
        elif _ID_NAME_RE.search(col) and (n_uniq >= max(10, int(0.85 * len(non_null))) or not is_num):
            kind = "identifier"
            id_cols.append(col)
        elif is_bool:
            kind = "boolean"
        elif is_num:
            kind = "numeric"
            if len(non_null) > 0:
                min_v = _json_safe(non_null.min())
                max_v = _json_safe(non_null.max())
            # Pure sequential integer row key check
            if _ID_NAME_RE.search(col) and n_uniq == len(non_null) and len(non_null) > 20:
                kind = "identifier"
                if col not in id_cols:
                    id_cols.append(col)
        else:
            avg_len = float(non_null.astype(str).str.len().mean()) if len(non_null) > 0 else 0.0
            if n_uniq == len(non_null) and len(non_null) > 50 and _ID_NAME_RE.search(col):
                kind = "identifier"
                if col not in id_cols:
                    id_cols.append(col)
            elif avg_len > 48 and n_uniq > 50:
                kind = "text"
            else:
                kind = "categorical"
            if entity_col is None and col not in id_cols and any(
                tok in col.lower() for tok in ("name", "title", "description", "product", "item", "model", "toy")
            ):
                entity_col = col

        col_profiles.append(
            ColumnProfile(
                name=col,
                dtype=str(s.dtype),
                semantic_kind=kind,
                n_missing=n_miss,
                missing_pct=miss_pct,
                n_unique=n_uniq,
                min_val=min_v,
                max_val=max_v,
                sample_values=samples,
            )
        )

    if entity_col is None:
        for cp in col_profiles:
            if cp.semantic_kind in ("categorical", "identifier") and cp.n_unique > 5:
                entity_col = cp.name
                break

    return TableProfile(
        name=name,
        n_rows=n_rows,
        n_cols=n_cols,
        has_any_nulls=any(c.n_missing > 0 for c in col_profiles),
        partially_null_cols=partially_null,
        date_col=date_col,
        min_date=min_date,
        max_date=max_date,
        entity_col=entity_col,
        id_cols=id_cols,
        columns=col_profiles,
    )
