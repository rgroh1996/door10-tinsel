"""End-to-end =TINSEL() agent orchestrator + raw-LLM `=COPILOT()` comparison simulator."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from tinsel_grid.llm import LLMBridge
from tinsel_grid.models import RouteDecision, TinselResponse
from tinsel_grid.preflight import run_preflight
from tinsel_grid.profiler import TableProfile, profile_table
from tinsel_grid.router import TinselRouter, _pick_supply_cols
from tinsel_grid.sql_engine import UnsafeSQLError, execute_readonly_sql
from tinsel_grid.tabpfn_engine import N_FOLDS, TabPFNEngine, quote_tabpfn_tokens

REPAIR_SYSTEM_PROMPT = """You fix one DuckDB SELECT query over the table `sheet`. Return ONLY valid JSON: {"sql_query": "..."}.
Keep the meaning of the question. Use a single read-only SELECT and only the listed columns."""

COPILOT_RAW_SYSTEM_PROMPT = """You simulate a naive LLM-only spreadsheet formula (`=COPILOT(prompt, sheet_preview)`) that has NO SQL database engine and NO TabPFN model — it must answer directly from the prompt and the visible spreadsheet sample rows.

Return ONLY valid JSON:
{
  "cell_value": "Short cell output (a number, percentage, or short item name)",
  "numeric_estimate": number or null,
  "explanation": "1 short sentence explaining your estimate from the table preview."
}
Always provide your best concrete numeric estimate or item answer rather than refusing, just like standard spreadsheet LLM formulas do.
"""


MAX_SCORED_ROWS = 2_000  # upper bound for one sheet-wide question


MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_DATE_RE = re.compile(rf"\b({'|'.join(MONTHS)})[a-z]*\.?\s+(\d{{1,2}})\b(?!\d)|\b(\d{{1,2}})\.?\s+({'|'.join(MONTHS)})", re.I)


def window_note(df: pd.DataFrame, rows: pd.Series, question: str) -> str | None:
    """Tell the user when the question names a later date than the window the open rows cover."""
    col = next((c for c in df.columns if re.search(r"(^|_)end(_date)?$", str(c), re.I)), None)
    m = _DATE_RE.search(question)
    if col is None or m is None:
        return None
    end = pd.to_datetime(df.loc[rows, col], errors="coerce").max()
    month, day = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(3))
    asked = (MONTHS.index(month[:3].lower()) + 1, int(day))
    if pd.isna(end) or asked <= (end.month, end.day):
        return None
    return f"The open window in this table ends on {end:%d %b %Y}, so the forecast covers demand up to that day"


class TinselAgent:
    """Executes =TINSEL() cell formulas and natural-language table queries end-to-end."""

    def __init__(
        self,
        llm: LLMBridge | None = None,
        tabpfn: TabPFNEngine | None = None,
        prefer_jev: bool = False,
        max_budget_tokens: int = 1_000_000,
    ) -> None:
        self.llm = llm or LLMBridge()
        self.router = TinselRouter(llm=self.llm, prefer_jev=prefer_jev)
        self.tabpfn = tabpfn or TabPFNEngine()
        self.max_budget_tokens = max_budget_tokens

    def ask(
        self,
        df: pd.DataFrame,
        question: str,
        *,
        table_name: str = "sheet",
        focus_rows: list[int] | None = None,
        cell_overrides: dict[int, dict[str, Any]] | None = None,
        forced_route: RouteDecision | None = None,
        remember: bool = True,
    ) -> TinselResponse:
        """Evaluate a `=TINSEL(question)` query or multi-row dragged formula over `df`."""
        t0 = time.perf_counter()

        base_df = df.reset_index(drop=True)
        work_df = base_df.copy()
        # Live cell edits ({row: {column: value}}) change the questioned rows, not the training examples.
        for r_idx, col_vals in (cell_overrides or {}).items():
            for col, val in col_vals.items():
                if col in work_df.columns and 0 <= int(r_idx) < len(work_df):
                    self._set_cell(work_df, int(r_idx), col, val)

        # Profile the unedited table: one edited cell must not change the schema the router sees.
        prof = profile_table(base_df, name=table_name)
        decision = forced_route or self.router.route(base_df, prof, question, focus_rows=focus_rows)

        if decision.route == "ambiguous":
            opts_txt = " | ".join(f"[{o.label}]" for o in decision.clarify_options)
            return TinselResponse(
                question=question,
                badge="#CLARIFY?",
                status_code="#CLARIFY?",
                headline_value="#CLARIFY?",
                summary_text=f"{decision.reason} Choose an interpretation: {opts_txt}",
                route=decision,
                backend_used="router",
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )

        if decision.route == "out_of_scope":
            missing = decision.missing_concept or "requested attribute"
            return TinselResponse(
                question=question,
                badge="#NO_DATA!",
                status_code="#NO_DATA!",
                headline_value="#NO_DATA!",
                summary_text=f"Cannot answer from `{table_name}`: missing `{missing}`. {decision.reason}",
                route=decision,
                backend_used="router",
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )

        if decision.route == "lookup":
            return self._execute_lookup(work_df, prof, question, decision, focus_rows, t0)

        return self._execute_predictive(
            base_df=base_df,
            work_df=work_df,
            prof=prof,
            question=question,
            decision=decision,
            focus_rows=focus_rows,
            t0=t0,
            remember=remember and not cell_overrides,  # live edits stay in memory, not in the recorded answers
        )

    @staticmethod
    def _set_cell(df: pd.DataFrame, row: int, col: str, val: Any) -> None:
        """Write one edited value; text typed into a numeric column becomes a missing value."""
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            num = pd.to_numeric(pd.Series([val]), errors="coerce").iloc[0]
            if pd.isna(num) or not float(num).is_integer():
                df[col] = df[col].astype(float)
            df.at[row, col] = num
        else:
            if not pd.api.types.is_bool_dtype(df[col]) or not isinstance(val, bool):
                df[col] = df[col].astype(object)
            df.at[row, col] = val

    def _repair_sql(self, df: pd.DataFrame, question: str, sql: str, error: str) -> str:
        prompt = json.dumps({"question": question, "columns": list(df.columns), "failed_sql": sql, "error": error[:400]})
        obj, _, _ = self.llm.complete_json(namespace="sql_repair_v1", system=REPAIR_SYSTEM_PROMPT, prompt=prompt)
        return str(obj.get("sql_query") or "")

    def _execute_lookup(
        self,
        df: pd.DataFrame,
        prof: TableProfile,
        question: str,
        decision: RouteDecision,
        focus_rows: list[int] | None,
        t0: float,
    ) -> TinselResponse:
        sql = decision.sql_query or ""
        try:
            try:
                res = execute_readonly_sql(df, sql)
            except (UnsafeSQLError, duckdb.Error) as exc:
                # One repair attempt by the LLM; a second failure is shown, never replaced by a guess.
                decision.sql_query = self._repair_sql(df, question, sql, str(exc))
                res = execute_readonly_sql(df, decision.sql_query)
        except Exception as exc:
            return TinselResponse(
                question=question,
                badge="#SQL_ERROR!",
                status_code="#SQL_ERROR!",
                headline_value="#SQL_ERROR!",
                summary_text=f"The lookup query failed, so there is no answer: {str(exc)[:200]}",
                route=decision,
                backend_used="duckdb",
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )

        return TinselResponse(
            question=question,
            badge="∑ LOOKUP",
            status_code="OK",
            headline_value=res.formatted_value,
            summary_text=f"{res.formatted_value}. Read from the sheet with SQL. {decision.reason}",
            route=decision,
            sql_rows=res.rows,
            scalar_value=res.scalar_value if isinstance(res.scalar_value, (int, float)) else None,
            backend_used="duckdb",
            wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )

    def _resolve_rows(
        self,
        base_df: pd.DataFrame,
        work_df: pd.DataFrame,
        prof: TableProfile,
        target_col: str,
        decision: RouteDecision,
        focus_rows: list[int] | None,
    ) -> tuple[pd.Series, pd.Series, pd.DataFrame, list[str]]:
        """Return `(labelled_mask, predict_mask, eval_df, notes)`: what to learn from and what to score."""
        n = len(work_df)
        eval_df = work_df.copy()
        notes: list[str] = []
        by_lower = {c.lower(): c for c in work_df.columns}
        what_if = {by_lower[k.lower()]: v for k, v in decision.what_if_overrides.items() if k.lower() in by_lower}
        rows = [int(i) for i in (focus_rows or decision.target_row_indices or []) if 0 <= int(i) < n]

        if what_if and not rows:
            # A hypothetical item: stated values, plus a typical value for everything not mentioned.
            new_row: dict[str, Any] = {}
            assumed = []
            for c in work_df.columns:
                if c in what_if or c == target_col:
                    new_row[c] = what_if.get(c) if c != target_col else None
                elif c == prof.entity_col or c in prof.id_cols:
                    new_row[c] = "Hypothetical row"
                else:
                    col = work_df[c].dropna()
                    numeric = pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)
                    new_row[c] = (float(col.median()) if numeric else col.mode().iloc[0]) if len(col) else None
                    assumed.append(f"{c}={new_row[c]:g}" if numeric and len(col) else f"{c}={new_row[c]}")
            eval_df = pd.concat([work_df.astype(object), pd.DataFrame([new_row], dtype=object)], ignore_index=True)
            eval_df = eval_df.infer_objects()
            if assumed:
                notes.append("Not specified, so typical values were used: " + ", ".join(assumed[:6]))
            labelled = pd.Series([*base_df[target_col].notna(), False], index=eval_df.index)
            return labelled, pd.Series(eval_df.index == n, index=eval_df.index), eval_df, notes

        for r_i in rows if what_if else []:
            for c, v in what_if.items():
                self._set_cell(eval_df, r_i, c, v)

        labelled = base_df[target_col].notna()
        open_rows = labelled.index[~labelled]
        if focus_rows is not None or (rows and what_if):
            chosen: Any = rows
        elif decision.row_filter_sql:
            try:
                sql = f"SELECT _row_index FROM sheet WHERE {decision.row_filter_sql}"
                hits = execute_readonly_sql(eval_df, sql, max_preview_rows=n)
                chosen = [int(r["_row_index"]) for r in hits.rows]
            except (UnsafeSQLError, duckdb.Error):
                chosen = open_rows if len(open_rows) and decision.route != "audit" else eval_df.index
                notes.append("The row filter could not be applied, so every candidate row was scored")
        elif rows:
            chosen = rows
        else:
            chosen = open_rows if len(open_rows) and decision.route != "audit" else eval_df.index
        if decision.route == "audit":
            chosen = [i for i in chosen if pd.notna(eval_df.at[i, target_col])]
        if len(chosen) > MAX_SCORED_ROWS:
            notes.append(f"Scored the first {MAX_SCORED_ROWS:,} of {len(chosen):,} matching rows")
            chosen = list(chosen)[:MAX_SCORED_ROWS]
        return labelled, pd.Series(eval_df.index.isin(list(chosen)), index=eval_df.index), eval_df, notes

    def _execute_predictive(
        self,
        base_df: pd.DataFrame,
        work_df: pd.DataFrame,
        prof: TableProfile,
        question: str,
        decision: RouteDecision,
        focus_rows: list[int] | None,
        t0: float,
        remember: bool,
    ) -> TinselResponse:
        target_col = decision.target_col or (prof.partially_null_cols[0] if prof.partially_null_cols else work_df.columns[-1])
        if target_col not in work_df.columns:
            col_map = {c.lower(): c for c in work_df.columns}
            target_col = col_map.get(target_col.lower(), work_df.columns[-1])

        labelled, predict_mask, eval_df, notes = self._resolve_rows(
            base_df, work_df, prof, target_col, decision, focus_rows
        )
        quote_cb = quote_tabpfn_tokens if self.tabpfn.resolve_backend() == "tabpfn4" else None

        # Stock limits what can be sold, not what people want, so it must not drive the demand forecast.
        # Leaving it out also means a stock edit changes only the threshold and needs no new model call.
        exclude = list(decision.exclude_cols)
        if decision.route in ("compound", "predict"):
            supply_cols = _pick_supply_cols(list(eval_df.columns))
            named = [c for c in eval_df.columns if re.search(rf"(?<!\w){re.escape(c)}(?!\w)", decision.stock_expr_sql or "")]
            exclude += [c for c in dict.fromkeys(supply_cols + named) if c != target_col]
        if "week_of_year" in eval_df.columns:  # raw date stamps never repeat; the calendar features do
            exclude += [c for c in ("period_start", "period_end", "period_month") if c in eval_df.columns]

        n_folds = N_FOLDS if bool((labelled & predict_mask).any()) else 1
        preflight = run_preflight(
            eval_df,
            prof,
            target_col,
            labelled,
            predict_mask,
            task_type_hint=decision.task_type,
            explicit_exclude=exclude,
            max_budget_tokens=self.max_budget_tokens,
            n_model_calls=2 + 3 * n_folds,  # holdout fit + predict, then fit + predict + drivers per model
            quote_fn=quote_cb,
        )

        if n_folds > 1:  # each audited row is scored by a model that did not see it
            preflight.n_train_rows = round(preflight.n_train_rows * (N_FOLDS - 1) / N_FOLDS)

        if not preflight.ok:
            code = preflight.error_code or "#FIT_LIMIT!"
            return TinselResponse(
                question=question,
                badge=code,
                status_code=code,
                headline_value=code,
                summary_text=f"Stopped before calling TabPFN-4: {preflight.error_message}",
                route=decision,
                preflight=preflight,
                backend_used="preflight_guard",
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )

        def failed(code: str, text: str) -> TinselResponse:
            return TinselResponse(
                question=question,
                badge=code,
                status_code=code,
                headline_value=code,
                summary_text=text,
                route=decision,
                preflight=preflight,
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )

        supply_series: pd.Series | None = None
        if decision.route == "compound" and decision.stock_expr_sql:
            try:
                sql = f"SELECT _row_index, CAST(({decision.stock_expr_sql}) AS DOUBLE) AS avail FROM sheet"
                got = execute_readonly_sql(eval_df, sql, max_preview_rows=len(eval_df)).rows
                supply_series = pd.Series({r["_row_index"]: r["avail"] or 0.0 for r in got}, dtype=float)
            except (UnsafeSQLError, duckdb.Error) as exc:
                return failed("#SQL_ERROR!", f"The stock lookup failed, so there is no risk estimate: {str(exc)[:160]}")

        mode = decision.route if decision.route in ("predict", "audit", "compound") else "predict"
        try:
            pred_out = self.tabpfn.run_prediction(
                eval_df,
                preflight,
                labelled,
                predict_mask,
                mode=mode,  # type: ignore[arg-type]
                entity_col=prof.entity_col,
                date_col=prof.date_col,
                available_supply_series=supply_series,
                threshold_op=decision.threshold_op,
                threshold_value=decision.threshold_value,
                positive_class=decision.positive_class,
                train_source=base_df,
                save=remember,
            )
        except Exception as exc:
            return failed("#TABPFN_ERROR!", f"The TabPFN-4 call failed: {type(exc).__name__}: {str(exc)[:200]}")

        preds = list(pred_out["predictions"])
        n_at_risk = sum((p.exceedance_prob or 0.0) >= 0.5 for p in preds)
        # A sheet-wide question gets a ranked answer; a formula bound to rows keeps the sheet's order.
        if not focus_rows and len(preds) > 1:
            # Audits rank by how surprising a value is, not by the raw gap: $3,000 off is a lot for a cheap car.
            preds.sort(
                key=lambda p: p.numeric_value if p.posterior_percentile is None else p.posterior_percentile,
                reverse=decision.sort_desc,
            )
            if decision.top_k and decision.top_k > 0:
                preds = preds[: decision.top_k]

        holdout = pred_out["holdout"]
        late = window_note(eval_df, predict_mask, question) if mode != "audit" else None
        triangles = notes + ([late] if late else []) + list(preflight.warnings)
        status = "OK"
        if not holdout.beats_baseline:
            status = "#LOW_SIGNAL"
            triangles.append(
                f"Weak signal: barely better than a simple baseline ({holdout.primary_metric}: {holdout.tabpfn_primary} vs naive {holdout.baseline_primary})"
            )

        badge_map = {
            "predict": "⚡ TABPFN-4",
            "audit": "⚡ FAIR-VALUE",
            "compound": "∑+⚡ STOCKOUT",
        }
        badge = badge_map[mode]
        if pred_out["backend_used"] != "tabpfn-4":
            badge = badge.replace("⚡", "≈") + " (LIGHTGBM)"
            preflight.model_version = "LightGBM fallback (no TABPFN_TOKEN)"
            triangles.insert(0, "No TabPFN token and no recorded answer for this input: LightGBM stood in for TabPFN-4")

        check = f"Holdout {holdout.primary_metric}: {holdout.tabpfn_primary:,} (simple baseline {holdout.baseline_primary:,})."
        if len(preds) == 1:
            p0 = preds[0]
            headline = p0.display_value
            drivers = ", ".join(f"{d.feature}={d.feature_value} ({d.direction})" for d in p0.top_drivers)
            summary = f"{p0.entity_label}: {p0.display_value}. Main drivers: {drivers}. {check}"
        else:
            headline = f"{preds[0].entity_label[:32]}: {preds[0].display_value}"
            if mode == "compound":
                headline = f"{n_at_risk} of {preflight.n_predict_rows} at risk · {headline}"
            top3 = "; ".join(f"{p.entity_label} ({p.display_value})" for p in preds[:3])
            summary = f"Scored {preflight.n_predict_rows:,} rows, learned from {preflight.n_train_rows:,}. First: {top3}. {check}"

        return TinselResponse(
            question=question,
            badge=badge,
            status_code=status,
            headline_value=headline,
            summary_text=summary,
            route=decision,
            preflight=preflight,
            holdout=holdout,
            predictions=preds,
            global_drivers=pred_out["global_drivers"],
            backend_used=pred_out["backend_used"],
            fit_cache_hit=bool(pred_out["fit_cache_hit"]),
            origin=pred_out["origin"],
            wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            tokens_used=int(pred_out["tokens_used"]),
            warning_triangles=triangles,
        )

    def simulate_raw_copilot(
        self,
        df: pd.DataFrame,
        question: str,
        focus_rows: list[int] | None = None,
    ) -> dict[str, Any]:
        """Run the raw-LLM `=COPILOT()` cell formula baseline (LLM guessing numbers directly from preview rows)."""
        sample = df.head(12).to_dict(orient="records")
        focus_records = (
            df.iloc[[r for r in focus_rows if 0 <= r < len(df)]].to_dict(orient="records")
            if focus_rows
            else []
        )
        payload = {
            "formula_prompt": question,
            "sheet_shape": [len(df), len(df.columns)],
            "columns": list(df.columns),
            "target_rows": focus_records[:5],
            "sheet_preview_first_12_rows": sample,
        }
        try:
            out, src, dt_ms = self.llm.complete_json(
                namespace="raw_copilot_v1",
                system=COPILOT_RAW_SYSTEM_PROMPT,
                prompt=json.dumps(payload, default=str),
            )
            return {
                "cell_value": str(out.get("cell_value") or "N/A"),
                "numeric_estimate": out.get("numeric_estimate"),
                "explanation": str(out.get("explanation") or ""),
                "source": src,
                "latency_ms": round(dt_ms, 1),
            }
        except Exception:
            return {
                "cell_value": "#NO_LLM",
                "numeric_estimate": None,
                "explanation": "No LLM is connected and no recorded answer exists for this question.",
                "source": "none",
                "latency_ms": 0.0,
            }
