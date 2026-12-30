"""Epistemic 5-route router for =TINSEL(): separates observational facts (SQL Lookup),
missing/future outcomes (TabPFN-4 Predict), zero-NaN counterfactuals (TabPFN-4 Fair-Value Audit),
supply-vs-demand posteriors (Compound DuckDB x BarDistribution), ambiguity (#CLARIFY?), and
missing schema concepts (#NO_DATA!).
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

import pandas as pd

from tinsel_grid.llm import LLMBridge, query_jev_router
from tinsel_grid.models import ClarificationOption, RouteDecision
from tinsel_grid.profiler import TableProfile

ROUTER_SYSTEM_PROMPT = """You are the epistemic routing brain of =TINSEL(), a predictive spreadsheet formula agent powered by DuckDB and TabPFN-4.

Given a spreadsheet's `table_profile` and a `user_question` (optionally scoped to `focus_rows`), output ONLY a single valid JSON object matching this exact schema:
{
  "route": "lookup" | "predict" | "audit" | "compound" | "ambiguous" | "out_of_scope",
  "confidence": 0.0 to 1.0,
  "reason": "1-2 crisp sentences explaining WHY this epistemic route was chosen.",
  "sql_query": "Single read-only DuckDB SELECT query over table `sheet` (required when route=='lookup'; null otherwise). Note: table `sheet` also has a 0-based integer `_row_index` column.",
  "excel_equivalent": "Human-friendly Excel formula intuition like =SUMIFS(...) or =MIN(FILTER(...)) when route=='lookup', else null.",
  "target_col": "Exact column name from table_profile to model with TabPFN-4 (required when route in ['predict','audit','compound'], else null).",
  "task_type": "regression" | "classification" | null,
  "row_filter_sql": "SQL WHERE predicate (without the word WHERE) selecting which rows of `sheet` to score in TabPFN-4 (e.g. \"units_sold_14d IS NULL\" or \"_row_index = 14\"), or null if focus_rows / what_if_overrides define them.",
  "stock_expr_sql": "For route=='compound' ONLY: SQL arithmetic expression over `sheet` columns giving available supply/capacity per row (e.g. \"COALESCE(stock_on_hand, 0) + COALESCE(inbound_confirmed, 0)\"), else null.",
  "threshold_op": "gt" | "lt" | "gte" | "lte" | null,
  "threshold_value": number or null,
  "exclude_cols": ["optional list of post-outcome or leaky columns to exclude"],
  "what_if_overrides": {"optional_col": new_value},
  "top_k": integer or null,
  "sort_desc": true | false,
  "clarify_options": [
    {"label": "Short button label", "rewritten_question": "Unambiguous rewritten question", "expected_route": "lookup" | "predict" | "audit" | "compound"}
  ],
  "missing_concept": "Name of missing attribute/concept when route=='out_of_scope', else null"
}

EPISTEMIC ROUTING RULES (CRITICAL — DO NOT ROUTE MERELY BY FUTURE TENSE OR NaNs!):
1. `lookup`: The question asks for an observational fact, count, sum, mean, min/max, filter, or recorded value that already exists in `sheet` (e.g. past sales in November, cheapest listed sticker price, count of rows matching a filter, or reading an already-filled value of a specific row). NEVER use TabPFN for recorded facts.
2. `predict`: The question asks to estimate unrecorded/missing (`IS NULL`) or future values of `target_col`, OR predicts `target_col` for a hypothetical new item (`what_if_overrides`).
3. `audit` (ZERO-NaN COUNTERFACTUAL / FAIR-VALUE / ANOMALY): Every cell in the queried row(s) is ALREADY FILLED (no NaNs, often present tense!), yet the question asks whether a row's value is FAIR, OVERPRICED, UNDERPRICED, MISPRICED, ANOMALOUS, UNUSUAL compared to peers, OR asks "what would target_col be if row X changed feature F to V?". TabPFN-4 holds the queried row(s) out of training context and evaluates its conditional distribution P(Y | X).
   - Note on sorting for `audit`: if the user asks for "overpriced" or "unusually high", set `sort_desc: true` (largest positive `observed - fair`). If the user asks for "underpriced" or "bargains below market value", set `sort_desc: false` (most negative `observed - fair`).
4. `compound` (FACT LOOKUP x TABPFN DISTRIBUTION): The question asks for a downstream risk event that has NO dedicated target column because it compares known supply/inventory columns against an unrecorded/predicted demand column — e.g. "Which items will run out / stock out before Dec 24 / cutoff?" or "Chance this item runs out of stock". Here `target_col` is the demand column (e.g. `units_sold_14d`), `stock_expr_sql` sums available stock + confirmed inbound supply, `threshold_op` is `"gt"`, and `row_filter_sql` selects the open rows (`units_sold_14d IS NULL`).
5. `ambiguous`: The wording genuinely permits two different epistemic interpretations — e.g. vague evaluation words ("Is SKU X doing well?", "Are wooden toys healthy?", "Which cars are the best deals?" where 'best deal' could mean lowest sticker price [lookup] OR biggest discount below TabPFN fair market value [audit], or an entity name matches multiple distinct items). Provide 2-3 crisp `clarify_options`.
6. `out_of_scope`: The question asks to look up or predict a domain concept not present anywhere in `table_profile` (e.g. customer satisfaction/NPS, competitor prices, fuel MPG/horse-power if absent, employee salaries, weather). Refuse cleanly with `missing_concept`.
"""


_AUDIT_CUES_RE = re.compile(
    r"\b(overpriced|underpriced|fair\s+price|fair\s+value|fairly\s+priced|mispriced|"
    r"bargain\s+compared|below\s+market|above\s+market|worth\s+the\s+price|anomal\w*|unusually\s+high|unusually\s+low|"
    r"what\s+if|if\s+we\s+(?:change|drop|lower|raise|increase|cut|set)|instead\s+of)\b",
    re.IGNORECASE,
)
_COMPOUND_STOCKOUT_RE = re.compile(
    r"\b(run(?:s|ning)?\s+out|stock(?:s|ed|ing)?\s*out|out\s+of\s+stock|shortfall|enough\s+stock|cover\s+demand|deplet\w*)\b",
    re.IGNORECASE,
)
_PREDICT_CUES_RE = re.compile(
    r"\b(predict\w*|forecast\w*|expect\w*|will\s+\w+|upcoming|next\s+\d+|pre[- ]?christmas\s+demand|"
    r"before\s+(?:the\s+)?24th|before\s+christmas|open\s+window|missing\s+values|estimate\s+(?:future|upcoming|demand))\b",
    re.IGNORECASE,
)
_AMBIGUOUS_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(doing\s+well|performing\s+well|in\s+trouble|looking\s+good|healthy|okay|ok\??$)\b", re.I), "vague_health"),
    (re.compile(r"\b(best\s+deals?|good\s+deals?|great\s+deals?|worth\s+buying)\b", re.I), "deal_ambiguity"),
]
_OUT_OF_SCOPE_CONCEPTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(nps|net\s+promoter|customer\s+satisfaction|review\s+stars?|star\s+rating)\b", re.I), "customer satisfaction / review ratings"),
    (re.compile(r"\b(mpg|miles\s+per\s+gallon|fuel\s+economy|fuel\s+consumption|horsepower|0-60|accident\s+history|carfax)\b", re.I), "fuel economy (MPG), horsepower, or accident history"),
    (re.compile(r"\b(profit\s+margin|wholesale\s+cost|manufacturing\s+cost|supplier\s+lead\s+time|competitor\s+price)\b", re.I), "unit wholesale cost, profit margin, or competitor pricing"),
    (re.compile(r"\b(salary|employee|warehouse\s+staff|electricity\s+bill|carbon\s+footprint)\b", re.I), "staffing, salary, or facility utility records"),
]


def _q(col: str) -> str:
    """Quote a column name for SQL when it is not a plain identifier."""
    return col if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", col) else '"' + col.replace('"', '""') + '"'


def _mentions(question: str, col: str) -> bool:
    """True if the question names this column, written as `price_usd` or `price usd`."""
    words = re.escape(col.lower()).replace("_", r"[_\s]").replace(r"\ ", r"[_\s]")
    return bool(re.search(rf"(?<!\w){words}(?!\w)", question.lower()))


_TOP_K_RE = re.compile(
    r"\b(?:top|which)\s+(\d+)\b|\b(\d+)\s+(?:items|skus|products|toys|cars|listings|rows|houses|homes)\b", re.I
)


def _top_k(question: str, default: int | None) -> int | None:
    m = _TOP_K_RE.search(question)
    return int(m.group(1) or m.group(2)) if m else default


def _pick_supply_cols(col_names: list[str]) -> list[str]:
    out = []
    for c in col_names:
        cl = c.lower()
        if any(k in cl for k in ("stock_on_hand", "on_hand", "current_stock", "inventory", "inbound_confirmed", "inbound")):
            if "audit" not in cl and "post_" not in cl:
                out.append(c)
    return out


def _pick_primary_target(df: pd.DataFrame, profile: TableProfile, question: str) -> str:
    ql = question.lower()
    # 1. Explicit column mention (longest name wins)
    named = [c for c in df.columns if c not in profile.id_cols and _mentions(question, c)]
    if named:
        return max(named, key=len)
    # 2. Partially null column (classic open-window forecast target)
    non_leak_nulls = [
        c for c in profile.partially_null_cols if "audit" not in c.lower() and "post_" not in c.lower()
    ]
    if non_leak_nulls and any(k in ql for k in ("demand", "sell", "sold", "units", "run out", "stock", "forecast", "predict", "24th", "christmas")):
        return non_leak_nulls[0]
    # 3. Price / value column
    for c in df.columns:
        if any(k in c.lower() for k in ("price", "rent", "value", "amount", "cost")) and pd.api.types.is_numeric_dtype(df[c]):
            if any(k in ql for k in ("price", "overpriced", "underpriced", "fair", "worth", "cost", "car", "listing", "sell for", "deal")):
                return c
    if non_leak_nulls:
        return non_leak_nulls[0]
    # Fallback: last numeric non-ID column
    num_cols = [
        c.name for c in profile.columns if c.semantic_kind == "numeric" and c.name not in profile.id_cols
    ]
    return num_cols[-1] if num_cols else df.columns[-1]


def _extract_row_ref(df: pd.DataFrame, question: str) -> list[int] | None:
    # Match "row 14" or "#14" or explicit SKU / listing_id like "KBB-0014" or "SKU 22197"
    m_row = re.search(r"\brow\s+#?(\d+)\b", question, re.IGNORECASE)
    if m_row:
        idx = int(m_row.group(1))
        if 0 <= idx < len(df):
            return [idx]
    # Any ID that appears in the question, e.g. KBB-0014, SKU 22197 or a house number
    tokens = {t.upper() for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9-]{3,}", question) if re.search(r"\d", t)}
    for c in df.columns:
        if tokens and re.search(r"(^id$|_id$|sku|code|listing)", c, re.IGNORECASE):
            hits = df[df[c].astype(str).str.upper().isin(tokens)]
            if len(hits) and hits[c].nunique() == 1:
                open_rows = hits[hits.isna().any(axis=1)]  # prefer the row that still misses its outcome
                return [int(open_rows.index[-1] if len(open_rows) else hits.index[-1])]
    return None


def deterministic_route(
    df: pd.DataFrame,
    profile: TableProfile,
    question: str,
    focus_rows: list[int] | None = None,
) -> RouteDecision:
    """Zero-key schema-grounded epistemic fallback router that works on any table without LLM credentials."""
    t0 = time.perf_counter()
    q = (question or "").strip()
    ql = q.lower()
    col_names = list(df.columns)
    col_set_lower = {c.lower() for c in col_names}

    # 1. Out-of-scope check (only if the concept is truly absent from column names)
    for pat, concept in _OUT_OF_SCOPE_CONCEPTS:
        if pat.search(q) and not pat.search(" ".join(col_set_lower).replace("_", " ")):
            return RouteDecision(
                route="out_of_scope",
                confidence=0.96,
                reason=f"The table has no column measuring {concept}; refusing rather than inventing numbers.",
                router_source="deterministic_guard",
                router_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                missing_concept=concept,
            )

    # 2. Ambiguity check
    for pat, kind in _AMBIGUOUS_PATTERNS:
        if pat.search(q):
            if "units_sold_14d" not in col_set_lower and "price_usd" not in col_set_lower:
                tgt = _pick_primary_target(df, profile, q)
                return RouteDecision(
                    route="ambiguous",
                    confidence=0.9,
                    reason=f"This could ask for the recorded `{tgt}` values or for how they compare with similar rows.",
                    router_source="deterministic_guard",
                    router_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    clarify_options=[
                        ClarificationOption(
                            label=f"∑ Recorded {tgt} (Lookup)",
                            rewritten_question=f"What is the average {tgt}?",
                            expected_route="lookup",
                        ),
                        ClarificationOption(
                            label="⚡ Compared with similar rows (TabPFN-4)",
                            rewritten_question=f"Which 5 rows have an unusually high {tgt} compared to peers?",
                            expected_route="audit",
                        ),
                    ],
                )
            if kind == "deal_ambiguity" or "price_usd" in col_set_lower:
                return RouteDecision(
                    route="ambiguous",
                    confidence=0.92,
                    reason="'Best deals' can mean either the lowest listed sticker price (exact SQL lookup) or the largest discount below TabPFN-4's fair market value (prediction audit).",
                    router_source="deterministic_guard",
                    router_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    clarify_options=[
                        ClarificationOption(
                            label="∑ Lowest listed sticker price (Lookup)",
                            rewritten_question="Which 5 cars have the lowest listed price_usd?",
                            expected_route="lookup",
                        ),
                        ClarificationOption(
                            label="⚡ Biggest discount below TabPFN-4 fair price (Audit)",
                            rewritten_question="Which 5 cars are most underpriced compared to peers?",
                            expected_route="audit",
                        ),
                    ],
                )
            return RouteDecision(
                route="ambiguous",
                confidence=0.91,
                reason="This question could ask for recorded past sales performance (SQL lookup) or upcoming pre-Christmas stockout risk (TabPFN-4 forecast).",
                router_source="deterministic_guard",
                router_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                clarify_options=[
                    ClarificationOption(
                        label="∑ Recorded historical sales (Lookup)",
                        rewritten_question="What were the total completed units_sold_14d in November 2011?",
                        expected_route="lookup",
                    ),
                    ClarificationOption(
                        label="∑+⚡ Pre-Christmas stockout risk (TabPFN-4)",
                        rewritten_question="Which open items have the highest chance of running out before Dec 24?",
                        expected_route="compound",
                    ),
                ],
            )

    row_refs = focus_rows if focus_rows else _extract_row_ref(df, q)
    supply_cols = _pick_supply_cols(col_names)
    target_col = _pick_primary_target(df, profile, q)

    # 3. Compound supply-vs-demand stockout check
    if _COMPOUND_STOCKOUT_RE.search(q):
        if not supply_cols:
            return RouteDecision(
                route="out_of_scope",
                confidence=0.93,
                reason="Answering stockout risk requires on-hand inventory columns, which are not present in this sheet.",
                router_source="deterministic_guard",
                router_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                missing_concept="on-hand stock / inventory level",
            )
        stock_expr = " + ".join(f"COALESCE({_q(c)}, 0)" for c in supply_cols)
        where_clause = (
            f"_row_index IN ({','.join(map(str, row_refs))})"
            if row_refs
            else f"{_q(target_col)} IS NULL"
        )
        top_k = _top_k(q, None if row_refs else 10)
        return RouteDecision(
            route="compound",
            confidence=0.95,
            reason=(
                f"There is no 'will_run_out' column: we must look up available supply ({' + '.join(supply_cols)}) "
                f"and integrate TabPFN-4's 4,992-bin predictive distribution over `{target_col}` to get P(Demand > Supply)."
            ),
            router_source="deterministic_guard",
            router_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            target_col=target_col,
            task_type="regression",
            row_filter_sql=where_clause,
            target_row_indices=row_refs,
            stock_expr_sql=stock_expr,
            threshold_op="gt",
            top_k=top_k,
            sort_desc=True,
        )

    # 4. Zero-NaN Counterfactual / Fair-Value Audit check
    if _AUDIT_CUES_RE.search(q):
        overrides: dict[str, Any] = {}
        m_mi = re.search(r"(\d[\d,]*)\s*(?:miles|mi\b|km)", ql)
        if m_mi and "mileage_mi" in col_names and ("what if" in ql or "instead" in ql or "had " in ql):
            overrides["mileage_mi"] = int(m_mi.group(1).replace(",", ""))
        m_pr = re.search(r"[£$€]\s*(\d+(?:\.\d+)?)", q)
        if m_pr and "unit_price_gbp" in col_names and ("what if" in ql or "drop" in ql or "lower" in ql or "raise" in ql):
            overrides["unit_price_gbp"] = float(m_pr.group(1))

        want_underpriced = bool(re.search(r"\b(underpriced|bargain|below\s+market)\b", ql))
        where_clause = f"_row_index IN ({','.join(map(str, row_refs))})" if row_refs else "1=1"
        top_k = _top_k(q, None if row_refs else 10)
        return RouteDecision(
            route="audit",
            confidence=0.94,
            reason=(
                f"Every cell in `{target_col}` is already filled, yet judging fair value / counterfactual change requires "
                f"holding the queried row(s) out of TabPFN-4's context and comparing against P({target_col} | peers)."
            ),
            router_source="deterministic_guard",
            router_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            target_col=target_col,
            task_type="regression",
            row_filter_sql=where_clause,
            target_row_indices=row_refs,
            what_if_overrides=overrides,
            top_k=top_k,
            sort_desc=not want_underpriced,
        )

    # 5. Missing/Future Target Prediction check
    row_has_null_target = bool(
        row_refs and target_col in df.columns and df.iloc[row_refs][target_col].isna().any()
    )
    if _PREDICT_CUES_RE.search(q) or row_has_null_target:
        where_clause = (
            f"_row_index IN ({','.join(map(str, row_refs))})"
            if row_refs
            else (f"{_q(target_col)} IS NULL" if target_col in profile.partially_null_cols else "1=1")
        )
        top_k = _top_k(q, None if row_refs else 10)
        return RouteDecision(
            route="predict",
            confidence=0.94,
            reason=f"The requested `{target_col}` outcome is unrecorded for the target window/row, so TabPFN-4 estimates it from historical labeled rows.",
            router_source="deterministic_guard",
            router_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            target_col=target_col,
            row_filter_sql=where_clause,
            target_row_indices=row_refs,
            top_k=top_k,
            sort_desc=True,
        )

    # 6. Exact SQL Lookup Synthesis (handles common analytical lookup questions cleanly offline)
    sql = _synthesize_lookup_sql(df, profile, q, row_refs)
    if sql is None:
        return RouteDecision(
            route="out_of_scope",
            confidence=0.5,
            reason="The offline rules cannot turn this question into SQL. Connect an LLM, or name a column in the question.",
            router_source="deterministic_guard",
            router_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            missing_concept="an LLM connection for this question",
        )
    return RouteDecision(
        route="lookup",
        confidence=0.95,
        reason="The answer is already recorded in the sheet, so an exact SQL query reads it. No prediction needed.",
        router_source="deterministic_guard",
        router_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        sql_query=sql,
        excel_equivalent="=SUMIFS(...) / =FILTER(...)",
    )


def _synthesize_lookup_sql(
    df: pd.DataFrame,
    profile: TableProfile,
    question: str,
    row_refs: list[int] | None,
) -> str | None:
    """SQL for common lookups. Returns None when the rules do not understand the question."""
    ql = question.lower()
    cols = set(df.columns)

    # Direct single-row lookup
    if row_refs and len(row_refs) == 1:
        r = row_refs[0]
        for c in df.columns:
            if _mentions(question, c) or (c == "price_usd" and "price" in ql) or (c == "stock_on_hand" and "stock" in ql):
                return f"SELECT {_q(c)} FROM sheet WHERE _row_index = {r}"
        return f"SELECT * FROM sheet WHERE _row_index = {r}"

    # Holiday Warehouse lookup patterns
    if "units_sold_14d" in cols:
        conds = ["units_sold_14d IS NOT NULL"]
        if "november" in ql or "2011-11" in ql:
            conds.append("period_month = '2011-11'")
        elif "october" in ql or "2011-10" in ql:
            conds.append("period_month = '2011-10'")
        elif "summer" in ql or "july" in ql:
            conds.append("period_month = '2011-07'")

        if "wooden" in ql:
            conds.append("(category = 'Wooden Toys & Games' OR UPPER(item_name) LIKE '%WOODEN%')")
        elif "christmas" in ql and "decor" in ql:
            conds.append("category = 'Christmas Decor'")
        elif "kitchen" in ql or "tea" in ql:
            conds.append("category = 'Kitchen & Tea Gifts'")

        where = " AND ".join(conds)
        if "how many" in ql and ("sku" in ql or "distinct" in ql or "products" in ql or "items" in ql) and "units" not in ql and "sold" not in ql:
            return f"SELECT COUNT(DISTINCT sku) AS n_skus FROM sheet WHERE {where}"
        if "average" in ql or "mean" in ql:
            if "price" in ql:
                return "SELECT ROUND(AVG(unit_price_gbp), 2) AS avg_price_gbp FROM sheet WHERE window_status = 'OPEN_PRE_XMAS'"
            return f"SELECT ROUND(AVG(units_sold_14d), 2) AS avg_units_sold FROM sheet WHERE {where}"
        if "top" in ql or "most" in ql or "best-selling" in ql or "highest" in ql:
            return (
                f"SELECT sku, item_name, CAST(SUM(units_sold_14d) AS BIGINT) AS total_units "
                f"FROM sheet WHERE {where} GROUP BY sku, item_name ORDER BY total_units DESC LIMIT 5"
            )
        if "stock_on_hand" in ql or ("how much stock" in ql) or ("total stock" in ql):
            return "SELECT SUM(stock_on_hand) AS total_stock_on_hand FROM sheet WHERE window_status = 'OPEN_PRE_XMAS'"
        if re.search(r"\b(units?|sold|sales|sell|demand)\b", ql.replace("_", " ")):
            return f"SELECT CAST(SUM(units_sold_14d) AS BIGINT) AS total_units_sold FROM sheet WHERE {where}"
        return None

    # Used-Car Market lookup patterns
    if "price_usd" in cols:
        conds = ["1=1"]
        for mk in ("Cadillac", "Saab", "Buick", "Chevy", "Pontiac", "Saturn"):
            if mk.lower() in ql:
                conds.append(f"LOWER(make) = '{mk.lower()}'")
        for bd in ("Convertible", "Coupe", "Hatchback", "Sedan", "Wagon"):
            if bd.lower() in ql:
                conds.append(f"LOWER(body_style) = '{bd.lower()}'")
        if "leather" in ql:
            conds.append("leather_seats = 'Yes'")
        if "cruise" in ql:
            conds.append("cruise_control = 'Yes'")
        m_under = re.search(r"under\s+\$?([\d,]+)\s*(miles|mi|km)?", ql)
        if m_under:
            val = float(m_under.group(1).replace(",", ""))
            if m_under.group(2) or "mileage" in ql:
                conds.append(f"mileage_mi < {int(val)}")
            else:
                conds.append(f"price_usd < {val}")
        where = " AND ".join(conds)
        if "how many" in ql or "count" in ql:
            return f"SELECT COUNT(*) AS matching_cars FROM sheet WHERE {where}"
        if "average" in ql or "mean" in ql:
            col = "mileage_mi" if "mileage" in ql else "price_usd"
            return f"SELECT ROUND(AVG({col}), 2) AS avg_{col} FROM sheet WHERE {where}"
        if "cheapest" in ql or "lowest" in ql:
            return f"SELECT listing_id, make, body_style, mileage_mi, price_usd FROM sheet WHERE {where} ORDER BY price_usd ASC LIMIT 5"
        if "most expensive" in ql or "highest" in ql:
            return f"SELECT listing_id, make, body_style, mileage_mi, price_usd FROM sheet WHERE {where} ORDER BY price_usd DESC LIMIT 5"
        if "price" in ql or "cost" in ql:
            return f"SELECT ROUND(AVG(price_usd), 2) AS avg_price_usd, COUNT(*) AS n_cars FROM sheet WHERE {where}"
        return None

    # Any other table: an aggregate over a column the question names, or a plain row count
    named = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and _mentions(question, c)]
    if named:
        c0 = max(named, key=len)
        for words, fn in (
            (("average", "mean"), "AVG"),
            (("total", "sum"), "SUM"),
            (("highest", "max", "largest", "most"), "MAX"),
            (("lowest", "min", "smallest", "cheapest", "least"), "MIN"),
        ):
            if any(re.search(rf"\b{w}", ql) for w in words):
                return f"SELECT ROUND({fn}({_q(c0)}), 2) AS result FROM sheet"
        return None
    if re.search(r"\bhow many rows\b|\brow count\b|\bnumber of rows\b", ql):
        return "SELECT COUNT(*) AS row_count FROM sheet"
    return None


def naive_nan_date_route(df: pd.DataFrame, profile: TableProfile, question: str) -> str:
    """Reference implementation of the standard competitor heuristic ('NaNs or future dates/words => predict, else lookup').

    Included strictly for the ablation benchmark (`scripts/run_benchmark.py`) to measure why
    binary future/NaN heuristics fail on zero-NaN counterfactual audits, compound stockout
    queries, ambiguities, and out-of-scope traps.
    """
    ql = question.lower()
    has_future_word = bool(re.search(r"\b(will|forecast|predict|next|upcoming|future)\b", ql))
    has_null_target = len(profile.partially_null_cols) > 0
    if has_future_word and has_null_target:
        return "predict"
    return "lookup"


class TinselRouter:
    """Routes spreadsheet formulas and natural-language table queries across the 5 epistemic paths."""

    def __init__(self, llm: LLMBridge | None = None, prefer_jev: bool = False) -> None:
        self.llm = llm or LLMBridge()
        self.prefer_jev = prefer_jev

    def route(
        self,
        df: pd.DataFrame,
        profile: TableProfile,
        question: str,
        focus_rows: list[int] | None = None,
    ) -> RouteDecision:
        pdict = profile.to_prompt_dict(df=df, focus_rows=focus_rows)
        # Structural schema fingerprint invariant to single-cell value edits (so live cell edits hit
        # the cached RouteDecision in <0.2ms instead of re-spawning an 8s LLM subprocess!).
        stable_schema_profile = {
            "table_name": profile.name,
            "has_any_nulls": profile.has_any_nulls,
            "columns_with_missing_outcomes": profile.partially_null_cols,
            "date_column": profile.date_col,
            "entity_label_column": profile.entity_col,
            "identifier_columns": profile.id_cols,
            "columns": [
                {"name": c.name, "kind": c.semantic_kind, "dtype": c.dtype, "has_nulls": c.n_missing > 0}
                for c in profile.columns
            ],
        }

        # Optional TypeSafe Jev fast-path check when configured and confident (>= 0.82)
        jev_hint: str | None = None
        if self.prefer_jev:
            try:
                jev_res = query_jev_router(question, pdict)
                if jev_res is not None:
                    best_route, probs, _ = jev_res
                    if probs.get(best_route, 0.0) >= 0.82:
                        jev_hint = f"TypeSafe Jev System-1 confidence={probs[best_route]:.2f} for route={best_route!r}."
            except Exception:
                jev_hint = None

        has_explicit_row_mention = bool(_extract_row_ref(df, question))
        user_payload = {
            "user_question": question,
            "scoped_to_selected_rows": bool(focus_rows),
            "table_profile": pdict if has_explicit_row_mention else stable_schema_profile,
        }
        if jev_hint:
            user_payload["system1_jev_hint"] = jev_hint

        try:
            raw_obj, src, dt_ms = self.llm.complete_json(
                namespace="router_v1",
                system=ROUTER_SYSTEM_PROMPT,
                prompt=json.dumps(user_payload, ensure_ascii=False),
            )
            dec = self._coerce_decision(raw_obj, src, dt_ms, df, profile, question, focus_rows)
            return dec
        except Exception as exc:
            dec = deterministic_route(df, profile, question, focus_rows=focus_rows)
            if self.llm.detect_provider():  # a configured LLM failed: say so instead of hiding it
                dec.router_source = f"deterministic_guard (LLM failed: {type(exc).__name__})"
            return dec

    def _coerce_decision(
        self,
        obj: dict[str, Any],
        src: str,
        dt_ms: float,
        df: pd.DataFrame,
        profile: TableProfile,
        question: str,
        focus_rows: list[int] | None,
    ) -> RouteDecision:
        route_raw = str(obj.get("route") or "").strip().lower()
        mapping = {
            "lookup": "lookup",
            "lookup_sql": "lookup",
            "sql": "lookup",
            "predict": "predict",
            "prediction": "predict",
            "forecast": "predict",
            "audit": "audit",
            "counterfactual": "audit",
            "fair_value": "audit",
            "compound": "compound",
            "compound_decision": "compound",
            "ambiguous": "ambiguous",
            "clarify": "ambiguous",
            "out_of_scope": "out_of_scope",
            "unanswerable": "out_of_scope",
        }
        if route_raw not in mapping:
            raise ValueError(f"Router returned an unknown route: {route_raw!r}")
        route = mapping[route_raw]

        clarify_opts = []
        for opt in obj.get("clarify_options") or []:
            if isinstance(opt, dict) and opt.get("label") and opt.get("rewritten_question"):
                er = mapping.get(str(opt.get("expected_route") or "lookup").lower(), "lookup")
                if er not in ("lookup", "predict", "audit", "compound"):
                    er = "lookup"
                clarify_opts.append(
                    ClarificationOption(
                        label=str(opt["label"]),
                        rewritten_question=str(opt["rewritten_question"]),
                        expected_route=er,  # type: ignore[arg-type]
                    )
                )

        # Resolve target_col case-insensitively against real DataFrame columns
        col_lookup = {c.lower(): c for c in df.columns}
        raw_target = obj.get("target_col")
        resolved_target = None
        if raw_target:
            resolved_target = raw_target if raw_target in df.columns else col_lookup.get(str(raw_target).lower())
        if route in ("predict", "audit", "compound") and not resolved_target:
            resolved_target = _pick_primary_target(df, profile, question)

        # Ground focus_rows when formula is placed inside specific spreadsheet row(s)
        target_rows = focus_rows if focus_rows else _extract_row_ref(df, question)
        row_filter_sql = obj.get("row_filter_sql")
        if focus_rows and route in ("predict", "audit", "compound"):
            row_filter_sql = f"_row_index IN ({','.join(map(str, focus_rows))})"

        # Guard: if route=='compound' but stock_expr_sql missing, synthesize from supply columns
        stock_expr = obj.get("stock_expr_sql")
        if route == "compound" and not stock_expr:
            scols = _pick_supply_cols(list(df.columns))
            if scols:
                stock_expr = " + ".join(f"COALESCE({_q(c)}, 0)" for c in scols)
            else:
                route = "out_of_scope"
                obj["missing_concept"] = "on-hand inventory / stock columns"

        # Guard: if route=='lookup' and sql_query is missing, synthesize fallback SQL
        sql_q = obj.get("sql_query")
        if route == "lookup" and not sql_q:
            sql_q = _synthesize_lookup_sql(df, profile, question, target_rows)
            if not sql_q:
                raise ValueError("Router chose lookup without SQL")

        # Guard: if route=='ambiguous' and clarify_options empty, pull deterministic options
        if route == "ambiguous" and not clarify_opts:
            det = deterministic_route(df, profile, "Is this doing well?", focus_rows)
            clarify_opts = det.clarify_options

        return RouteDecision(
            route=route,  # type: ignore[arg-type]
            confidence=float(min(1.0, max(0.0, float(obj.get("confidence") or 0.9)))),
            reason=str(obj.get("reason") or "Routed by epistemic analysis of query and schema."),
            router_source=src,
            router_latency_ms=round(dt_ms, 1),
            sql_query=sql_q,
            excel_equivalent=obj.get("excel_equivalent"),
            target_col=resolved_target,
            task_type=obj.get("task_type") if obj.get("task_type") in ("regression", "classification") else None,
            row_filter_sql=row_filter_sql,
            target_row_indices=target_rows,
            stock_expr_sql=stock_expr,
            threshold_op=obj.get("threshold_op") if obj.get("threshold_op") in ("gt", "lt", "gte", "lte") else ("gt" if route == "compound" else None),
            threshold_value=float(obj["threshold_value"]) if obj.get("threshold_value") is not None else None,
            exclude_cols=[str(c) for c in (obj.get("exclude_cols") or []) if str(c) in df.columns],
            what_if_overrides=dict(obj.get("what_if_overrides") or {}),
            top_k=int(obj["top_k"]) if obj.get("top_k") is not None else None,
            sort_desc=bool(obj.get("sort_desc", True)),
            clarify_options=clarify_opts,
            missing_concept=obj.get("missing_concept"),
        )
