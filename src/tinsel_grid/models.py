"""Typed contracts shared by the =TINSEL() browser grid, CLI, and MCP server."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RouteKind = Literal[
    "lookup",
    "predict",
    "audit",
    "compound",
    "ambiguous",
    "out_of_scope",
]


class ClarificationOption(BaseModel):
    label: str
    rewritten_question: str
    expected_route: Literal["lookup", "predict", "audit", "compound"]


class RouteDecision(BaseModel):
    route: RouteKind
    confidence: float = Field(ge=0.0, le=1.0, default=0.9)
    reason: str
    router_source: str = "deterministic"
    router_latency_ms: float = 0.0
    sql_query: str | None = None
    excel_equivalent: str | None = None
    target_col: str | None = None
    task_type: Literal["regression", "classification"] | None = None
    positive_class: str | int | float | None = None
    row_filter_sql: str | None = None
    target_row_indices: list[int] | None = None
    stock_expr_sql: str | None = None
    threshold_op: Literal["gt", "lt", "gte", "lte"] | None = None
    threshold_value: float | None = None
    exclude_cols: list[str] = Field(default_factory=list)
    what_if_overrides: dict[str, Any] = Field(default_factory=dict)
    top_k: int | None = None
    sort_desc: bool = True
    clarify_options: list[ClarificationOption] = Field(default_factory=list)
    missing_concept: str | None = None


class LeakageFlag(BaseModel):
    column: str
    kind: Literal["identifier", "post_outcome_name", "statistical_twin", "constant"]
    score: float | None = None
    reason: str


class PreflightReport(BaseModel):
    ok: bool
    error_code: str | None = None
    error_message: str | None = None
    model_version: str = "TabPFN-4 (v4_default, fit_with_cache)"
    task_type: Literal["regression", "classification"] = "regression"
    target_col: str = ""
    n_total_rows: int = 0
    n_train_rows: int = 0
    n_predict_rows: int = 0
    n_features_used: int = 0
    n_classes: int | None = None
    max_rows_limit: int = 10_000_000
    max_cols_limit: int = 23_000
    feature_cols: list[str] = Field(default_factory=list)
    dropped_id_cols: list[str] = Field(default_factory=list)
    quarantined_leakage_cols: list[LeakageFlag] = Field(default_factory=list)
    estimated_tokens: int = 0
    warnings: list[str] = Field(default_factory=list)


class HoldoutMetrics(BaseModel):
    split_strategy: str = "held-out validation"
    n_val_rows: int = 0
    primary_metric: str = "MAE"
    tabpfn_primary: float = 0.0
    baseline_primary: float = 0.0
    gbdt_primary: float | None = None
    secondary_metric: str = "RMSE"
    tabpfn_secondary: float = 0.0
    baseline_secondary: float = 0.0
    interval_80_coverage: float | None = None
    beats_baseline: bool = True


class FeatureDriver(BaseModel):
    feature: str
    feature_value: Any = None
    importance: float
    direction: str = ""


class CellPrediction(BaseModel):
    row_index: int
    entity_label: str
    display_value: str
    numeric_value: float
    unit: str = ""
    q10: float | None = None
    q50: float | None = None
    q90: float | None = None
    observed_value: float | None = None
    fair_gap: float | None = None
    posterior_percentile: float | None = None
    available_supply: float | None = None
    exceedance_prob: float | None = None
    verdict_badge: str = ""
    posterior_grid: list[float] | None = None
    posterior_density: list[float] | None = None
    top_drivers: list[FeatureDriver] = Field(default_factory=list)


class TinselResponse(BaseModel):
    question: str
    badge: str
    status_code: str = "OK"  # OK | #CLARIFY? | #NO_DATA! | #FIT_LIMIT! | #LOW_SIGNAL
    headline_value: str
    summary_text: str
    route: RouteDecision
    sql_rows: list[dict[str, Any]] | None = None
    scalar_value: float | int | None = None  # single-number lookups, so =TINSEL(...)*2 works
    preflight: PreflightReport | None = None
    holdout: HoldoutMetrics | None = None
    predictions: list[CellPrediction] = Field(default_factory=list)
    global_drivers: list[FeatureDriver] = Field(default_factory=list)
    backend_used: str = "duckdb"
    fit_cache_hit: bool = False
    origin: str = ""  # stored | live_kv | live_fit (TabPFN routes only)
    wall_ms: float = 0.0
    tokens_used: int = 0
    warning_triangles: list[str] = Field(default_factory=list)
