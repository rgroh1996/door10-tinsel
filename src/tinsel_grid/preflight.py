"""TabPFN-4 fit check, row/column/class limit validator, token quoter, and leakage firewall."""

from __future__ import annotations

import re
from typing import Callable, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from tinsel_grid.models import LeakageFlag, PreflightReport
from tinsel_grid.profiler import TableProfile

_POST_OUTCOME_RE = re.compile(
    r"(^forward_|^future_|^post_|_after_|actual_outcome|actual_stockout|"
    r"emergency_airfreight_triggered|post_audit_|settled_total|leak_)",
    re.IGNORECASE,
)
_CONTINUOUS_HINT_RE = re.compile(
    r"(price|amount|cost|revenue|sales|units|demand|qty|quantity|delay|minutes|hours|area|mileage|rent|tax|total|value|score)",
    re.IGNORECASE,
)


def infer_task_type(y: pd.Series, target_col: str, hint: str | None = None) -> Literal["regression", "classification"]:
    clean = y.dropna()
    if len(clean) == 0:
        return "regression"
    # The data overrules the router's hint: text cannot be regressed, a continuous number is not a class.
    if pd.api.types.is_bool_dtype(clean) or not pd.api.types.is_numeric_dtype(clean):
        return "classification"
    n_uniq = int(clean.nunique())
    if hint == "classification" and n_uniq <= 20:
        return "classification"
    if hint == "regression":
        return "regression"
    if n_uniq == 2:
        return "classification"
    if pd.api.types.is_integer_dtype(clean) and n_uniq <= 10 and not _CONTINUOUS_HINT_RE.search(target_col):
        return "classification"
    return "regression"


def _univariate_leakage_score(
    s_train: pd.Series,
    y_train: pd.Series,
    task_type: Literal["regression", "classification"],
) -> tuple[float, str] | None:
    """Return (score, metric_label) if `s_train` is a near-deterministic statistical twin of `y_train`."""
    valid = s_train.notna() & y_train.notna()
    if int(valid.sum()) < 25:
        return None
    x = s_train[valid]
    y = y_train[valid]

    if task_type == "regression":
        y_num = pd.to_numeric(y, errors="coerce")
        if pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x):
            x_num = pd.to_numeric(x, errors="coerce")
            if float(x_num.std() or 0.0) <= 1e-12 or float(y_num.std() or 0.0) <= 1e-12:
                return None
            r = float(np.corrcoef(x_num.to_numpy(dtype=float), y_num.to_numpy(dtype=float))[0, 1])
            r2 = r * r
            if np.isfinite(r2) and r2 >= 0.975:
                return round(r2, 4), f"univariate R²={r2:.3f}"
        else:
            n_u = int(x.nunique())
            if 1 < n_u < max(10, int(0.35 * len(x))):
                total_var = float(y_num.var())
                if total_var > 1e-12:
                    within_var = float(y_num.groupby(x, observed=True).transform(lambda g: g - g.mean()).var())
                    eta2 = 1.0 - within_var / total_var
                    if np.isfinite(eta2) and eta2 >= 0.985:
                        return round(eta2, 4), f"category η²={eta2:.3f}"
    else:
        classes = list(y.unique())
        if len(classes) == 2 and pd.api.types.is_numeric_dtype(x):
            x_num = pd.to_numeric(x, errors="coerce")
            if float(x_num.std() or 0.0) > 1e-12:
                y_bin = (y == classes[1]).astype(int).to_numpy()
                try:
                    auc = float(roc_auc_score(y_bin, x_num.to_numpy(dtype=float)))
                    sym_auc = max(auc, 1.0 - auc)
                    if sym_auc >= 0.992:
                        return round(sym_auc, 4), f"univariate AUC={sym_auc:.3f}"
                except ValueError:
                    pass
        elif not pd.api.types.is_numeric_dtype(x):
            n_u = int(x.nunique())
            if 1 < n_u < max(10, int(0.4 * len(x))):
                # Check deterministic 1-to-1 category -> target mapping
                purity = float(y.groupby(x, observed=True).apply(lambda g: g.value_counts(normalize=True).iloc[0]).mean())
                if purity >= 0.995:
                    return round(purity, 4), f"category purity={purity:.3f}"
    return None


def run_preflight(
    df: pd.DataFrame,
    profile: TableProfile,
    target_col: str,
    train_mask: pd.Series,
    predict_mask: pd.Series,
    *,
    task_type_hint: str | None = None,
    explicit_exclude: list[str] | None = None,
    backend_mode: str = "tabpfn4_kv",
    max_budget_tokens: int = 1_000_000,
    n_model_calls: int = 5,
    quote_fn: Callable[[pd.DataFrame, pd.DataFrame, str], int] | None = None,
) -> PreflightReport:
    """Validate TabPFN-4 operational constraints and quarantine ID / leakage columns before fit."""
    # Case-insensitive column resolution
    col_map = {c.lower(): c for c in df.columns}
    resolved_target = target_col if target_col in df.columns else col_map.get((target_col or "").lower(), "")
    if not resolved_target:
        return PreflightReport(
            ok=False,
            error_code="#NO_TARGET!",
            error_message=f"Target column {target_col!r} does not exist in sheet ({list(df.columns)}).",
            target_col=target_col or "",
            n_total_rows=len(df),
        )

    y_all = df[resolved_target]
    clean_train_mask = train_mask & y_all.notna()
    n_train = int(clean_train_mask.sum())
    n_pred = int(predict_mask.sum())

    if n_train < 15:
        return PreflightReport(
            ok=False,
            error_code="#TOO_FEW_ROWS!",
            error_message=f"TabPFN-4 needs at least 15 labeled rows to learn context; found {n_train}.",
            target_col=resolved_target,
            n_total_rows=len(df),
            n_train_rows=n_train,
            n_predict_rows=n_pred,
        )
    if n_pred < 1:
        return PreflightReport(
            ok=False,
            error_code="#EMPTY_QUERY!",
            error_message="No matching target rows to score.",
            target_col=resolved_target,
            n_total_rows=len(df),
            n_train_rows=n_train,
            n_predict_rows=0,
        )

    task_type = infer_task_type(y_all[clean_train_mask], resolved_target, task_type_hint)
    max_rows = 1_000_000 if backend_mode == "official_mcp" else (4_000_000 if backend_mode == "tabpfn4_kv" else 10_000_000)
    max_cols = 23_000
    model_label = (
        "Prior Labs Official MCP (TabPFN v4)"
        if backend_mode == "official_mcp"
        else "TabPFN-4 (v4_default, fit_with_cache)"
    )

    if n_train > max_rows:
        return PreflightReport(
            ok=False,
            error_code="#FIT_LIMIT!",
            error_message=f"Training rows ({n_train:,}) exceed {model_label} limit ({max_rows:,}).",
            model_version=model_label,
            task_type=task_type,
            target_col=resolved_target,
            n_total_rows=len(df),
            n_train_rows=n_train,
            n_predict_rows=n_pred,
            max_rows_limit=max_rows,
            max_cols_limit=max_cols,
        )

    n_classes: int | None = None
    if task_type == "classification":
        vc = y_all[clean_train_mask].value_counts()
        n_classes = int(len(vc))
        if n_classes < 2 or n_classes > 160:
            return PreflightReport(
                ok=False,
                error_code="#FIT_LIMIT!",
                error_message=f"Classification requires 2..160 classes; found {n_classes}.",
                model_version=model_label,
                task_type=task_type,
                target_col=resolved_target,
                n_total_rows=len(df),
                n_train_rows=n_train,
                n_predict_rows=n_pred,
                n_classes=n_classes,
            )
        if int(vc.min()) < 2:
            return PreflightReport(
                ok=False,
                error_code="#TOO_FEW_ROWS!",
                error_message=f"Rarest target class {vc.idxmin()!r} has only {int(vc.min())} row(s); need ≥2.",
                model_version=model_label,
                task_type=task_type,
                target_col=resolved_target,
                n_total_rows=len(df),
                n_train_rows=n_train,
                n_predict_rows=n_pred,
                n_classes=n_classes,
            )

    explicit_excl_set = {c.lower() for c in (explicit_exclude or [])}
    id_set = set(profile.id_cols) | {"_row_index"}
    dropped_ids: list[str] = []
    leak_flags: list[LeakageFlag] = []
    feature_cols: list[str] = []
    warnings: list[str] = []

    y_train = y_all[clean_train_mask]
    train_df = df.loc[clean_train_mask]
    pred_df = df.loc[predict_mask]
    open_df = df.loc[y_all.isna()]

    for col in df.columns:
        if col == resolved_target:
            continue
        if col == "_row_index" or col in id_set:
            if col != "_row_index":
                dropped_ids.append(col)
            continue
        if _POST_OUTCOME_RE.search(col):
            leak_flags.append(
                LeakageFlag(
                    column=col,
                    kind="post_outcome_name",
                    reason=f"Post-outcome / look-ahead column name ({col!r}) quarantined",
                )
            )
            warnings.append(f"Quarantined post-outcome column '{col}'")
            continue
        if col.lower() in explicit_excl_set:
            continue

        s_tr = train_df[col]
        if int(s_tr.dropna().nunique()) <= 1:
            leak_flags.append(
                LeakageFlag(column=col, kind="constant", reason="Constant or all-missing on training rows")
            )
            continue

        # Filled on finished rows but blank on every open row: it is only recorded after the outcome.
        # Checked on all open rows, not just the queried one, so a dragged formula sees the same features.
        if len(open_df) >= 3 and int(open_df[col].notna().sum()) == 0 and int(s_tr.notna().sum()) >= int(0.8 * len(s_tr)):
            leak_flags.append(
                LeakageFlag(
                    column=col,
                    kind="post_outcome_name",
                    reason=f"Column '{col}' is blank on all open rows (recorded only after outcome)",
                )
            )
            warnings.append(f"Excluded post-outcome column '{col}' (blank on open rows)")
            continue

        twin = _univariate_leakage_score(s_tr, y_train, task_type)
        if twin is not None:
            score, label = twin
            leak_flags.append(
                LeakageFlag(
                    column=col,
                    kind="statistical_twin",
                    score=score,
                    reason=f"Near-deterministic target proxy ({label}) quarantined",
                )
            )
            warnings.append(f"Quarantined leaky proxy '{col}' ({label})")
            continue

        feature_cols.append(col)

    if len(feature_cols) == 0:
        return PreflightReport(
            ok=False,
            error_code="#NO_FEATURES!",
            error_message="No valid non-leaking feature columns remain after preflight checks.",
            model_version=model_label,
            task_type=task_type,
            target_col=resolved_target,
            n_total_rows=len(df),
            n_train_rows=n_train,
            n_predict_rows=n_pred,
            dropped_id_cols=dropped_ids,
            quarantined_leakage_cols=leak_flags,
        )

    if len(feature_cols) > max_cols:
        return PreflightReport(
            ok=False,
            error_code="#FIT_LIMIT!",
            error_message=f"Feature count ({len(feature_cols)}) exceeds TabPFN-4 limit ({max_cols}).",
            model_version=model_label,
            task_type=task_type,
            target_col=resolved_target,
            n_total_rows=len(df),
            n_train_rows=n_train,
            n_predict_rows=n_pred,
            n_features_used=len(feature_cols),
            max_cols_limit=max_cols,
        )

    if quote_fn is not None:
        est_tokens = int(quote_fn(train_df[feature_cols], pred_df[feature_cols], task_type))
    else:
        # Analytic conservative upper estimate matching Prior Labs v4 metering formula
        cells = (n_train + n_pred) * max(len(feature_cols), 4)
        est_tokens = max(10_000, int(round(cells * 0.45)))
    est_tokens *= n_model_calls

    if est_tokens > max_budget_tokens:
        return PreflightReport(
            ok=False,
            error_code="#BUDGET_CAP!",
            error_message=f"Estimated TabPFN cost ({est_tokens:,} tokens) exceeds per-call cap ({max_budget_tokens:,}).",
            model_version=model_label,
            task_type=task_type,
            target_col=resolved_target,
            n_total_rows=len(df),
            n_train_rows=n_train,
            n_predict_rows=n_pred,
            n_features_used=len(feature_cols),
            feature_cols=feature_cols,
            dropped_id_cols=dropped_ids,
            quarantined_leakage_cols=leak_flags,
            estimated_tokens=est_tokens,
        )

    return PreflightReport(
        ok=True,
        model_version=model_label,
        task_type=task_type,
        target_col=resolved_target,
        n_total_rows=len(df),
        n_train_rows=n_train,
        n_predict_rows=n_pred,
        n_features_used=len(feature_cols),
        n_classes=n_classes,
        max_rows_limit=max_rows,
        max_cols_limit=max_cols,
        feature_cols=feature_cols,
        dropped_id_cols=dropped_ids,
        quarantined_leakage_cols=leak_flags,
        estimated_tokens=est_tokens,
        warnings=warnings,
    )
