"""TabPFN-4 engine: fits, stores and reuses one full predictive distribution per spreadsheet row.

Everything a cell shows (stockout risk, fair-price verdict, 80% range) is derived from that stored
distribution. Editing stock or a listed price is therefore plain arithmetic, while editing a model
feature asks the KV-cached TabPFN-4 model again.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import warnings
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.special import softmax
from scipy.stats import norm
from sklearn.metrics import accuracy_score, brier_score_loss, mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split

from tinsel_grid.llm import ROOT, load_env_safely
from tinsel_grid.models import CellPrediction, FeatureDriver, HoldoutMetrics, PreflightReport

CACHE_DIR = ROOT / "outputs" / "posteriors"
N_FOLDS = 5  # rows with a known target are scored by a model that never saw their fold
MAX_BATCH = 150  # rows scored per call; a call costs the same for 1 row or 150
N_DRAWS = 3  # perturbation draws per feature for the driver scores
LEVELS = np.concatenate([[0.0005, 0.001, 0.0025], np.linspace(0.005, 0.995, 199), [0.9975, 0.999, 0.9995]])


def is_offline() -> bool:
    """`TINSEL_OFFLINE=1`: no network calls and no writes to the recorded results."""
    return os.environ.get("TINSEL_OFFLINE", "").strip().lower() in ("1", "true", "yes")


def ensure_tabpfn_token() -> str | None:
    if is_offline():
        return None
    load_env_safely()
    tok = os.environ.get("TABPFN_TOKEN") or os.environ.get("TABPFN_API_KEY")
    if tok:
        import tabpfn_client as tc

        tc.set_access_token(tok)
    return tok


def get_monthly_usage_tokens() -> int | None:
    tok = ensure_tabpfn_token()
    if not tok:
        return None
    try:
        import tabpfn_client as tc
        from tabpfn_client.client import ServiceClient

        usage = ServiceClient.get_api_usage(tc.get_access_token())
        return int(usage.get("monthly_usage", 0))
    except Exception:
        return None


def quote_tabpfn_tokens(X_train: pd.DataFrame, X_pred: pd.DataFrame, task_type: str = "regression") -> int:
    tok = ensure_tabpfn_token()
    if tok:
        try:
            import tabpfn_client as tc

            est = tc.estimate_cost(X_train, X_pred, model_version="v4", operation="predict")
            return int(est.estimated_cost)
        except Exception:
            pass
    cells = (len(X_train) + len(X_pred)) * max(X_train.shape[1], 4)
    return max(2_500, int(round(cells * 0.45)))


def _call_with_429_retry(fn, *args, **kwargs):
    for attempt in range(5):
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=".*Optional dependencies 'tabpfn' and 'torch' are required.*",
                )
                return fn(*args, **kwargs)
        except RuntimeError as exc:
            msg = str(exc)
            if "429" in msg or "Rate limit" in msg:
                m = re.search(r"Retry in (\d+)\s*s", msg)
                wait_s = (int(m.group(1)) + 2) if m else (12 * (attempt + 1))
                time.sleep(wait_s)
                continue
            raise
    return fn(*args, **kwargs)


def bar_distribution_cdf(probs: np.ndarray, borders: np.ndarray, threshold: float) -> float:
    """Exact piecewise-linear CDF F(threshold) = P(Y <= threshold) over TabPFN-4's 4,992 bins."""
    if threshold <= borders[0]:
        return 0.0
    if threshold >= borders[-1]:
        return 1.0
    k = int(np.searchsorted(borders, threshold, side="right") - 1)
    k = max(0, min(k, len(probs) - 1))
    mass_below = float(probs[:k].sum())
    width = max(float(borders[k + 1] - borders[k]), 1e-9)
    frac = np.clip((threshold - float(borders[k])) / width, 0.0, 1.0)
    return float(np.clip(mass_below + float(probs[k]) * frac, 0.0, 1.0))


def compress_distribution(probs: np.ndarray, borders: np.ndarray) -> np.ndarray:
    """Values of the BarDistribution at the fixed probability `LEVELS` (4,992 bins -> 205 numbers)."""
    cum = np.concatenate([[0.0], np.cumsum(probs)])
    return np.interp(LEVELS, cum / cum[-1], borders)


def cdf_at(xs: np.ndarray, value: float) -> float:
    """P(Y <= value) for a distribution stored as its values at `LEVELS`."""
    return float(np.interp(value, xs, LEVELS, left=0.0, right=1.0))


def density_curve(
    xs: np.ndarray, extra_point: float | None = None, floor: float | None = None, n_points: int = 48
) -> tuple[list[float], list[float]]:
    """Small smoothed density for the inspector plot, wide enough to include `extra_point`."""
    q10, q90 = (float(np.interp(p, LEVELS, xs)) for p in (0.10, 0.90))
    span = max(q90 - q10, 1e-3)
    lo, hi = q10 - 0.85 * span, q90 + 0.85 * span
    if extra_point is not None and np.isfinite(extra_point):
        lo, hi = min(lo, extra_point - 0.25 * span), max(hi, extra_point + 0.25 * span)
    if floor is not None:
        lo = max(lo, floor)
    edges = np.linspace(lo, hi, n_points + 1)
    mass = np.diff(np.interp(edges, xs, LEVELS, left=0.0, right=1.0))
    grid = 0.5 * (edges[:-1] + edges[1:])
    dens = gaussian_filter1d(mass / (edges[1] - edges[0]), sigma=1.4)
    area = float(np.trapezoid(dens, grid))
    if area > 1e-9:
        dens = dens / area
    return [round(float(x), 3) for x in grid], [float(f"{d:.4g}") for d in dens]


def _canonical(s: pd.Series) -> pd.Series:
    """Text form that does not depend on dtype, so 400 and 400.0 count as the same cell value."""
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s.astype(float).map(repr)
    return s.astype(str).where(s.notna(), "nan")


def _row_keys(df: pd.DataFrame, cols: list[str]) -> list[str]:
    parts = [_canonical(df[c]).tolist() for c in cols]
    return [hashlib.sha256("\x1f".join(vals).encode()).hexdigest()[:16] for vals in zip(*parts)]


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def model_frame(df: pd.DataFrame, cols: list[str], ref: pd.DataFrame | None = None) -> pd.DataFrame:
    """Feature frame with clean dtypes; `ref` (the training frame) decides which columns are numeric."""
    out = {}
    for c in cols:
        s = df[c]
        numeric = pd.api.types.is_numeric_dtype((ref if ref is not None else df)[c])
        out[c] = pd.to_numeric(s, errors="coerce") if numeric else s.astype(str).where(s.notna(), None)
    return pd.DataFrame(out).reset_index(drop=True)


def class_labels(y: pd.Series) -> pd.Series:
    """Class labels as text (1.0 -> '1'), so they survive JSON and match what the user typed."""

    def fmt(v: Any) -> str:
        return str(int(v)) if isinstance(v, (float, np.floating)) and float(v).is_integer() else str(v)

    return y.map(fmt)


@dataclass
class FittedModel:
    estimator: Any
    train_frame: pd.DataFrame


@dataclass
class PosteriorStore:
    """All stored distributions for one (table, target, features) combination."""

    backend: str
    task_type: str
    holdout: HoldoutMetrics | None = None
    classes: list[str] = field(default_factory=list)
    rows: dict[str, dict[str, Any]] = field(default_factory=dict)


class OfficialPriorLabsMCPBridge:
    """Streamable-HTTP MCP client bridge to Prior Labs' official `https://api.priorlabs.ai/mcp/server`."""

    ENDPOINT = "https://api.priorlabs.ai/mcp/server"

    def __init__(self, bearer_token: str | None = None) -> None:
        load_env_safely()
        self.token = (
            bearer_token
            or os.environ.get("PRIOR_LABS_MCP_TOKEN")
            or os.environ.get("TABPFN_TOKEN")
            or os.environ.get("TABPFN_API_KEY")
        )

    def list_remote_tools(self, timeout_s: float = 15.0) -> list[dict[str, Any]]:
        """Negotiate MCP initialize + tools/list over Streamable HTTP."""
        if not self.token:
            raise RuntimeError("Set TABPFN_TOKEN or PRIOR_LABS_MCP_TOKEN to query Official TabPFN MCP.")
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        with httpx.Client(headers=headers, timeout=timeout_s) as client:
            init_resp = client.post(
                self.ENDPOINT,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "clientInfo": {"name": "tinsel-grid", "version": "0.1.0"},
                    },
                },
            )
            init_resp.raise_for_status()
            sid = init_resp.headers.get("mcp-session-id")
            if sid:
                client.headers["mcp-session-id"] = sid
            list_resp = client.post(
                self.ENDPOINT,
                json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            )
            list_resp.raise_for_status()
            body = list_resp.text
            if "data:" in body:
                for line in body.splitlines():
                    if line.startswith("data:"):
                        payload = json.loads(line[5:].strip())
                        return payload.get("result", {}).get("tools", [])
            return list_resp.json().get("result", {}).get("tools", [])


class TabPFNEngine:
    """Fits TabPFN-4 once per table and serves every cell from stored row distributions."""

    def __init__(
        self,
        backend: str = "auto",
        use_disk_cache: bool = True,
    ) -> None:
        """`backend`: 'auto' | 'tabpfn4' | 'surrogate'."""
        self.backend_pref = backend
        self.use_disk_cache = use_disk_cache
        self._models: OrderedDict[str, FittedModel] = OrderedDict()
        self._stores: dict[str, PosteriorStore] = {}
        self._lock = threading.RLock()

    def resolve_backend(self) -> str:
        if self.backend_pref in ("tabpfn4", "surrogate"):
            return self.backend_pref
        return "tabpfn4" if ensure_tabpfn_token() else "surrogate"

    def _new_estimator(self, backend: str, task_type: str, kv_cache: bool = True) -> Any:
        if backend == "tabpfn4":
            ensure_tabpfn_token()
            import tabpfn_client as tc

            fit_mode = "fit_with_cache" if kv_cache else "fit_preprocessors"
            if task_type == "classification":
                return tc.TabPFNClassifier(model_path="v4_default", fit_mode=fit_mode, random_state=42)
            return tc.TabPFNRegressor(model_path="v4_default", fit_mode=fit_mode, random_state=42)

        from lightgbm import LGBMClassifier, LGBMRegressor

        if task_type == "classification":
            return LGBMClassifier(n_estimators=120, learning_rate=0.05, random_state=42, verbose=-1)
        return LGBMRegressor(n_estimators=140, learning_rate=0.05, random_state=42, verbose=-1)

    @staticmethod
    def _prep_lgbm_frames(X_tr: pd.DataFrame, X_te: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        a, b = X_tr.copy(), X_te.copy()
        for c in a.columns:
            if not pd.api.types.is_numeric_dtype(a[c]) or pd.api.types.is_bool_dtype(a[c]):
                cats = sorted(a[c].dropna().astype(str).unique())
                dtype = pd.CategoricalDtype(categories=cats)
                a[c] = a[c].astype(str).where(a[c].notna(), None).astype(dtype)
                b[c] = b[c].astype(str).where(b[c].notna(), None).astype(dtype)
        return a, b

    def _compute_holdout(
        self,
        train_df: pd.DataFrame,
        y_train: pd.Series,
        feature_cols: list[str],
        task_type: Literal["regression", "classification"],
        date_col: str | None,
        backend: str,
    ) -> HoldoutMetrics:
        """Run one honest validation split comparing TabPFN-4 against naive baseline and LightGBM."""
        n = len(train_df)
        val_size = int(np.clip(round(0.2 * n), 4, 300))
        split_label = "20% stratified/random holdout"

        if date_col and date_col in train_df.columns and train_df[date_col].nunique() >= 5:
            # Strictly chronological latest-window holdout when temporal ordering exists!
            order = np.argsort(train_df[date_col].astype(str).to_numpy(), kind="mergesort")
            tr_idx = order[:-val_size]
            va_idx = order[-val_size:]
            split_label = f"chronological latest-{val_size} holdout"
            # Guard against single-class temporal tail in classification
            if task_type == "classification" and y_train.iloc[va_idx].nunique() < 2:
                tr_idx, va_idx = None, None
        else:
            tr_idx, va_idx = None, None

        if tr_idx is None:
            idx_all = np.arange(n)
            if task_type == "classification":
                val_size = max(val_size, int(y_train.nunique()))
                sss = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=42)
                tr_idx, va_idx = next(sss.split(idx_all, y_train))
                split_label = f"stratified {val_size}-row holdout"
            else:
                tr_idx, va_idx = train_test_split(idx_all, test_size=val_size, random_state=42)
                split_label = f"random {val_size}-row holdout"

        X_tr = model_frame(train_df.iloc[tr_idx], feature_cols)
        y_tr = y_train.iloc[tr_idx].reset_index(drop=True)
        X_va = model_frame(train_df.iloc[va_idx], feature_cols, X_tr)
        y_va = y_train.iloc[va_idx].reset_index(drop=True)

        # LightGBM reference check
        X_tr_lgb, X_va_lgb = self._prep_lgbm_frames(X_tr, X_va)

        if task_type == "regression":
            y_tr_f = pd.to_numeric(y_tr, errors="coerce").to_numpy(dtype=float)
            y_va_f = pd.to_numeric(y_va, errors="coerce").to_numpy(dtype=float)
            base_pred = np.full_like(y_va_f, float(np.median(y_tr_f)))
            base_mae = float(mean_absolute_error(y_va_f, base_pred))
            base_rmse = float(np.sqrt(mean_squared_error(y_va_f, base_pred)))

            from lightgbm import LGBMRegressor

            lgb_m = LGBMRegressor(n_estimators=120, learning_rate=0.05, random_state=42, verbose=-1)
            lgb_pred = lgb_m.fit(X_tr_lgb, y_tr_f).predict(X_va_lgb)
            gbdt_mae = float(mean_absolute_error(y_va_f, lgb_pred))

            if backend == "tabpfn4":
                est = self._new_estimator("tabpfn4", "regression", kv_cache=False)
                _call_with_429_retry(est.fit, X_tr, y_tr_f)
                q_out = _call_with_429_retry(est.predict, X_va, output_type="quantiles", quantiles=[0.10, 0.50, 0.90])
                q_arr = np.asarray(q_out, dtype=float)
                if q_arr.ndim == 2 and q_arr.shape[0] == 3 and q_arr.shape[1] == len(y_va_f):
                    q_arr = q_arr.T
                q10, q50, q90 = q_arr[:, 0], q_arr[:, 1], q_arr[:, 2]
            else:
                q50 = lgb_pred
                q10 = LGBMRegressor(
                    objective="quantile", alpha=0.10, n_estimators=100, learning_rate=0.05, random_state=42, verbose=-1
                ).fit(X_tr_lgb, y_tr_f).predict(X_va_lgb)
                q90 = LGBMRegressor(
                    objective="quantile", alpha=0.90, n_estimators=100, learning_rate=0.05, random_state=42, verbose=-1
                ).fit(X_tr_lgb, y_tr_f).predict(X_va_lgb)

            tp_mae = float(mean_absolute_error(y_va_f, q50))
            tp_rmse = float(np.sqrt(mean_squared_error(y_va_f, q50)))
            raw_cov = float(np.mean((y_va_f >= q10) & (y_va_f <= q90)))

            return HoldoutMetrics(
                split_strategy=split_label,
                n_val_rows=len(y_va_f),
                primary_metric="MAE ↓",
                tabpfn_primary=round(tp_mae, 3),
                baseline_primary=round(base_mae, 3),
                gbdt_primary=round(gbdt_mae, 3),
                secondary_metric="RMSE ↓",
                tabpfn_secondary=round(tp_rmse, 3),
                baseline_secondary=round(base_rmse, 3),
                interval_80_coverage=round(raw_cov, 3),
                beats_baseline=bool(tp_mae < base_mae * 0.98),
            )

        # Classification holdout: ROC-AUC for two classes, accuracy for more
        classes = sorted(y_tr.unique())
        if backend == "tabpfn4":
            est = self._new_estimator("tabpfn4", "classification", kv_cache=False)
            _call_with_429_retry(est.fit, X_tr, y_tr)
            probs = np.asarray(_call_with_429_retry(est.predict_proba, X_va), dtype=float)
            probs = probs[:, [[str(c) for c in est.classes_].index(c) for c in classes]]
        else:
            probs = None

        from lightgbm import LGBMClassifier

        lgb_c = LGBMClassifier(n_estimators=120, learning_rate=0.05, random_state=42, verbose=-1).fit(X_tr_lgb, y_tr)
        lgb_probs = np.asarray(lgb_c.predict_proba(X_va_lgb), dtype=float)  # columns follow sorted labels
        probs = lgb_probs if probs is None else probs
        prior = y_tr.value_counts(normalize=True).reindex(classes).to_numpy()
        common = {"split_strategy": split_label, "n_val_rows": len(y_va)}

        if len(classes) == 2 and y_va.nunique() == 2:
            hit = (y_va == classes[1]).astype(int).to_numpy()
            auc = float(roc_auc_score(hit, probs[:, 1]))
            brier, base_brier = (float(brier_score_loss(hit, p)) for p in (probs[:, 1], np.full(len(hit), prior[1])))
            return HoldoutMetrics(
                **common,
                primary_metric="ROC-AUC ↑",
                tabpfn_primary=round(auc, 4),
                baseline_primary=0.5,
                gbdt_primary=round(float(roc_auc_score(hit, lgb_probs[:, 1])), 4),
                secondary_metric="Brier ↓",
                tabpfn_secondary=round(brier, 4),
                baseline_secondary=round(base_brier, 4),
                beats_baseline=bool(auc > 0.53 and brier <= base_brier * 1.02),
            )
        acc, lgb_acc = (
            float(accuracy_score(y_va, np.array(classes)[p.argmax(axis=1)])) for p in (probs, lgb_probs)
        )
        base_acc = float((y_va == classes[int(prior.argmax())]).mean())
        return HoldoutMetrics(
            **common,
            primary_metric="Accuracy ↑",
            tabpfn_primary=round(acc, 4),
            baseline_primary=round(base_acc, 4),
            gbdt_primary=round(lgb_acc, 4),
            secondary_metric="Error ↓",
            tabpfn_secondary=round(1 - acc, 4),
            baseline_secondary=round(1 - base_acc, 4),
            beats_baseline=bool(acc > base_acc),
        )

    # ---- stored posteriors -------------------------------------------------------------------

    def _store_path(self, target_col: str, pool_key: str) -> Path:
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", target_col)[:40]
        return CACHE_DIR / f"{slug}__{pool_key}.json"

    def _load_store(self, target_col: str, pool_key: str, task_type: str, backend: str) -> PosteriorStore:
        key = f"{backend}:{pool_key}"
        if key not in self._stores:
            store = PosteriorStore(backend=backend, task_type=task_type)
            path = self._store_path(target_col, pool_key)
            if backend == "tabpfn4" and self.use_disk_cache and path.exists():
                raw = json.loads(path.read_text())
                store = PosteriorStore(**{**raw, "holdout": HoldoutMetrics(**raw["holdout"])})
            self._stores[key] = store
        return self._stores[key]

    def _save_store(self, target_col: str, pool_key: str, store: PosteriorStore) -> None:
        if store.backend != "tabpfn4" or not self.use_disk_cache or is_offline():
            return
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = self._store_path(target_col, pool_key)
        payload = {**store.__dict__, "holdout": store.holdout.model_dump() if store.holdout else None}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, separators=(",", ":")))
        tmp.replace(path)

    def _get_model(
        self, model_key: str, backend: str, task_type: str, train_df: pd.DataFrame, y: pd.Series, fcols: list[str]
    ) -> tuple[FittedModel, bool]:
        """Return `(model, was_warm)`, fitting with TabPFN-4's KV cache on first use."""
        with self._lock:
            if model_key in self._models:
                self._models.move_to_end(model_key)
                return self._models[model_key], True
        X = model_frame(train_df, fcols)
        y_fit = pd.to_numeric(y).to_numpy(dtype=float) if task_type == "regression" else y.reset_index(drop=True)
        est = self._new_estimator(backend, task_type)
        if backend == "tabpfn4":
            _call_with_429_retry(est.fit, X, y_fit)
        else:
            est.fit(self._prep_lgbm_frames(X, X.head(1))[0], y_fit)
        with self._lock:
            self._models[model_key] = FittedModel(est, X)
            while len(self._models) > 24:
                self._models.popitem(last=False)
            return self._models[model_key], False

    def _score_rows(
        self,
        model: FittedModel,
        X: pd.DataFrame,
        backend: str,
        task_type: str,
        classes: list[str],
        resid_std: float,
    ) -> list[dict[str, Any]]:
        """Two calls: the full distribution for each row, then one batch of perturbed rows for drivers."""
        fcols = list(X.columns)
        ref = model.train_frame

        # Drivers: swap one feature at a time for values from other rows and see how the answer moves.
        rng = np.random.default_rng(42)
        blocks = []
        for col in fcols:
            for _ in range(N_DRAWS):
                pert = X.copy()
                pert[col] = ref[col].iloc[rng.integers(0, len(ref), size=len(X))].to_numpy()
                blocks.append(pert)
        stacked = pd.concat(blocks, ignore_index=True)

        def predict(frame: pd.DataFrame, **kw: Any) -> Any:
            fn = model.estimator.predict if task_type == "regression" else model.estimator.predict_proba
            if backend == "tabpfn4":
                return _call_with_429_retry(fn, frame, **kw)
            return fn(self._prep_lgbm_frames(ref, frame)[1])

        if task_type == "regression":
            if backend == "tabpfn4":
                out = predict(X, output_type="full", quantiles=[0.10, 0.50, 0.90])
                base, median = np.asarray(out["mean"], dtype=float), np.asarray(out["median"], dtype=float)
                borders = np.asarray(out["borders"], dtype=np.float64)
                logits = np.asarray(out["logits"], dtype=np.float64)
                dists = [compress_distribution(softmax(row), borders) for row in logits]
            else:
                base = median = np.asarray(predict(X), dtype=float)
                dists = [m + resid_std * norm.ppf(LEVELS) for m in base]
            pert = np.asarray(predict(stacked), dtype=float)
            records = [{"q50": float(f"{m:.6g}"), "xs": [float(f"{v:.6g}") for v in d]} for m, d in zip(median, dists)]
        else:
            order = [[str(c) for c in model.estimator.classes_].index(c) for c in classes]
            probs = np.asarray(predict(X), dtype=float)[:, order]
            top = probs.argmax(axis=1)
            base = probs[np.arange(len(X)), top]
            pert = np.asarray(predict(stacked), dtype=float)[:, order][np.arange(len(stacked)), np.tile(top, len(blocks))]
            records = [{"probs": [round(float(v), 5) for v in row]} for row in probs]

        delta = base[None, :] - pert.reshape(len(fcols), N_DRAWS, len(X)).mean(axis=1)
        for i, rec in enumerate(records):
            rec["drivers"] = {f: float(f"{delta[j, i]:.4g}") for j, f in enumerate(fcols)}
        return records

    def _fill_store(
        self,
        store: PosteriorStore,
        pool_key: str,
        source: pd.DataFrame,
        pool: pd.DataFrame,
        y: pd.Series,
        folds: pd.Series,
        jobs: dict[str, pd.DataFrame],
        fcols: list[str],
        date_col: str | None,
        target_col: str,
    ) -> bool:
        """Score every row in `jobs` ({fold tag: rows}). Returns True if only warm models were used."""
        backend, task = store.backend, store.task_type
        if store.holdout is None:
            store.classes = sorted(y.unique()) if task == "classification" else []
            store.holdout = self._compute_holdout(pool, y, fcols, task, date_col, backend)
        resid_std = max(store.holdout.tabpfn_secondary, 1e-6)
        numeric_ref = model_frame(pool, fcols)

        def run(tag: str, rows: pd.DataFrame) -> bool:
            keep = folds != int(tag) if tag != "all" else pd.Series(True, index=pool.index)
            model, warm = self._get_model(f"{backend}:{pool_key}@{tag}", backend, task, pool[keep], y[keep], fcols)
            # Read ahead: neighbouring rows ride along for free, so a dragged formula is already answered.
            if tag == "all":
                extra = source[pd.isna(source[target_col])]
            else:
                extra = pool[folds == int(tag)]
            batch = pd.concat([rows[fcols], extra[fcols]]) if len(rows) < MAX_BATCH else rows[fcols]
            X = model_frame(batch, fcols, numeric_ref)
            keys = _row_keys(X, fcols)
            todo = [i for i, k in enumerate(keys) if k not in keys[:i] and f"{k}@{tag}" not in store.rows]
            todo = todo[: max(MAX_BATCH, len(rows))]
            for start in range(0, len(todo), MAX_BATCH):
                part = todo[start : start + MAX_BATCH]
                recs = self._score_rows(model, X.iloc[part].reset_index(drop=True), backend, task, store.classes, resid_std)
                with self._lock:
                    store.rows.update({f"{keys[i]}@{tag}": r for i, r in zip(part, recs)})
            return warm

        with ThreadPoolExecutor(max_workers=N_FOLDS) as pool_exec:
            return all(list(pool_exec.map(lambda kv: run(*kv), jobs.items())))

    # ---- public entry point ------------------------------------------------------------------

    def run_prediction(
        self,
        df: pd.DataFrame,
        preflight: PreflightReport,
        train_mask: pd.Series,
        predict_mask: pd.Series,
        *,
        mode: Literal["predict", "audit", "compound"] = "predict",
        entity_col: str | None = None,
        date_col: str | None = None,
        available_supply_series: pd.Series | None = None,
        threshold_op: str | None = None,
        threshold_value: float | None = None,
        positive_class: Any = None,
        unit: str = "",
        train_source: pd.DataFrame | None = None,
        save: bool = True,
    ) -> dict[str, Any]:
        """Predict the rows in `predict_mask` from the labelled rows in `train_mask`.

        A row that is in both masks (an audit) is scored by the cross-fitting model whose training
        folds exclude it. `train_source` holds the unedited table, so a live edit changes the question
        that is asked, never the examples the model learns from.
        """
        t0 = time.perf_counter()
        target, fcols, task = preflight.target_col, preflight.feature_cols, preflight.task_type
        source = df if train_source is None else train_source

        pool = source.loc[train_mask.index[train_mask & df[target].notna()]]
        y = class_labels(pool[target]) if task == "classification" else pd.to_numeric(pool[target], errors="coerce")
        pool, y = pool[y.notna()], y[y.notna()]
        folds = pd.Series(np.random.default_rng(42).permutation(len(pool)) % N_FOLDS, index=pool.index)
        digest = hashlib.sha256(json.dumps([task, target, fcols]).encode())
        digest.update("".join(_row_keys(model_frame(pool, fcols), fcols)).encode())
        digest.update("\x1f".join(_canonical(y)).encode())
        pool_key = digest.hexdigest()[:20]

        pred_df = df.loc[predict_mask]
        tags = [str(folds[i]) if i in folds.index else "all" for i in pred_df.index]
        keys = [f"{k}@{t}" for k, t in zip(_row_keys(model_frame(pred_df, fcols, model_frame(pool, fcols)), fcols), tags)]

        # Stored TabPFN-4 distributions are used even without a token; otherwise compute the missing ones.
        with self._lock:
            origin, tokens = "stored", 0
            backend = self.resolve_backend()
            store = self._load_store(target, pool_key, task, "surrogate" if self.backend_pref == "surrogate" else "tabpfn4")
            missing = [i for i, k in enumerate(keys) if k not in store.rows]
            if missing and backend != store.backend:
                store = self._load_store(target, pool_key, task, backend)
                missing = [i for i, k in enumerate(keys) if k not in store.rows]
        if missing:
            jobs = {t: pred_df.iloc[[i for i in missing if tags[i] == t]] for t in {tags[i] for i in missing}}
            used_before = get_monthly_usage_tokens() if backend == "tabpfn4" else None
            warm = self._fill_store(store, pool_key, source, pool, y, folds, jobs, fcols, date_col, target)
            used_after = get_monthly_usage_tokens() if backend == "tabpfn4" else None
            if used_before is not None and used_after is not None:
                tokens = max(0, used_after - used_before)
            origin = "live_kv" if warm else "live_fit"
            if save:
                with self._lock:
                    self._save_store(target, pool_key, store)

        floor = 0.0 if task == "regression" and float(y.min()) >= 0 else None
        predictions = []
        for i, (r_idx, row) in enumerate(pred_df.iterrows()):
            rec = store.rows[keys[i]]
            common = {
                "row_index": int(r_idx),
                "entity_label": str(row[entity_col]) if entity_col in df.columns else f"Row {r_idx}",
            }
            sign = 1.0
            if task == "regression":
                supply = float(available_supply_series.loc[r_idx]) if available_supply_series is not None else None
                fields = self._regression_cell(rec, floor, mode, target, row[target], supply, threshold_op, threshold_value, unit)
            else:
                fields, sign = self._classification_cell(rec, store.classes, positive_class, mode, row[target])
            predictions.append(CellPrediction(**common, **fields, top_drivers=self._drivers(rec["drivers"], row, sign)))

        impact = pd.DataFrame([store.rows[k]["drivers"] for k in keys]).abs().mean().nlargest(6)
        return {
            "backend_used": "tabpfn-4" if store.backend == "tabpfn4" else "lightgbm-fallback",
            "origin": origin,
            "fit_cache_hit": origin == "live_kv",
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "tokens_used": tokens,
            "holdout": store.holdout,
            "predictions": predictions,
            "global_drivers": [
                FeatureDriver(feature=str(f), importance=round(float(v), 4), direction="average effect")
                for f, v in impact.items()
            ],
        }

    @staticmethod
    def _drivers(deltas: dict[str, float], row: pd.Series, sign: float) -> list[FeatureDriver]:
        out = []
        for col, delta in sorted(deltas.items(), key=lambda kv: -abs(kv[1]))[:3]:
            val = row[col]
            if pd.isna(val):
                val = None
            elif isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
                val = int(val) if float(val).is_integer() else round(float(val), 2)
            else:
                val = str(val)
            delta *= sign
            direction = "↑ pushes higher" if delta >= 0 else "↓ pushes lower"
            out.append(FeatureDriver(feature=col, feature_value=val, importance=delta, direction=direction))
        return out

    @staticmethod
    def _regression_cell(
        rec: dict[str, Any],
        floor: float | None,
        mode: str,
        target: str,
        observed: Any,
        supply: float | None,
        threshold_op: str | None,
        threshold_value: float | None,
        unit: str,
    ) -> dict[str, Any]:
        """Turn one stored distribution into the numbers and the text shown in a cell."""
        q50 = rec["q50"]
        xs = np.asarray(rec["xs"])  # range, risk and percentile are all read from this one distribution
        lo_cap = -np.inf if floor is None else floor
        q10, q90 = (max(lo_cap, float(np.interp(p, LEVELS, xs))) for p in (0.10, 0.90))
        t = target.lower()
        cur = "$" if "usd" in t else "£" if "gbp" in t else "€" if "eur" in t else unit
        digits = 0 if abs(q50) >= 20 else 2

        def num(v: float) -> str:
            return f"{'-' if v < 0 else ''}{cur}{abs(v):,.{digits}f}"

        out: dict[str, Any] = {"q10": round(q10, 2), "q50": round(q50, 2), "q90": round(q90, 2), "unit": unit}
        marker: float | None = None
        if mode == "compound" and supply is not None:
            marker = supply
            risk = 1.0 - cdf_at(xs, supply)
            out |= {
                "available_supply": round(supply, 2),
                "exceedance_prob": round(risk, 4),
                "numeric_value": round(risk * 100, 1),
                "verdict_badge": "HIGH RISK" if risk >= 0.65 else "TIGHT" if risk >= 0.35 else "SAFE",
                "display_value": f"{risk * 100:.0f}% risk · needs ~{q50:,.0f} [{q10:,.0f}–{q90:,.0f}], has {supply:,.0f}",
            }
        elif mode == "audit" and pd.notna(observed):
            marker = float(observed)
            pct = cdf_at(xs, marker)
            gap = marker - q50
            is_price = any(k in t for k in ("price", "rent", "cost", "fee", "usd", "gbp", "eur"))
            high, low, mid = ("OVERPRICED", "UNDERPRICED", "FAIR") if is_price else ("UNUSUALLY HIGH", "UNUSUALLY LOW", "TYPICAL")
            verdict = high if pct >= 0.90 else low if pct <= 0.10 else mid
            rank = _ordinal(int(np.clip(round(pct * 100), 1, 99)))
            out |= {
                "observed_value": round(marker, 2),
                "fair_gap": round(gap, 2),
                "posterior_percentile": round(pct, 4),
                "numeric_value": round(gap, 2),
                "verdict_badge": verdict,
                "display_value": f"{verdict} · {num(marker)} vs ~{num(q50)} expected ({rank} pct)",
            }
        elif threshold_value is not None and threshold_op in ("gt", "gte", "lt", "lte"):
            marker = float(threshold_value)
            below = cdf_at(xs, marker)
            prob = 1.0 - below if threshold_op in ("gt", "gte") else below
            sym = {"gt": ">", "gte": "≥", "lt": "<", "lte": "≤"}[threshold_op]
            out |= {
                "exceedance_prob": round(prob, 4),
                "numeric_value": round(prob * 100, 1),
                "display_value": f"{prob * 100:.0f}% chance {sym} {num(marker)} · ~{num(q50)} [{num(q10)}–{num(q90)}]",
            }
        else:
            out |= {"numeric_value": round(q50, 2), "display_value": f"~{num(q50)} [{num(q10)}–{num(q90)}]"}
        out["posterior_grid"], out["posterior_density"] = density_curve(xs, marker, floor)
        return out

    @staticmethod
    def _classification_cell(
        rec: dict[str, Any], classes: list[str], positive_class: Any, mode: str, observed: Any
    ) -> tuple[dict[str, Any], float]:
        """Cell fields plus the sign that turns top-class drivers into positive-class drivers."""
        probs = rec["probs"]
        top = int(np.argmax(probs))
        if mode == "audit" and pd.notna(observed):
            seen = class_labels(pd.Series([observed])).iloc[0]
            p_seen = probs[classes.index(seen)] if seen in classes else 0.0
            verdict = "UNUSUAL" if p_seen < 0.10 else "TYPICAL"
            text = f"{verdict} · recorded '{seen}' has {p_seen * 100:.0f}% (expected '{classes[top]}')"
            return {"numeric_value": round(p_seen * 100, 2), "exceedance_prob": round(p_seen, 4), "unit": "%", "verdict_badge": verdict, "display_value": text}, 1.0
        shown = classes.index(str(positive_class)) if str(positive_class) in classes else (1 if len(classes) == 2 else top)
        prob = probs[shown]
        fields = {
            "numeric_value": round(prob * 100, 2),
            "exceedance_prob": round(prob, 4),
            "unit": "%",
            "verdict_badge": classes[top],
            "display_value": f"{prob * 100:.0f}% {classes[shown]}",
        }
        return fields, (1.0 if shown == top else -1.0)
