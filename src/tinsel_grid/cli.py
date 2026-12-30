"""Command-line interface for =TINSEL() (`uv run tinsel ask ...`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from tinsel_grid.agent import TinselAgent
from tinsel_grid.gsheets import clean_question
from tinsel_grid.llm import LLMBridge
from tinsel_grid.profiler import profile_table
from tinsel_grid.tabpfn_engine import TabPFNEngine


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="tinsel",
        description="Ask a question about a table: facts from SQL, predictions from TabPFN-4.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ask = sub.add_parser("ask", help="Ask a lookup, forecast, stockout, or fair-value question on a CSV/XLSX.")
    p_ask.add_argument("file", type=Path, help="Path to .csv, .xlsx, or .parquet table")
    p_ask.add_argument("question", type=str, help="Natural-language question or =TINSEL(...) prompt")
    p_ask.add_argument("--rows", type=str, default="", help="Optional comma-separated 0-based row indices (e.g. 0,1,2)")
    p_ask.add_argument("--backend", choices=["auto", "tabpfn4", "surrogate"], default="auto")
    p_ask.add_argument("--router", choices=["auto", "deterministic"], default="auto")
    p_ask.add_argument("--compare-copilot", action="store_true", help="Also ask a language model alone")
    p_ask.add_argument("--json", action="store_true", help="Print full structured TinselResponse JSON")

    p_prof = sub.add_parser("profile", help="Inspect table schema, null pattern, and date range.")
    p_prof.add_argument("file", type=Path)

    args = parser.parse_args()

    if args.cmd == "profile":
        df = _read_table(args.file)
        prof = profile_table(df, name=args.file.stem)
        print(json.dumps(prof.to_prompt_dict(df=df), indent=2))
        return

    df = _read_table(args.file)
    q = clean_question(args.question)

    focus_rows = [int(x.strip()) for x in args.rows.split(",") if x.strip()] or None
    llm = LLMBridge(provider="none" if args.router == "deterministic" else "auto", allow_live=(args.router != "deterministic"))
    tabpfn = TabPFNEngine(backend=args.backend)
    agent = TinselAgent(llm=llm, tabpfn=tabpfn)

    resp = agent.ask(df, q, table_name=args.file.stem, focus_rows=focus_rows)

    if args.json:
        out = resp.model_dump()
        if args.compare_copilot:
            out["raw_copilot_comparison"] = agent.simulate_raw_copilot(df, q, focus_rows=focus_rows)
        print(json.dumps(out, indent=2))
        return

    print(f"[{resp.badge}] {resp.headline_value}")
    print(f"  Route   : {resp.route.route} ({resp.route.router_source}, conf={resp.route.confidence:.2f})")
    print(f"  Why     : {resp.route.reason}")
    if resp.route.sql_query:
        print(f"  SQL     : {resp.route.sql_query}")
    if resp.preflight:
        pf = resp.preflight
        print(
            f"  FitCheck: {pf.model_version} | task={pf.task_type} | train={pf.n_train_rows:,} | "
            f"predict={pf.n_predict_rows:,} | features={pf.n_features_used}"
        )
    if resp.warning_triangles:
        for w in resp.warning_triangles:
            print(f"  ⚠ Warn  : {w}")
    if resp.holdout:
        ho = resp.holdout
        print(
            f"  Holdout : {ho.primary_metric} = {ho.tabpfn_primary} (simple baseline {ho.baseline_primary}, LightGBM {ho.gbdt_primary}) "
            f"on {ho.split_strategy}"
        )
    if resp.predictions:
        print("  Results :")
        for p in resp.predictions[:8]:
            drv = ", ".join(f"{d.feature}={d.feature_value}" for d in p.top_drivers[:2])
            print(f"    • [{p.row_index:>4}] {p.entity_label[:34]:<34} -> {p.display_value}  ({drv})")
    if resp.route.clarify_options:
        print("  Clarify :")
        for opt in resp.route.clarify_options:
            print(f"    • {opt.label}: {opt.rewritten_question!r}")
    if args.compare_copilot:
        raw = agent.simulate_raw_copilot(df, q, focus_rows=focus_rows)
        print(f"  LLM alone: {raw['cell_value']} — {raw['explanation']} ({raw['source']})")
    print(f"  Timing  : {resp.wall_ms:.0f} ms | TabPFN tokens: {resp.tokens_used:,} | {resp.origin or 'no model call'}")


if __name__ == "__main__":
    main()
