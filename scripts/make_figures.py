"""Draw the README figures from the recorded results (no tokens needed)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tinsel_grid.agent import TinselAgent
from tinsel_grid.llm import ROOT

FIG_DIR = ROOT / "outputs" / "figures"
DATA_DIR = ROOT / "data"

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
TABPFN, LGBM, SIMPLE = "#257de0", "#f47230", "#00b894"
STYLE = {
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": MUTED,
    "axes.titlecolor": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.axisbelow": True,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
}


def plot_results(bench: dict, agent: TinselAgent) -> Path:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained", width_ratios=[1, 1.15, 1.15])

    arms = bench["used_cars_804"]["arms"]
    bars = [
        ("Language\nmodel alone", arms["raw_llm_60"]["mae_usd_same_60"], SIMPLE),
        ("LightGBM\n(tuned)", arms["lightgbm_tuned"]["mae_usd_same_60"], LGBM),
        ("TabPFN-4", arms["tinsel_tabpfn4"]["mae_usd_same_60"], TABPFN),
    ]
    for i, (_, v, color) in enumerate(bars):
        ax1.bar(i, v, width=0.45, color=color)
        ax1.text(i, v + 30, f"${v:,.0f}", ha="center", fontweight="bold")
    ax1.set_xticks(range(3), [b[0] for b in bars])
    ax1.set_yticks([])
    ax1.spines["left"].set_visible(False)
    ax1.set_ylim(0, 2100)
    ax1.set_title("Car prices: average error on 60 cars\n(lower is better)")

    homes = pd.read_csv(DATA_DIR / "house_listings.csv")
    truth = json.loads((DATA_DIR / "house_listings_truth.json").read_text())
    resp = agent.ask(homes, "What will this home sell for?", table_name="House_Listings", focus_rows=list(range(40)))
    assert resp.backend_used == "tabpfn-4"
    rows = sorted((truth[homes.at[p.row_index, "house_id"]] / 1000, p.q10 / 1000, p.q50 / 1000, p.q90 / 1000) for p in resp.predictions)
    y, lo, mid, hi = map(np.array, zip(*rows))
    x = np.arange(len(y))
    ax2.vlines(x, lo, hi, color=TABPFN, alpha=0.35, linewidth=4, label="TabPFN-4: 80% range")
    ax2.scatter(x, y, s=34, color=INK, edgecolor="white", linewidth=1, zorder=3, label="Actual price")
    inside = int(((y >= lo) & (y <= hi)).sum())
    ax2.set_title(f"House prices: {inside} of 40 actual prices\nfall inside the predicted range")
    ax2.set_xticks([])
    ax2.set_xlabel("40 homes, cheapest to most expensive")
    ax2.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}k")
    ax2.set_ylim(0, None)
    ax2.grid(axis="y", color=GRID, linewidth=0.8)
    ax2.legend(frameon=False, loc="upper left")

    table = pd.DataFrame(bench["stockout_backtest_7"]["windows"]).pivot(index="window_start", columns="arm", values="stockout_roc_auc")
    names = {"tabpfn4": ("TabPFN-4", TABPFN), "lightgbm_tuned": ("LightGBM (tuned)", LGBM), "rule_28d": ("28-day average", SIMPLE)}
    for arm, (name, color) in names.items():
        ax3.plot(range(len(table)), table[arm], color=color, linewidth=2, marker="o", markersize=7, markeredgecolor="white", label=name)
    ax3.set_xticks(range(len(table)), [pd.Timestamp(d).strftime("%-d %b") for d in table.index])
    ax3.set_xlabel("Two-week window starting on")
    ax3.set_ylim(0.4, 1.0)
    ax3.set_xlim(-0.3, len(table) - 0.6)
    ax3.axhline(0.5, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    ax3.text(0, 0.51, "0.5 = coin flip", color=MUTED, fontsize=9.5)
    ax3.grid(axis="y", color=GRID, linewidth=0.8)
    ax3.set_title("Which items run out? Ranking quality (ROC AUC)\nTabPFN-4 is weak in the last window")
    ax3.legend(frameon=False, loc="upper center", ncol=3, fontsize=9.5, columnspacing=1.2, handletextpad=0.5)

    out = FIG_DIR / "1_results.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return out


def plot_inside_two_cells(agent: TinselAgent) -> Path:
    wh = pd.read_csv(DATA_DIR / "holiday_warehouse.csv")
    cars = pd.read_csv(DATA_DIR / "used_cars_market.csv")
    item = wh.index[(wh["item_name"] == "PACK OF 72 SKULL CAKE CASES") & wh["units_sold_14d"].isna()].tolist()
    risk = agent.ask(wh, "Chance this item runs out before Dec 24", table_name="holiday_warehouse", focus_rows=item).predictions[0]
    car = agent.ask(cars, "Is this car overpriced compared to peers?", table_name="used_cars_market", focus_rows=[2]).predictions[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 3.9), layout="constrained")
    for ax, p, mark, mark_text, unit in (
        (ax1, risk, risk.available_supply, f"In stock: {risk.available_supply:,.0f}", ""),
        (ax2, car, car.observed_value, f"Asking price: ${car.observed_value:,.0f}", "$"),
    ):
        gx, gy = np.array(p.posterior_grid), np.array(p.posterior_density)
        ax.plot(gx, gy, color=TABPFN, linewidth=2)
        ax.fill_between(gx, 0, gy, color=TABPFN, alpha=0.10)
        ax.axvline(mark, color=INK, linewidth=1.5, linestyle=(0, (6, 4)))
        ax.set_ylim(0, gy.max() * 1.25)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.text(mark, gy.max() * 1.17, f"  {mark_text}", ha="left", va="center", fontweight="bold")
        ax.xaxis.set_major_formatter(lambda v, _, u=unit: f"{u}{v:,.0f}")
    gx, gy = np.array(risk.posterior_grid), np.array(risk.posterior_density)
    over = gx >= risk.available_supply
    ax1.fill_between(gx[over], 0, gy[over], color=LGBM, alpha=0.45)
    ax1.text(gx[over].mean(), gy.max() * 0.62, f"Demand above stock:\n{risk.exceedance_prob:.0%} chance to run out", color=INK)
    ax1.set_title('"Chance this item runs out before Dec 24"')
    ax1.set_xlabel("Units people will want in the next two weeks (skull cake cases)")
    c = cars.loc[2]
    ax2.set_title('"Is this car overpriced compared to peers?"')
    ax2.set_xlabel(f"Fair price for this {c['make']} {c['body_style'].lower()}, learned from other cars")
    ax2.text(car.q50 + (car.q90 - car.q50) * 1.15, gy_at(car) * 0.62, f"Only a {car.posterior_percentile:.0%} chance that a car\nlike this costs less", color=INK)
    out = FIG_DIR / "2_inside_two_cells.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return out


def gy_at(p) -> float:
    return float(max(p.posterior_density))


def main() -> None:
    plt.rcParams.update(STYLE)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    bench = json.loads((ROOT / "outputs" / "benchmark_summary.json").read_text())
    agent = TinselAgent()
    print(plot_results(bench, agent), plot_inside_two_cells(agent))


if __name__ == "__main__":
    main()
