# Details

Short answers to "how exactly?" for the [README](README.md). All numbers come from [`outputs/benchmark_summary.json`](outputs/benchmark_summary.json).

## From question to answer

1. **Route** ([`router.py`](src/tinsel_grid/router.py)). The language model gets the question and a description of the columns and returns one of six routes, a reason, and either SQL or the column to predict. Without a language model, simple rules take over. They know the demo questions but are weak on new tables (8 of 25), and say "no data" when unsure.
2. **Read** ([`sql_engine.py`](src/tinsel_grid/sql_engine.py)). One read-only `SELECT` in DuckDB, without file or network access. If it fails, the model may repair it once. After that the cell shows `#SQL_ERROR!`, never a guess.
3. **Check** ([`preflight.py`](src/tinsel_grid/preflight.py)). Rows, columns, classes, regression or classification, and token cost. Three kinds of columns are removed: identifiers, columns that are filled only after the outcome, and columns that almost determine the target alone.
4. **Predict** ([`tabpfn_engine.py`](src/tinsel_grid/tabpfn_engine.py)). TabPFN-4 returns a full distribution per row. Median, 80% range, risk and price verdict are all read from that one distribution, so they cannot contradict each other.
   - **Risk** is the share of the predicted demand above the available stock. Stock is never used to predict demand.
   - **"Is this value normal?"** splits the table into five parts. Each row is judged by a model that has not seen it.
   - **Drivers** show how the prediction moves when one value is swapped for values from other rows. They describe the model, not cause and effect.
5. **Compare.** Every table gets a holdout test against LightGBM and a simple baseline. If TabPFN-4 barely beats the baseline, the cell says "weak signal".

![A predicted distribution turned into a risk and into a price check](outputs/figures/2_inside_two_cells.png)

The same five kinds of answers in the web app: [animation](outputs/tinsel_demo.gif).

## Speed

Measured from the backend, without the trip through Google:

| | Time |
|---|---|
| Stored answer, or a changed stock level (no model call) | 0.1 s |
| Changed price, TabPFN-4 already fitted (`fit_with_cache`) | 0.8 s |
| 30 dragged cells, all with edited values | 7 to 8 s |
| New question for the language model | about 4 s |

Google stops a custom function after 30 seconds. Cells that arrive together therefore share one model call.

## Results

**Routes**

| | 60 questions, demo tables | 25 questions, unseen table |
|---|---|---|
| Tinsel with a language model | 59 | 25 |
| Rules only, no language model | 47 | 8 |
| "Empty cell or future word means prediction" | 15 | 6 |

We wrote all questions. Some of the 60 resemble examples in the router prompt. The 25 were written before their first run and did not change the prompt.

**Car prices** (804 cars, five-fold, each car scored by a model that did not see it)

| | Average error | On the 60 cars the language model priced |
|---|---|---|
| TabPFN-4 | $1,298 | $1,026 |
| LightGBM, tuned inside each training part | $1,616 | $1,246 |
| Language model alone | – | $1,878 |

79% of the prices fall inside the 80% range. After shifting 128 prices by $5,500, TabPFN-4 separates them from the rest with an AUC of 0.92, the same as LightGBM.

**House prices** (40 blanked prices): average error $17,598, against $45,558 for always guessing the median. 33 of 40 fall inside the 80% range.

**Which items run out?** Seven two-week windows, 120 items each, trained only on earlier weeks:

| Mean over 7 windows | AUC (higher is better) | Brier score (lower is better) | Demand error, units |
|---|---|---|---|
| TabPFN-4 | 0.765 | 0.213 | 369 |
| LightGBM, tuned | 0.755 | 0.210 | 357 |
| Half of the last 28 days | 0.657 | 0.254 | 375 |

The last window (26 November to 9 December 2011) is the weakest: AUC 0.60 for TabPFN-4, 0.58 for LightGBM, 0.66 for the 28-day average, and only 52% of the actual sales fall inside the 80% range. In 2010, demand rose at that time of year; in 2011 it fell, and the data stops at midday on the last day. We kept this window in the demo because it is the one before Christmas.

## Data

- **Gift warehouse:** UCI Online Retail II, 120 items in 36 two-week windows. `stock_on_hand` and `inbound_confirmed` are simulated from past sales. `post_period_restock_audit` is a trap we planted: it knows the outcome, and the check has to remove it.
- **Used cars:** OpenML 44994, 804 cars. Every cell is filled, so nothing hints at a prediction task.
- **Houses:** OpenML 42165, 500 sales, 40 prices blanked. This tab goes through the same path as your own table: Tinsel reads it from the sheet.

The first two tabs show a part of a larger table that stays with the backend.

## Limits

- One table at a time, at most 10,000 rows from a sheet.
- An edited value answers "what does the model expect for such a row?", not "what happens if I change this?".
- The public address of `tinsel-sheets` has no password. Anyone who knows it can use your keys while it runs.
- Questions, routes and predictions are stored in `outputs/` for replay. Check that folder before publishing results from a private table.

## Reproduce

```bash
uv run python scripts/prepare_workbooks.py        # downloads the data, same output every time
uv run python scripts/run_benchmark.py            # live, about a minute, 200,000 to 650,000 TabPFN tokens
uv run python scripts/make_figures.py             # from recorded results
uv run python scripts/build_gsheets_workbook.py
uv run python scripts/capture_app_media.py        # needs Google Chrome
```
