# =TINSEL(): ask a question in a spreadsheet cell

**Advent of TabPFN-4, Door 10: Best Predictive Agent**

Type a question into a Google Sheets cell. Tinsel decides whether the answer is **already in the table** or has to be **predicted**. Facts are read with SQL, predictions come from TabPFN-4, and unclear questions get a question back.

**A fact is looked up.** The SQL is there to check.

![Google Sheets: TINSEL answers 14052 with SQL, a language model alone guesses 3500](outputs/figures/sheet_1_lookup.png)

**A forecast is predicted.** TabPFN-4 returns a full distribution, and Tinsel turns it into a risk.

![Google Sheets: stockout risk for every item, with the predicted demand curve for one of them](outputs/figures/sheet_2_predict.png)

**An unclear question gets a question back.**

![Google Sheets: "best deals" has two meanings, one click picks one and fills in the list](outputs/figures/sheet_3_clarify.png)

More in the [one-minute video](https://youtu.be/4mrpaRijRAQ): change a number and the forecast updates, or fill 40 rows with one formula.

## How it decides

A language model reads the question and the column names, picks one route and gives its reason. It never produces the number itself.

| You ask | Tinsel thinks | You get |
|---|---|---|
| "How many wooden items were sold from 12 to 25 November 2011?" | Recorded: read it with **SQL** | `14052` |
| "What will this home sell for?" | Price is missing: **TabPFN-4** learns from the sold homes | `~$152,059 [$137,090–$165,389]` |
| "Chance this item runs out before Dec 24" | Stock is known, demand is not: **SQL + TabPFN-4** | `91% risk · needs ~2,151, has 686` |
| "Is this car overpriced?" | No cell is empty, but "fair" has to be predicted from **other cars** | `UNDERPRICED · $29,143 vs ~$30,850` |
| "Which cars are the best deals?" | Two meanings | `#CLARIFY?` with options to click |
| "What is the NPS score?" | Not in this table | `#NO_DATA!` |

Before each TabPFN-4 call, Tinsel checks size, task type and token cost, and removes columns that give the answer away. A sidebar shows the route, the SQL or the predicted distribution, what moved the prediction, and the error on held-back rows.

## Try it

You need [uv](https://docs.astral.sh/uv/). **Without any keys**, the demo questions replay recorded TabPFN-4 answers:

```bash
uv sync --python 3.12 --extra dev
uv run tinsel-app        # open http://127.0.0.1:8780
uv run pytest -q         # offline, no tokens
```

**For your own questions**, put `TABPFN_TOKEN` in a `.env` file, plus one of `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` or `GEMINI_API_KEY` (a signed-in `claude` CLI works too).

**In Google Sheets** (also needs `cloudflared`):

1. Run `uv run tinsel-sheets` and keep it open. It connects your computer to Google Sheets.
2. Upload [`Tinsel_TabPFN4_GoogleSheet.xlsx`](outputs/Tinsel_TabPFN4_GoogleSheet.xlsx) to Google Drive and open it as a Google Sheet.
3. In **Extensions → Apps Script**, paste [`Code.gs`](google_sheets/Code.gs), add an HTML file called `Sidebar` with [`Sidebar.html`](google_sheets/Sidebar.html), save, and reload the sheet.
4. Use the new **Tinsel** menu, or type `=TINSEL("your question")`. Add a row range to ask about one row: `=TINSEL("Is this car overpriced?", A2:J2)`.

**In the terminal or from another agent** (MCP server and [skill](skills/tinsel/SKILL.md)):

```bash
uv run tinsel ask data/used_cars_market.csv "Cheapest convertible under 30,000 miles"
claude mcp add tinsel -- uv --directory "$(pwd)" run tinsel-mcp
```

## Does it work?

![Car prices, house prices and stock forecasts compared with simpler methods](outputs/figures/1_results.png)

- **Right route:** 84 of 85 questions, 25 of them about a table the router was not written for. We wrote the questions ourselves.
- **Facts:** 10 of 10 exact. A language model that sees only the first 12 rows gets 2 of 10.
- **Prices:** on all 804 cars, TabPFN-4 is off by $1,298 on average, tuned LightGBM by $1,616.
- **Where it fails:** over seven two-week windows, TabPFN-4 ranks items that run out about as well as LightGBM (AUC 0.76 each) and better than a 28-day average (0.66). In the last window, the one in the demo, the average wins: Tinsel warns about 87 items and only 30 run out.

**About the data:** sales, cars and houses are real public data. UCI has no inventory, so **the stock levels are simulated**. Its sales end on 9 December 2011, so "before Dec 24" covers demand up to that day, and Tinsel says so.

Methods, limits and all numbers are in [DETAILS.md](DETAILS.md). Code: Apache-2.0. Data: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (CC BY 4.0), OpenML [44994](https://www.openml.org/d/44994) (cars) and [42165](https://www.openml.org/d/42165) (houses).
