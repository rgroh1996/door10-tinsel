---
name: tinsel
description: Answer questions about CSV, XLSX or Parquet tables without making up numbers. Facts are read with SQL; forecasts, risks and "is this value normal?" questions go to TabPFN-4 with a range, the main drivers and a holdout check. Use when the user asks anything about the content of a table file.
---

# Tinsel

Do not estimate numbers from a few rows. Ask Tinsel, either with the MCP tool `evaluate_tinsel_cell(file_path, question, focus_rows)` or with

```bash
uv run tinsel ask <file> "<question>" --json      # add --rows 0,1,2 for specific rows
```

Tinsel picks the route:

| `route` | Meaning | What to report |
|---|---|---|
| `lookup` | The answer is recorded in the table | `headline_value`, and `route.sql_query` if asked how |
| `predict` | Unknown or hypothetical value | `q50` with the range `q10` to `q90` |
| `compound` | Prediction compared with a known number, e.g. demand vs. stock | `exceedance_prob` |
| `audit` | Is a recorded value normal for a row like this? | `verdict_badge`, `observed_value` vs. `q50` |
| `ambiguous` | Several readings | Show `route.clarify_options` and let the user choose |
| `out_of_scope` | The table does not contain it | Say what is missing |

Rules:

1. Quote only numbers from the response.
2. Always pass on `warning_triangles`. `#LOW_SIGNAL` means the model barely beats a simple baseline.
3. If `backend_used` is `lightgbm-fallback`, say that TabPFN-4 was not available.
4. Say which route was taken and why (`route.reason`).
