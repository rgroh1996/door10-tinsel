/**
 * =TINSEL(): ask a question in a cell. Facts come from SQL, predictions from TabPFN-4.
 *
 * Setup: Extensions -> Apps Script, paste this file into Code.gs, add an HTML file named "Sidebar"
 * with the content of Sidebar.html, save, reload the sheet. Then Tinsel -> Set backend URL.
 *
 * @OnlyCurrentDoc
 */

// `uv run tinsel-sheets` prints this address and fills it in here.
const DEFAULT_BACKEND_URL = "https://YOUR-TUNNEL.trycloudflare.com";
const MAX_ROWS = 10000;
const MAX_COLS = 40;

function getBackendUrl_() {
  const saved = PropertiesService.getDocumentProperties().getProperty("TINSEL_BACKEND_URL");
  return (saved && saved.trim() ? saved.trim() : DEFAULT_BACKEND_URL).replace(/\/+$/, "");
}

function onOpen() {
  SpreadsheetApp.getUi()
    .createMenu("🎄 Tinsel")
    .addItem("🔍 Open inspector", "openTinselSidebar")
    .addItem("🔄 Recalculate all Tinsel cells", "recalculateTinselCells")
    .addItem("🎯 Reveal / hide actual outcomes", "toggleActualOutcomes")
    .addSeparator()
    .addItem("⚙️ Set backend URL...", "promptBackendUrl")
    .addToUi();
}

function openTinselSidebar() {
  const html = HtmlService.createTemplateFromFile("Sidebar").evaluate().setTitle("🎄 Tinsel inspector");
  SpreadsheetApp.getUi().showSidebar(html);
}

function promptBackendUrl() {
  const ui = SpreadsheetApp.getUi();
  const resp = ui.prompt("Backend URL", "Paste the https address printed by `uv run tinsel-sheets`.\nCurrent: " + getBackendUrl_(), ui.ButtonSet.OK_CANCEL);
  if (resp.getSelectedButton() !== ui.Button.OK) return;
  const val = (resp.getResponseText() || "").trim().replace(/\/+$/, "");
  if (!val) return;
  PropertiesService.getDocumentProperties().setProperty("TINSEL_BACKEND_URL", val);
  let status = "Could not reach it. Is `uv run tinsel-sheets` running?";
  try {
    if (UrlFetchApp.fetch(val + "/api/status", { muteHttpExceptions: true }).getResponseCode() === 200) status = "Connected.";
  } catch (e) {}
  ui.alert(status);
}

function isTinselFormula_(f) {
  return /\b(TINSEL|COPILOT_RAW)\s*\(/i.test(String(f || ""));
}

/** Google caches formula results; this forces every Tinsel cell on the tab to ask again. */
function recalculateTinselCells() {
  const sheet = SpreadsheetApp.getActiveSheet();
  const range = sheet.getDataRange();
  const cells = [];
  range.getFormulas().forEach(function (row, r) {
    row.forEach(function (f, c) {
      if (isTinselFormula_(f)) cells.push({ range: sheet.getRange(r + 1, c + 1), formula: f });
    });
  });
  cells.forEach(function (c) { c.range.clearContent(); });
  SpreadsheetApp.flush();
  cells.forEach(function (c) { c.range.setFormula(c.formula); });
}

function normalize2D_(v) {
  if (v === undefined || v === null || v === "") return [];
  if (!Array.isArray(v)) return [[v]];
  return Array.isArray(v[0]) ? v : [v];
}

/** Table width: the columns from A up to the first empty header. */
function tableWidth_(headers) {
  let n = 0;
  while (n < headers.length && String(headers[n]).trim() !== "") n++;
  return n;
}

function readHeaders_(sheet) {
  return sheet.getRange(1, 1, 1, Math.min(Math.max(sheet.getLastColumn(), 1), MAX_COLS)).getValues()[0];
}

/** The demo tabs show part of a larger table that is stored with the backend. */
function isDemoTab_(headers) {
  const h = headers.map(function (x) { return String(x).trim().toLowerCase(); });
  const has = function (names) { return names.every(function (n) { return h.indexOf(n) >= 0; }); };
  return has(["sku", "stock_on_hand", "inbound_confirmed"]) || has(["listing_id", "mileage_mi", "price_usd"]);
}

/** The whole table of a user's own tab, without the columns that hold Tinsel formulas. */
function readOwnTable_(sheet, width) {
  const rows = sheet.getLastRow();
  if (rows > MAX_ROWS) throw new Error("This tab has " + rows + " rows; the add-on sends at most " + MAX_ROWS + ".");
  const range = sheet.getRange(1, 1, Math.max(rows, 2), Math.max(width, 1));
  const values = range.getValues();
  range.getFormulas().forEach(function (row) {
    row.forEach(function (f, c) { if (isTinselFormula_(f)) values[0][c] = ""; });
  });
  values[0] = values[0].map(function (h) { return /^(tinsel|copilot)/i.test(String(h).trim()) ? "" : h; });
  return values;
}

/**
 * Answers a question about this tab: facts with SQL, predictions with TabPFN-4.
 *
 * @param {string} question For example "How many wooden items were sold from 12 to 25 November 2011?"
 * @param {A2:J2} rows Optional. One row for a drag-down formula, or several rows to fill at once.
 * @param {boolean} details Optional. TRUE adds the 80% range and the main drivers in two more columns.
 * @return The answer, or #CLARIFY? / #NO_DATA! when the question cannot be answered as asked.
 * @customfunction
 */
function TINSEL(question, rows, details) {
  return askBackend_(question, rows, Boolean(details), "tinsel");
}

/**
 * For comparison: a language model alone, which sees the first 12 rows and has no SQL and no TabPFN.
 *
 * @param {string} question The question to ask.
 * @param {A2:J2} rows Optional row reference.
 * @return The model's guess.
 * @customfunction
 */
function COPILOT_RAW(question, rows) {
  return askBackend_(question, rows, false, "copilot_raw");
}

function askBackend_(question, rows, details, mode) {
  const q = String(question || "").trim();
  if (!q) return "#EMPTY_QUESTION!";
  const sheet = SpreadsheetApp.getActiveSheet();
  const headers = readHeaders_(sheet);
  const width = tableWidth_(headers);
  const cell = sheet.getActiveRange();
  const resp = UrlFetchApp.fetch(getBackendUrl_() + "/api/gsheets/formula", {
    method: "post",
    contentType: "application/json",
    muteHttpExceptions: true,
    payload: JSON.stringify({
      question: q,
      sheet_name: sheet.getName(),
      cell_a1: cell ? cell.getA1Notation() : "",
      headers: headers.slice(0, width),
      target_rows: normalize2D_(rows),
      full_sheet_values: isDemoTab_(headers) ? null : readOwnTable_(sheet, width),
      spill_columns: details,
      mode: mode,
    }),
  });
  if (resp.getResponseCode() !== 200) {
    return "#BACKEND_ERROR! " + resp.getResponseCode() + ". Check Tinsel → Set backend URL, then Recalculate.";
  }
  const values = JSON.parse(resp.getContentText()).values;
  return values.length === 1 && values[0].length === 1 ? values[0][0] : values;
}

/** Sidebar: what is selected right now. */
function getActiveSelectionContext() {
  const sheet = SpreadsheetApp.getActiveSheet();
  const range = sheet.getActiveRange();
  const row = range ? range.getRow() : 2;
  const headers = readHeaders_(sheet);
  const formula = range ? range.getFormula() : "";
  const m = formula.match(/^=\s*(?:TINSEL|COPILOT_RAW)\s*\(\s*"((?:[^"]|"")*)"\s*([,;]\s*[^,;)\s])?/i);
  return {
    backendUrl: getBackendUrl_(),
    sheetName: sheet.getName(),
    cellA1: range ? range.getA1Notation() : "",
    headers: headers.slice(0, tableWidth_(headers)),
    isDemo: isDemoTab_(headers),
    // Dates cannot be passed to the sidebar as objects, so send them as text like the formulas do.
    activeRow: row < 2 ? null : sheet.getRange(row, 1, 1, headers.length).getValues()[0].map(function (v) {
      return v instanceof Date ? v.toISOString() : v;
    }),
    question: m ? m[1].replace(/""/g, '"') : null,
    rowScoped: Boolean(m && m[2]),
    mode: /^=\s*COPILOT_RAW/i.test(formula) ? "copilot_raw" : "tinsel",
  };
}

function columnLetter_(n) {
  let s = "";
  for (; n > 0; n = Math.floor((n - 1) / 26)) s = String.fromCharCode(65 + ((n - 1) % 26)) + s;
  return s;
}

/**
 * Sidebar: write a formula next to the table, in the selected row.
 * scope: "sheet" (no range), "row" (the selected row) or "block" (25 rows from the selected one).
 */
function insertFormula(fn, question, scope) {
  const sheet = SpreadsheetApp.getActiveSheet();
  const active = sheet.getActiveRange();
  const row = Math.max(active ? active.getRow() : 2, 2);
  const headers = readHeaders_(sheet);
  let width = tableWidth_(headers);
  // An output column with its own header is not part of the table.
  const out = headers.findIndex(function (h) { return /^tinsel/i.test(String(h).trim()); });
  if (out > 0) width = out;
  const last = columnLetter_(width);
  const lastRow = Math.min(row + 24, Math.max(sheet.getLastRow(), row));
  let args = '"' + String(question).replace(/"/g, '""') + '"';
  // Semicolons separate arguments in locales such as German; setFormula always takes commas.
  if (scope === "row") args += ", A" + row + ":" + last + row;
  if (scope === "block") args += ", A" + row + ":" + last + lastRow;
  const target = sheet.getRange(row, width + (fn === "COPILOT_RAW" ? 2 : 1));
  if (scope === "block") sheet.getRange(row, target.getColumn(), lastRow - row + 1, 1).clearContent();
  target.setFormula("=" + fn + "(" + args + ")");
  target.activate();
  return target.getA1Notation();
}

/** Menu: show the held-out outcomes next to the forecasts. */
function toggleActualOutcomes() {
  const ui = SpreadsheetApp.getUi();
  const sheet = SpreadsheetApp.getActiveSheet();
  const headers = readHeaders_(sheet).map(function (h) { return String(h).trim().toLowerCase(); });
  const isStock = headers.indexOf("sku") >= 0 && headers.indexOf("stock_on_hand") >= 0;
  const keyCol = headers.indexOf(isStock ? "sku" : "house_id");
  if (keyCol < 0) {
    ui.alert("Open the Holiday_Warehouse or House_Listings tab first.");
    return;
  }
  let col = tableWidth_(headers) + 1;
  for (let c = 0; c < headers.length; c++) {
    if (/^(tinsel|copilot)/.test(headers[c])) { col = c + 1; break; }
  }
  col += 4; // leaves room for a formula with ranges and drivers (3 columns) and the comparison column
  const head = sheet.getRange(1, col);
  if (String(head.getValue()).indexOf("Actual") >= 0) {
    sheet.getRange(1, col, sheet.getMaxRows(), 1).clearContent().clearFormat();
    return;
  }
  const url = getBackendUrl_() + "/api/gsheets/truth?table=" + (isStock ? "holiday_warehouse" : "house_listings");
  const resp = UrlFetchApp.fetch(url, { muteHttpExceptions: true });
  if (resp.getResponseCode() !== 200) {
    ui.alert("Could not reach the backend (" + resp.getResponseCode() + ").");
    return;
  }
  const data = JSON.parse(resp.getContentText());
  const items = isStock ? data.items : data;
  const keys = sheet.getRange(2, keyCol + 1, Math.max(sheet.getLastRow() - 1, 1), 1).getValues();
  const text = [], bg = [], fg = [];
  keys.forEach(function (r) {
    const item = items[String(r[0]).trim().toUpperCase()];
    const known = item !== undefined;
    const out = isStock && known && item.true_stockout;
    text.push([
      !known ? "" : !isStock ? "$" + Number(item).toLocaleString("en-US")
        : (out ? "RAN OUT" : "IN STOCK") + " (" + item.true_units_sold_14d + " sold, had " + item.available_supply + ")",
    ]);
    bg.push([!known ? "#ffffff" : out ? "#fef2f2" : "#ecfdf5"]);
    fg.push([!known ? "#334155" : out ? "#b91c1c" : "#047857"]);
  });
  head.setValue(isStock ? "🎯 Actual, 26 Nov–9 Dec" : "🎯 Actual sale price");
  head.setBackground("#065f46").setFontColor("#ffffff").setFontWeight("bold");
  sheet.getRange(2, col, text.length, 1).setValues(text).setBackgrounds(bg).setFontColors(fg).setFontWeight("bold");
  sheet.setColumnWidth(col, isStock ? 235 : 150);
}
