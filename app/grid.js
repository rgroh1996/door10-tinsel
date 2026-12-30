/* =TINSEL() Reactive Spreadsheet Frontend (Vanilla JS, zero external dependencies) */

const state = {
  workbooks: [],
  activeSheetId: null,
  sheetData: null,
  selectedRowIdx: null,
  activeFormula: '=TINSEL("Chance this item runs out before Dec 24")',
  cellResults: {},       // rowIdx -> CellPrediction
  prevNumeric: {},       // rowIdx -> previous numeric_value (for live edit delta badge!)
  cellDeltas: {},        // rowIdx -> formatted delta string
  lastResponse: null,    // full TinselResponse
  cellOverrides: {},     // rowIdx -> { colName: value }
  compareCopilot: false,
  revealTruth: false,
  loadingRows: new Set(),
};

function esc(val) {
  if (val === null || val === undefined) return "";
  return String(val)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtNum(v) {
  if (v === null || v === undefined) return "–";
  return Number(v).toLocaleString("en-US", { maximumFractionDigits: Math.abs(v) >= 100 ? 0 : 2 });
}

function colLetter(idx) {
  let s = "";
  let n = idx;
  while (n >= 0) {
    s = String.fromCharCode((n % 26) + 65) + s;
    n = Math.floor(n / 26) - 1;
  }
  return s;
}

function routeBadgeClass(badge, pred) {
  const b = String(badge || "").toUpperCase();
  if (b.includes("LOOKUP")) return "badge-lookup";
  if (b.includes("CLARIFY")) return "badge-clarify";
  if (b.includes("NO_DATA") || b.includes("LIMIT") || b.includes("EMPTY") || b.includes("TOO_FEW")) return "badge-error";
  if (b.includes("STOCKOUT") && pred) {
    return (pred.exceedance_prob || 0) >= 0.5 ? "badge-compound-risk" : "badge-compound-safe";
  }
  return "badge-predict";
}

async function fetchJSON(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`HTTP ${res.status}: ${txt}`);
  }
  return res.json();
}

async function initApp() {
  try {
    const st = await fetchJSON("/api/status");
    const pill = document.getElementById("engineStatusPill");
    const tpLabel = st.live_tabpfn_configured ? "TabPFN-4 live" : "Recorded TabPFN-4 answers";
    pill.textContent = `⚡ ${tpLabel} · 🧠 ${/recorded/.test(st.llm_provider) ? "recorded routes" : st.llm_provider}`;
  } catch (_) {
    document.getElementById("engineStatusPill").textContent = "⚡ Backend not reachable";
  }

  const wb = await fetchJSON("/api/workbooks");
  state.workbooks = wb.workbooks || [];
  renderSheetTabs();

  const params = new URLSearchParams(window.location.search);
  const reqSheet = params.get("sheet");
  const reqPreset = params.get("preset");
  const reqTruth = params.get("truth") === "1";
  const reqCopilot = params.get("copilot") === "1";
  const reqEditInbound = params.get("edit_inbound");

  if (reqCopilot) {
    state.compareCopilot = true;
    document.getElementById("btnToggleCopilot").classList.add("active-copilot");
  }

  const targetSheet =
    (reqSheet && state.workbooks.some((w) => w.id === reqSheet) && reqSheet) ||
    (state.workbooks[0] && state.workbooks[0].id);

  if (targetSheet) {
    if (reqTruth && targetSheet === "holiday_warehouse") {
      state.revealTruth = true;
    }
    await loadWorkbook(targetSheet, !reqPreset);
    if (reqPreset && state.sheetData) {
      const found = (state.sheetData.preset_formulas || []).find((p) => p.id === reqPreset);
      if (found) {
        document.getElementById("formulaInput").value = found.formula;
        state.activeFormula = found.formula;
        if (found.mode === "drag_column") {
          await runDragFill();
        } else {
          await runSummaryOrSingleCell(true);
        }
      }
    }
    if (reqEditInbound && state.sheetData && state.sheetData.rows.length > 0) {
      // Pick first high-risk row or row 0 and simulate live cell edit for deep-link / media capture!
      let targetRow = state.sheetData.rows[0]._row_index;
      for (const r of state.sheetData.rows) {
        const p = state.cellResults[r._row_index];
        if (p && (p.exceedance_prob || 0) >= 0.7) {
          targetRow = r._row_index;
          break;
        }
      }
      if (state.cellResults[targetRow]) {
        state.prevNumeric[targetRow] = state.cellResults[targetRow].numeric_value;
      }
      state.cellOverrides[targetRow] = { inbound_confirmed: Number(reqEditInbound) };
      state.selectedRowIdx = targetRow;
      document.getElementById("btnResetEdits").style.display = "inline-block";
      await recalculateSingleEditedRow(targetRow);
    }
  }
}

function renderSheetTabs() {
  const el = document.getElementById("sheetTabs");
  el.innerHTML = state.workbooks
    .map(
      (w) =>
        `<button class="sheet-tab ${w.id === state.activeSheetId ? "active" : ""}" data-sheet="${esc(w.id)}">${esc(w.title)}</button>`
    )
    .join("");
  el.querySelectorAll(".sheet-tab").forEach((btn) => {
    btn.addEventListener("click", () => loadWorkbook(btn.dataset.sheet, true));
  });
}

async function loadWorkbook(sheetId, autoRunDefault = false) {
  state.activeSheetId = sheetId;
  state.cellResults = {};
  state.prevNumeric = {};
  state.cellDeltas = {};
  state.cellOverrides = {};
  state.lastResponse = null;
  if (sheetId !== "holiday_warehouse") {
    state.revealTruth = false;
  }
  document.getElementById("btnResetEdits").style.display = "none";
  document.getElementById("summaryBanner").classList.remove("visible");

  renderSheetTabs();
  const data = await fetchJSON(`/api/workbook/${encodeURIComponent(sheetId)}?reveal_truth=${state.revealTruth}`);
  state.sheetData = data;
  state.selectedRowIdx = data.rows.length > 0 ? data.rows[0]._row_index : null;

  const btnTruth = document.getElementById("btnRevealTruth");
  btnTruth.style.display = data.has_ground_truth ? "inline-block" : "none";
  btnTruth.classList.toggle("active-toggle", state.revealTruth);

  renderPresets(data.preset_formulas || []);
  renderGrid();
  updateAddrBox();

  if (autoRunDefault && data.preset_formulas && data.preset_formulas.length > 0) {
    const dragPreset = data.preset_formulas.find((p) => p.mode === "drag_column") || data.preset_formulas[0];
    document.getElementById("formulaInput").value = dragPreset.formula;
    state.activeFormula = dragPreset.formula;
    if (dragPreset.mode === "drag_column") {
      await runDragFill();
    } else {
      await runSummaryOrSingleCell();
    }
  }
}

function renderPresets(presets) {
  const strip = document.getElementById("presetStrip");
  strip.innerHTML = presets
    .map(
      (p, idx) =>
        `<button class="preset-chip" data-idx="${idx}" title="${esc(p.formula)}">${esc(p.label)}</button>`
    )
    .join("");
  strip.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const p = presets[Number(btn.dataset.idx)];
      document.getElementById("formulaInput").value = p.formula;
      state.activeFormula = p.formula;
      if (p.mode === "drag_column") {
        await runDragFill();
      } else {
        await runSummaryOrSingleCell(true);
      }
    });
  });
}

function updateAddrBox() {
  if (!state.sheetData) return;
  const tCol = colLetter(state.sheetData.display_cols.length);
  const visPos = state.sheetData.rows.findIndex((r) => r._row_index === state.selectedRowIdx);
  document.getElementById("cellAddrBox").textContent = visPos >= 0 ? `${tCol}${visPos + 1}` : `${tCol}1`;
}

function formatCellData(col, val) {
  if (val === null || val === undefined || val === "") {
    return { text: "NULL (open)", cls: "null-cell" };
  }
  if (typeof val === "number") {
    const cl = col.toLowerCase();
    if (cl.includes("usd")) return { text: `$${val.toLocaleString("en-US", { minimumFractionDigits: 0, maximumFractionDigits: 2 })}`, cls: "num-cell" };
    if (cl.includes("gbp") || cl.includes("price")) return { text: `£${val.toFixed(2)}`, cls: "num-cell" };
    return { text: Number.isInteger(val) ? val.toLocaleString("en-US") : val.toFixed(2), cls: "num-cell" };
  }
  return { text: String(val), cls: "" };
}

function renderGrid(flashedRowIdx = null) {
  if (!state.sheetData) return;
  const cols = state.sheetData.display_cols;
  const editableSet = new Set(state.sheetData.editable_cols || []);
  const tinselLetter = colLetter(cols.length);

  let headHTML = `<tr><th style="width:42px;text-align:right;">#</th>`;
  cols.forEach((c, i) => {
    const editIcon = editableSet.has(c) ? ' <span title="Click cell to edit & live-recalculate" style="color:#6366f1;">✎</span>' : "";
    headHTML += `<th><span class="col-letter">${colLetter(i)}</span>${esc(c)}${editIcon}</th>`;
  });
  headHTML += `<th class="tinsel-col-header"><span class="col-letter">${tinselLetter}</span>=TINSEL() answer</th>`;
  if (state.revealTruth && state.sheetData.ground_truth) {
    headHTML += `<th class="truth-col-header"><span class="col-letter">${colLetter(cols.length + 1)}</span>🎯 Actual, 26 Nov–9 Dec</th>`;
  }
  headHTML += `</tr>`;
  document.getElementById("gridHead").innerHTML = headHTML;

  const truthItems = (state.sheetData.ground_truth && state.sheetData.ground_truth.items) || {};
  const hasWarnings = state.lastResponse && (state.lastResponse.warning_triangles || []).length > 0;

  const bodyRows = state.sheetData.rows.map((row, visIdx) => {
    const rIdx = row._row_index;
    const rowOv = state.cellOverrides[rIdx] || {};
    const isSel = rIdx === state.selectedRowIdx;

    let tr = `<tr class="${isSel ? "selected-row" : ""}" data-ridx="${rIdx}">`;
    tr += `<td class="row-num">${visIdx + 1}</td>`;

    cols.forEach((c) => {
      const effectiveVal = Object.prototype.hasOwnProperty.call(rowOv, c) ? rowOv[c] : row[c];
      const fmt = formatCellData(c, effectiveVal);
      const isEd = editableSet.has(c);
      const isDirty = Object.prototype.hasOwnProperty.call(rowOv, c);
      tr += `<td class="${fmt.cls} ${isEd ? "editable-cell" : ""} ${isDirty ? "edited-dirty" : ""}" data-ridx="${rIdx}" data-col="${esc(c)}">${esc(fmt.text)}</td>`;
    });

    // =TINSEL() formula cell
    const pred = state.cellResults[rIdx];
    const isLoading = state.loadingRows.has(rIdx);
    const flashCls = flashedRowIdx === rIdx ? "recalc-flash" : "";
    let cellInner = `<span style="color:#94a3b8;font-size:11.5px;">Click <b>Drag-Fill ⤓</b> or Run</span>`;

    if (isLoading) {
      cellInner = `<span style="color:#6d28d9;font-weight:600;">⚡ Working…</span>`;
    } else if (pred) {
      const bCls = routeBadgeClass(state.lastResponse ? state.lastResponse.badge : "⚡ TABPFN-4", pred);
      const bText = state.lastResponse ? state.lastResponse.badge : "⚡ TABPFN-4";
      const delta = state.cellDeltas[rIdx];
      const deltaHTML = delta
        ? `<span class="delta-chip ${delta.startsWith("▲ +") && bText.includes("STOCKOUT") ? "up-risk" : ""}">${esc(delta)}</span>`
        : "";
      const warnHTML = hasWarnings
        ? `<span class="warn-triangle" title="${esc(state.lastResponse.warning_triangles.join(" • "))}"></span>`
        : "";

      let sparkHTML = "";
      if (pred.exceedance_prob !== null && pred.exceedance_prob !== undefined) {
        const pct = Math.round(pred.exceedance_prob * 100);
        const sCls = pct >= 60 ? "risk-high" : pct <= 30 ? "risk-safe" : "";
        sparkHTML = `<div class="spark-wrap"><div class="spark-track"><div class="spark-fill ${sCls}" style="left:0;width:${pct}%;"></div></div><span style="font-size:11px;color:#475569;">${esc(pred.display_value)}</span></div>`;
      } else {
        sparkHTML = `<div style="margin-top:2px;font-family:'JetBrains Mono',monospace;font-size:11.5px;color:#1e293b;">${esc(pred.display_value)}</div>`;
      }

      cellInner = `${warnHTML}<div><span class="route-badge ${bCls}">${esc(bText)}</span>${deltaHTML}</div>${sparkHTML}<span class="fill-handle" title="Click to drag-fill =TINSEL() across all rows"></span>`;
    }

    tr += `<td class="tinsel-cell ${isSel ? "selected-cell" : ""} ${flashCls}" data-ridx="${rIdx}">${cellInner}</td>`;

    if (state.revealTruth && state.sheetData.ground_truth) {
      const sku = String(row.sku || "");
      const t = truthItems[sku];
      if (t) {
        const outBadge = t.true_stockout
          ? `<span class="route-badge badge-compound-risk">RAN OUT (${t.true_units_sold_14d} sold vs ${t.available_supply})</span>`
          : `<span class="route-badge badge-compound-safe">IN STOCK (${t.true_units_sold_14d} sold vs ${t.available_supply})</span>`;
        tr += `<td style="background:#f0fdf4;">${outBadge}</td>`;
      } else {
        tr += `<td>—</td>`;
      }
    }

    tr += `</tr>`;
    return tr;
  });

  const tbody = document.getElementById("gridBody");
  tbody.innerHTML = bodyRows.join("");

  // Attach row selection, inline edit, and fill-handle listeners
  tbody.querySelectorAll("td.tinsel-cell").forEach((td) => {
    td.addEventListener("click", (ev) => {
      if (ev.target.classList.contains("fill-handle")) {
        ev.stopPropagation();
        runDragFill();
        return;
      }
      const rIdx = Number(td.dataset.ridx);
      state.selectedRowIdx = rIdx;
      updateAddrBox();
      renderGrid();
      if (state.cellResults[rIdx] && state.lastResponse) {
        renderInspector(state.lastResponse, state.cellResults[rIdx]);
      }
    });
  });

  tbody.querySelectorAll("td.editable-cell").forEach((td) => {
    td.addEventListener("click", () => startInlineEdit(td));
  });
}

function startInlineEdit(td) {
  if (td.querySelector("input")) return;
  const rIdx = Number(td.dataset.ridx);
  const col = td.dataset.col;
  const row = state.sheetData.rows.find((r) => r._row_index === rIdx);
  if (!row) return;
  const curVal =
    state.cellOverrides[rIdx] && Object.prototype.hasOwnProperty.call(state.cellOverrides[rIdx], col)
      ? state.cellOverrides[rIdx][col]
      : row[col];

  const inp = document.createElement("input");
  inp.type = "text";
  inp.value = curVal === null || curVal === undefined ? "" : String(curVal);
  inp.style.width = "86px";
  inp.style.fontFamily = "inherit";
  inp.style.fontSize = "12px";
  inp.style.padding = "2px 4px";
  inp.style.border = "1.5px solid #4f46e5";
  inp.style.borderRadius = "4px";

  td.innerHTML = "";
  td.appendChild(inp);
  inp.focus();
  inp.select();

  let committed = false;
  const commit = async () => {
    if (committed) return;
    committed = true;
    const raw = inp.value.trim();
    const origStr = curVal === null || curVal === undefined ? "" : String(curVal);
    if (raw === origStr) {
      renderGrid();
      return;
    }
    const parsed = raw !== "" && !Number.isNaN(Number(raw)) ? Number(raw) : raw;
    if (!state.cellOverrides[rIdx]) state.cellOverrides[rIdx] = {};
    state.cellOverrides[rIdx][col] = parsed;
    document.getElementById("btnResetEdits").style.display = "inline-block";

    // Remember old prediction value to compute live reactive delta!
    if (state.cellResults[rIdx]) {
      state.prevNumeric[rIdx] = state.cellResults[rIdx].numeric_value;
    }
    state.selectedRowIdx = rIdx;
    await recalculateSingleEditedRow(rIdx);
  };

  inp.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      commit();
    } else if (e.key === "Escape") {
      committed = true;
      renderGrid();
    }
  });
  inp.addEventListener("blur", commit);
}

async function recalculateSingleEditedRow(rIdx) {
  const formula = document.getElementById("formulaInput").value.trim();
  if (!formula) {
    renderGrid();
    return;
  }
  state.loadingRows.add(rIdx);
  renderGrid();

  try {
    const resp = await fetchJSON("/api/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sheet_id: state.activeSheetId,
        formula,
        focus_rows: [rIdx],
        cell_overrides: state.cellOverrides,
        include_copilot: state.compareCopilot,
      }),
    });
    state.loadingRows.delete(rIdx);
    if (resp.predictions && resp.predictions.length > 0) {
      const pNew = resp.predictions[0];
      if (Object.prototype.hasOwnProperty.call(state.prevNumeric, rIdx)) {
        const diff = pNew.numeric_value - state.prevNumeric[rIdx];
        if (Math.abs(diff) >= 0.1) {
          const arrow = diff > 0 ? "▲ +" : "▼ −";
          const unit = resp.badge.includes("STOCKOUT") ? " pp" : "";
          const size = Math.abs(diff).toLocaleString("en-US", { maximumFractionDigits: Math.abs(diff) >= 100 ? 0 : 1 });
          state.cellDeltas[rIdx] = `${arrow}${size}${unit} (${resp.wall_ms.toFixed(0)} ms)`;
        }
      }
      state.cellResults[rIdx] = pNew;
      state.lastResponse = resp;
      renderGrid(rIdx);
      renderInspector(resp, pNew);
    } else {
      state.lastResponse = resp;
      renderSummaryBanner(resp);
      renderGrid();
      renderInspector(resp, null);
    }
  } catch (err) {
    state.loadingRows.delete(rIdx);
    renderGrid();
    alert(`Evaluation error: ${err.message}`);
  }
}

async function runSummaryOrSingleCell(forceSheetWide = false) {
  const formula = document.getElementById("formulaInput").value.trim();
  if (!formula || !state.sheetData) return;
  state.activeFormula = formula;

  const fl = formula.toLowerCase();
  const looksRowScoped =
    !forceSheetWide &&
    (fl.includes("this item") || fl.includes("this car") || fl.includes("this listing") || fl.includes("this row"));

  const focusRows = looksRowScoped && state.selectedRowIdx !== null ? [state.selectedRowIdx] : null;
  if (focusRows) {
    focusRows.forEach((r) => state.loadingRows.add(r));
    renderGrid();
  }

  const banner = document.getElementById("summaryBanner");
  banner.classList.add("visible");
  document.getElementById("summaryLeft").innerHTML = `<span style="color:#6d28d9;font-weight:600;">⚡ Routing &amp; evaluating <code>${esc(formula)}</code> ...</span>`;
  document.getElementById("summaryRight").textContent = "";

  try {
    const resp = await fetchJSON("/api/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sheet_id: state.activeSheetId,
        formula,
        focus_rows: focusRows,
        cell_overrides: state.cellOverrides,
        include_copilot: state.compareCopilot,
      }),
    });
    state.loadingRows.clear();
    state.lastResponse = resp;

    if (resp.predictions && resp.predictions.length > 0 && focusRows) {
      resp.predictions.forEach((p) => {
        state.cellResults[p.row_index] = p;
      });
      banner.classList.remove("visible");
      renderGrid(focusRows[0]);
      renderInspector(resp, resp.predictions[0]);
    } else {
      if (resp.predictions && resp.predictions.length > 0) {
        resp.predictions.forEach((p) => {
          state.cellResults[p.row_index] = p;
        });
      }
      renderSummaryBanner(resp);
      renderGrid();
      renderInspector(resp, resp.predictions && resp.predictions[0] ? resp.predictions[0] : null);
    }
  } catch (err) {
    state.loadingRows.clear();
    document.getElementById("summaryLeft").innerHTML = `<span class="route-badge badge-error">ERROR</span> ${esc(err.message)}`;
    renderGrid();
  }
}

async function runDragFill() {
  const formula = document.getElementById("formulaInput").value.trim();
  if (!formula || !state.sheetData) return;
  state.activeFormula = formula;

  const allVisIndices = state.sheetData.rows.map((r) => r._row_index);
  allVisIndices.forEach((r) => state.loadingRows.add(r));
  renderGrid();

  try {
    const resp = await fetchJSON("/api/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sheet_id: state.activeSheetId,
        formula,
        focus_rows: allVisIndices,
        cell_overrides: state.cellOverrides,
        include_copilot: state.compareCopilot,
      }),
    });
    state.loadingRows.clear();
    state.lastResponse = resp;

    if (resp.predictions && resp.predictions.length > 0) {
      state.cellResults = {};
      resp.predictions.forEach((p) => {
        state.cellResults[p.row_index] = p;
      });
      document.getElementById("summaryBanner").classList.remove("visible");
      const selPred = state.cellResults[state.selectedRowIdx] || resp.predictions[0];
      renderGrid();
      renderInspector(resp, selPred);
    } else {
      // Aggregate lookup, #CLARIFY?, or #NO_DATA!
      renderSummaryBanner(resp);
      renderGrid();
      renderInspector(resp, null);
    }
  } catch (err) {
    state.loadingRows.clear();
    renderGrid();
    alert(`Drag-fill error: ${err.message}`);
  }
}

function renderSummaryBanner(resp) {
  const banner = document.getElementById("summaryBanner");
  banner.classList.add("visible");
  const bCls = routeBadgeClass(resp.badge, null);

  let html = `<span class="route-badge ${bCls}">${esc(resp.badge)}</span>`;
  html += `<strong style="font-size:13.5px;">${esc(resp.headline_value)}</strong>`;

  if (resp.status_code === "#CLARIFY?" && resp.route && resp.route.clarify_options) {
    html += `<span style="color:#78350f;">${esc(resp.route.reason)}</span><div>`;
    resp.route.clarify_options.forEach((opt, i) => {
      html += `<button class="clarify-btn" data-cidx="${i}">${esc(opt.label)}</button>`;
    });
    html += `</div>`;
  } else {
    html += `<span style="color:#475569;">${esc(resp.summary_text)}</span>`;
  }

  if (resp.raw_copilot) {
    html += `<span class="route-badge badge-error" style="margin-left:8px;">⚔ Language model alone: ${esc(resp.raw_copilot.cell_value)}</span>`;
  }

  const left = document.getElementById("summaryLeft");
  left.innerHTML = html;
  document.getElementById("summaryRight").textContent = `${resp.wall_ms.toFixed(0)} ms · ${resp.tokens_used.toLocaleString("en-US")} TabPFN tokens`;

  left.querySelectorAll(".clarify-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const opt = resp.route.clarify_options[Number(btn.dataset.cidx)];
      const newF = `=TINSEL("${opt.rewritten_question}")`;
      document.getElementById("formulaInput").value = newF;
      if (opt.expected_route === "lookup") {
        await runSummaryOrSingleCell(true);
      } else {
        await runDragFill();
      }
    });
  });
}

function renderPosteriorSVG(pred) {
  if (!pred || !pred.posterior_grid || !pred.posterior_density || pred.posterior_grid.length < 4) {
    return "";
  }
  const xs = pred.posterior_grid;
  const ys = pred.posterior_density;
  const W = 342;
  const H = 128;
  const padL = 12;
  const padR = 12;
  const padT = 16;
  const padB = 24;

  const minX = xs[0];
  const maxX = xs[xs.length - 1];
  const maxY = Math.max(...ys, 1e-6);

  const sx = (x) => padL + ((x - minX) / Math.max(maxX - minX, 1e-6)) * (W - padL - padR);
  const sy = (y) => H - padB - (y / maxY) * (H - padT - padB);

  let pathD = `M ${sx(xs[0]).toFixed(1)} ${sy(0).toFixed(1)} `;
  xs.forEach((x, i) => {
    pathD += `L ${sx(x).toFixed(1)} ${sy(ys[i]).toFixed(1)} `;
  });
  pathD += `L ${sx(xs[xs.length - 1]).toFixed(1)} ${sy(0).toFixed(1)} Z`;

  let lineD = "";
  xs.forEach((x, i) => {
    lineD += `${i === 0 ? "M" : "L"} ${sx(x).toFixed(1)} ${sy(ys[i]).toFixed(1)} `;
  });

  // Optional shaded exceedance tail when available_supply is present
  let tailSVG = "";
  let markerSVG = "";
  if (pred.available_supply !== null && pred.available_supply !== undefined) {
    const sup = pred.available_supply;
    const mx = Math.max(padL, Math.min(W - padR, sx(sup)));
    const tailPts = xs.map((x, i) => [x, ys[i]]).filter(([x]) => x >= sup);
    if (tailPts.length >= 2) {
      let td = `M ${sx(tailPts[0][0]).toFixed(1)} ${sy(0).toFixed(1)} `;
      tailPts.forEach(([x, y]) => {
        td += `L ${sx(x).toFixed(1)} ${sy(y).toFixed(1)} `;
      });
      td += `L ${sx(tailPts[tailPts.length - 1][0]).toFixed(1)} ${sy(0).toFixed(1)} Z`;
      tailSVG = `<path d="${td}" fill="rgba(220,38,38,0.28)" />`;
    }
    markerSVG = `
      <line x1="${mx}" y1="${padT - 4}" x2="${mx}" y2="${H - padB}" stroke="#dc2626" stroke-width="2" stroke-dasharray="4,3" />
      <text x="${Math.min(W - 62, Math.max(padL, mx - 24))}" y="${padT - 5}" font-size="10" font-weight="700" fill="#dc2626">Stock=${fmtNum(sup)}</text>
    `;
  } else if (pred.observed_value !== null && pred.observed_value !== undefined) {
    const obs = pred.observed_value;
    const mx = Math.max(padL, Math.min(W - padR, sx(obs)));
    markerSVG = `
      <line x1="${mx}" y1="${padT - 4}" x2="${mx}" y2="${H - padB}" stroke="#d97706" stroke-width="2" stroke-dasharray="4,3" />
      <text x="${Math.min(W - 76, Math.max(padL, mx - 28))}" y="${padT - 5}" font-size="10" font-weight="700" fill="#b45309">Actual=${fmtNum(obs)}</text>
    `;
  }

  const q50x = pred.q50 !== null ? sx(pred.q50) : null;
  const q10x = pred.q10 !== null ? sx(pred.q10) : padL;
  const q90x = pred.q90 !== null ? sx(pred.q90) : W - padR;

  return `
    <svg width="${W}" height="${H}" style="display:block;background:#ffffff;border:1px solid #e2e8f0;border-radius:6px;">
      <rect x="${Math.max(padL, q10x)}" y="${H - padB - 4}" width="${Math.max(2, Math.min(W - padR, q90x) - Math.max(padL, q10x))}" height="4" fill="#c4b5fd" />
      <path d="${pathD}" fill="rgba(124,58,237,0.15)" />
      ${tailSVG}
      <path d="${lineD}" fill="none" stroke="#6d28d9" stroke-width="2" />
      ${q50x !== null ? `<line x1="${q50x}" y1="${padT}" x2="${q50x}" y2="${H - padB}" stroke="#4c1d95" stroke-width="1.5" />` : ""}
      ${markerSVG}
      <text x="${padL}" y="${H - 7}" font-size="10" fill="#64748b">low ${fmtNum(pred.q10)}</text>
      <text x="${W / 2 - 28}" y="${H - 7}" font-size="10" font-weight="700" fill="#4c1d95">mid ${fmtNum(pred.q50)}</text>
      <text x="${W - 76}" y="${H - 7}" font-size="10" fill="#64748b">high ${fmtNum(pred.q90)}</text>
    </svg>
  `;
}

function renderInspector(resp, pred) {
  const el = document.getElementById("cellInspector");
  if (!resp) return;
  const bCls = routeBadgeClass(resp.badge, pred);

  let html = `
    <div class="insp-card">
      <div class="insp-title">1. Why this route</div>
      <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px;">
        <span class="route-badge ${bCls}">${esc(resp.badge)}</span>
        <span style="font-size:11px;color:#64748b;">${esc(resp.route.router_source)} · ${(resp.route.confidence * 100).toFixed(0)}% conf</span>
      </div>
      <div style="font-size:12px;color:#1e293b;line-height:1.45;">${esc(resp.route.reason)}</div>
    </div>
  `;

  if (resp.warning_triangles && resp.warning_triangles.length > 0) {
    html += `<div class="warn-banner"><strong>⚠ Checks:</strong><br/>${resp.warning_triangles.map(esc).join("<br/>")}</div>`;
  }

  if (resp.route.route === "lookup" && resp.route.sql_query) {
    html += `
      <div class="insp-card">
        <div class="insp-title">2. SQL that read the table (no TabPFN call)</div>
        <div class="sql-box">${esc(resp.route.sql_query)}</div>
        ${
          resp.sql_rows && resp.sql_rows.length > 0
            ? `<div style="margin-top:8px;font-size:11.5px;max-height:150px;overflow:auto;">
                 <strong>Result (${resp.sql_rows.length} row${resp.sql_rows.length === 1 ? "" : "s"}):</strong>
                 <pre style="margin:4px 0 0;font-size:11px;background:#fff;padding:6px;border-radius:5px;border:1px solid #e2e8f0;">${esc(JSON.stringify(resp.sql_rows.slice(0, 6), null, 2))}</pre>
               </div>`
            : ""
        }
      </div>
    `;
  }

  if (pred) {
    const svg = renderPosteriorSVG(pred);
    html += `
      <div class="insp-card">
        <div class="insp-title">2. ${esc(pred.entity_label)}</div>
        <div style="font-weight:700;font-size:13px;color:#1e1b4b;margin-bottom:6px;">${esc(pred.display_value)}</div>
        ${svg ? `<div style="margin-bottom:6px;"><div style="font-size:10.5px;color:#64748b;margin-bottom:3px;">Predicted distribution:</div>${svg}</div>` : ""}
        ${
          pred.top_drivers && pred.top_drivers.length > 0
            ? `<div style="margin-top:8px;">
                 <div class="insp-title">What moved this prediction</div>
                 ${(() => {
                   const maxImp = Math.max(...pred.top_drivers.map((d) => Math.abs(d.importance)), 1e-6);
                   return pred.top_drivers
                     .map((d) => {
                       const w = Math.max(8, Math.round((Math.abs(d.importance) / maxImp) * 100));
                       const col = d.importance >= 0 ? "#7c3aed" : "#0284c7";
                       const sign = d.importance >= 0 ? "+" : "";
                       return `
                         <div class="driver-row">
                           <div><strong>${esc(d.feature)}</strong> = <code>${esc(d.feature_value)}</code></div>
                           <div style="display:flex;align-items:center;gap:6px;">
                             <span style="font-family:monospace;font-size:11px;color:${col};">${sign}${d.importance.toFixed(1)}</span>
                             <div class="driver-bar-wrap"><div class="driver-bar" style="width:${w}%;background:${col};"></div></div>
                           </div>
                         </div>`;
                     })
                     .join("");
                 })()}
               </div>`
            : ""
        }
      </div>
    `;
  }

  if (resp.preflight && resp.holdout) {
    const pf = resp.preflight;
    const ho = resp.holdout;
    html += `
      <div class="insp-card">
        <div class="insp-title">3. Can you trust it? (error on held-back rows)</div>
        <div class="kv-grid">
          <div class="kv-item"><div class="kv-label">Learned from / scored</div><div class="kv-val">${pf.n_train_rows.toLocaleString("en-US")} / ${pf.n_predict_rows.toLocaleString("en-US")}</div></div>
          <div class="kv-item"><div class="kv-label">Features / Task</div><div class="kv-val">${pf.n_features_used} (${pf.task_type})</div></div>
          <div class="kv-item"><div class="kv-label">TabPFN-4 (${esc(ho.primary_metric)})</div><div class="kv-val" style="color:#15803d;">${ho.tabpfn_primary}</div></div>
          <div class="kv-item"><div class="kv-label">LightGBM / simple baseline</div><div class="kv-val">${ho.gbdt_primary ?? "—"} / ${ho.baseline_primary}</div></div>
          <div class="kv-item"><div class="kv-label">80% range holds</div><div class="kv-val">${ho.interval_80_coverage !== null ? (ho.interval_80_coverage * 100).toFixed(1) + "%" : "—"}</div></div>
          <div class="kv-item"><div class="kv-label">Answer came from</div><div class="kv-val">${{ stored: "Stored answer", live_kv: "Warm TabPFN-4", live_fit: "First fit" }[resp.origin] || "–"}, ${resp.wall_ms.toFixed(0)} ms</div></div>
        </div>
      </div>
    `;
  }

  if (resp.raw_copilot) {
    html += `
      <div class="insp-card" style="background:#fff1f2;border-color:#fecdd3;">
        <div class="insp-title" style="color:#9f1239;">⚔ Language model alone (sees 12 rows, no SQL, no TabPFN)</div>
        <div style="font-weight:700;color:#be123c;margin-bottom:4px;">Guess: ${esc(resp.raw_copilot.cell_value)}</div>
        <div style="font-size:11.5px;color:#881337;">${esc(resp.raw_copilot.explanation)}</div>
      </div>
    `;
  }

  el.innerHTML = html;
}

// Wire top-level UI controls
document.getElementById("btnRunCell").addEventListener("click", () => runSummaryOrSingleCell(false));
document.getElementById("btnDragFill").addEventListener("click", () => runDragFill());
document.getElementById("formulaInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter") runSummaryOrSingleCell(false);
});

document.getElementById("btnResetEdits").addEventListener("click", async () => {
  state.cellOverrides = {};
  state.prevNumeric = {};
  state.cellDeltas = {};
  document.getElementById("btnResetEdits").style.display = "none";
  await runDragFill();
});

document.getElementById("btnToggleCopilot").addEventListener("click", async (e) => {
  state.compareCopilot = !state.compareCopilot;
  e.currentTarget.classList.toggle("active-copilot", state.compareCopilot);
  if (state.compareCopilot) await runSummaryOrSingleCell();
});

document.getElementById("btnRevealTruth").addEventListener("click", async (e) => {
  state.revealTruth = !state.revealTruth;
  e.currentTarget.classList.toggle("active-toggle", state.revealTruth);
  const data = await fetchJSON(`/api/workbook/${encodeURIComponent(state.activeSheetId)}?reveal_truth=${state.revealTruth}`);
  state.sheetData.ground_truth = data.ground_truth;
  renderGrid();
});

document.getElementById("fileUploadInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  try {
    const up = await fetchJSON("/api/upload", { method: "POST", body: fd });
    const wb = await fetchJSON("/api/workbooks");
    state.workbooks = wb.workbooks || [];
    await loadWorkbook(up.sheet_id, false);
  } catch (err) {
    alert(`Upload failed: ${err.message}`);
  }
});

document.getElementById("btnExportXlsx").addEventListener("click", async () => {
  if (!state.activeSheetId) return;
  const evaluated = {};
  Object.entries(state.cellResults).forEach(([k, v]) => {
    evaluated[String(k)] = v.display_value;
  });
  const notes = [];
  if (state.lastResponse) {
    notes.push(`Formula: ${state.activeFormula}`);
    notes.push(`Route: ${state.lastResponse.route.route} (${state.lastResponse.route.reason})`);
    if (state.lastResponse.warning_triangles) {
      state.lastResponse.warning_triangles.forEach((w) => notes.push(`Warning: ${w}`));
    }
  }
  const res = await fetch("/api/export_xlsx", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      sheet_id: state.activeSheetId,
      formula: state.activeFormula,
      evaluated_cells: evaluated,
      audit_notes: notes,
    }),
  });
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${state.activeSheetId}_tinsel.xlsx`;
  a.click();
  URL.revokeObjectURL(url);
});

initApp();
