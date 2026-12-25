// "Try it on your own prices": the walk-forward scoring (dhlab.walkforward) on a CSV the visitor picks.
// The file is read by this page and never leaves the browser.
import { HEDGERS, N_STEPS, DT, bsPrice, runHedger, summarize } from "./engine.js";

export const HIST_DAYS = 21, VOL_LO = 0.05, VOL_HI = 0.6, MIN_WINDOWS = 60;

// Reading a price file. Mirrors dhlab.realdata.read_csv: comma, semicolon or tab separated, header optional,
// bad rows skipped; ISO dates or day/month/year in either order; decimal comma in semicolon or tab files.
function splitRow(line, sep) {
  const out = []; let cur = "", quoted = false;
  for (const ch of line) { if (ch === '"') quoted = !quoted; else if (ch === sep && !quoted) { out.push(cur); cur = ""; } else cur += ch; }
  return [...out, cur];
}
const iso = (y, m, d) => { const t = new Date(Date.UTC(+y, +m - 1, +d)); return t.getUTCMonth() === +m - 1 && t.getUTCDate() === +d ? t.toISOString().slice(0, 10) : null; };
export function parseDates(cells) {
  const a = cells.map((c) => c.match(/^(\d{4})[-/.]?(\d{2})[-/.]?(\d{2})(?!\d)/)), b = cells.map((c, i) => (a[i] ? null : c.match(/^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})(?!\d)/)));
  const dayFirst = b.some((m) => m && +m[1] > 12);
  return cells.map((_, i) => (a[i] ? iso(a[i][1], a[i][2], a[i][3]) : b[i] ? (dayFirst ? iso(b[i][3], b[i][2], b[i][1]) : iso(b[i][3], b[i][1], b[i][2])) : null));
}
export function parseCSV(text) {
  const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/).filter((l) => l.trim());
  const sep = [";", "\t", ","].find((d) => lines[0]?.includes(d)) ?? ",";
  const rows = lines.map((l) => splitRow(l, sep).map((c) => c.trim())).filter((r) => r.length >= 2), head = (rows[0] ?? []).map((c) => c.toLowerCase());
  const iDate = Math.max(0, head.findIndex((c) => c.includes("date") || c === "data"));
  let iClose = -1;
  for (const n of ["adj close", "close", "price", "sp500", "fechamento", "último", "ultimo"]) if (iClose < 0) iClose = head.findIndex((c) => c.startsWith(n));
  if (iClose < 0) iClose = 1;
  const prices = rows.map((r) => (r[iClose] ?? "").replace(/ /g, "")), comma = sep !== "," && prices.some((c) => /,\d{1,2}$|,\d{4,}$/.test(c));
  const px = new Map();
  parseDates(rows.map((r) => r[iDate] ?? "")).forEach((d, i) => {
    const c = comma ? prices[i].replace(/\./g, "").replace(",", ".") : prices[i].replace(/,/g, ""), v = c === "" ? NaN : Number(c);
    if (d && v > 0 && Number.isFinite(v)) px.set(d, v);
  });
  const dates = [...px.keys()].sort();
  return { dates, close: dates.map((d) => px.get(d)) };
}

export function windowsOf({ dates, close }) {
  const T = N_STEPS + 1, lr = close.slice(1).map((v, i) => Math.log(v / close[i])), out = [];
  for (let i = HIST_DAYS; i + N_STEPS < close.length; i++) {
    const h = lr.slice(i - HIST_DAYS, i), m = h.reduce((a, b) => a + b, 0) / HIST_DAYS;
    const quote = Math.sqrt(h.reduce((a, b) => a + (b - m) ** 2, 0) / (HIST_DAYS - 1) / DT);
    out.push({ start: dates[i], quote, spot: Float64Array.from({ length: T }, (_, t) => (100 * close[i + t]) / close[i]) });
  }
  return out;
}

// P&L of each window as a fraction of its option premium. ``make(premium)`` returns the hedger for that window.
export function runWindows(wins, make, cost) {
  const pl = new Float64Array(wins.length), tv = new Float64Array(wins.length);
  wins.forEach((w, i) => {
    const q = Math.min(Math.max(w.quote, VOL_LO), VOL_HI), prem = bsPrice(q), r = runHedger(make(prem), w.spot, 1, q, cost);
    pl[i] = r.pl[0] / prem; tv[i] = r.turnover[0];
  });
  return summarize(pl, tv);
}

// The classical hedger of dhlab.walkforward.classical: WW at the risk aversion 1 / premium, on the quote or on realised vol.
export const classical = ([name, scale]) => (prem) => {
  const base = name.startsWith("delta") ? HEDGERS.delta() : HEDGERS.ww(undefined, scale * Math.cbrt(prem));
  return name.endsWith("_rv") ? (lm, tau, vol, cost, prev, rv) => base(lm, tau, Math.max(rv, 0.02), cost, prev, rv) : base;
};

export function renderOwnData(host, nets, W) {
  if (!W || !nets.wide || !nets["hist-2010"]) { host.innerHTML = ""; return; }
  host.innerHTML = `<div class="panel own">
    <p class="chart-title">Try it on your own prices</p>
    <p>Pick a CSV of daily prices you have the right to use, for example S&amp;P 500 closes: one row per day, with a date and a close.
    The file is read by this page and is not uploaded anywhere.</p>
    <div class="own-ctl"><label class="btn" for="own-file">Choose a CSV file</label><input type="file" id="own-file" accept=".csv,.txt,text/csv" class="vh">
      <label>Cost <select id="own-cost">${W.costs.map((c) => `<option value="${c}"${c === W.main_cost ? " selected" : ""}>${Math.round(c * 1e4)} bp</option>`).join("")}</select></label></div>
    <p class="hint" id="own-status" aria-live="polite">No file chosen.</p>
    <div class="scroll"><table id="own-table"></table></div></div>`;
  const $ = (id) => host.querySelector(id), status = $("#own-status");
  let wins = null, name = "", turn = 0;
  const clear = (msg) => { $("#own-table").innerHTML = ""; status.textContent = msg; };
  const run = () => {
    if (!wins) return;
    if (wins.length < MIN_WINDOWS) { clear(`${name}: ${wins.length} windows of 30 days; at least ${MIN_WINDOWS} are needed, which takes ${MIN_WINDOWS + HIST_DAYS + N_STEPS} days of prices.`); return; }
    const cost = Number($("#own-cost").value), me = ++turn;
    clear(`Running on ${wins.length.toLocaleString("en-US")} windows…`);
    setTimeout(() => {
      if (me !== turn) return;
      const pick = W.choice[String(cost)]["2010"];
      const res = [["BS delta", () => HEDGERS.delta()], ["Best classical, chosen on US data to 2009", classical(pick)], ["Network, simulated training only", () => HEDGERS.nn(nets.wide)],
        ["Network, plus US data to 2009", () => HEDGERS.nn(nets["hist-2010"])],
        ...(nets["limit-2010"] ? [["Same, limited to 0–1 share", () => HEDGERS.limited(nets["limit-2010"])]] : [])].map(([n, p]) => [n, runWindows(wins, p, cost)]);
      const min = (k) => Math.min(...res.map(([, r]) => r[k])), cell = (r, k) => `<td class="num ${r[k] === min(k) ? "best" : ""}">${(100 * r[k]).toFixed(1)}</td>`;
      $("#own-table").innerHTML = "<thead><tr><th>Hedger</th><th>Price, % of premium</th><th>CVaR 95, %</th><th>Std, %</th><th>Shares traded</th></tr></thead><tbody>"
        + res.map(([n, r]) => `<tr><td>${n}</td>${cell(r, "price")}${cell(r, "cvar95")}${cell(r, "std")}<td class="num">${r.turnover.toFixed(2)}</td></tr>`).join("") + "</tbody>";
      const out = wins.filter((w) => w.quote < VOL_LO || w.quote > VOL_HI).length;
      status.textContent = `${wins.length.toLocaleString("en-US")} overlapping windows, ${wins[0].start} to ${wins[wins.length - 1].start}${out ? `; in ${out.toLocaleString("en-US")} the vol quote was clipped to 5–60%` : ""}. Lower is better. `
        + "One trained network of each kind and no confidence intervals, so small differences mean little. For US stocks before 2010, the networks trained on US data and the classical choice have already seen the data.";
    }, 30);
  };
  $("#own-file").addEventListener("change", async (e) => {
    const file = e.target.files[0]; if (!file) return;
    e.target.value = "";  // so that picking the same file again runs it again
    const data = parseCSV(await file.text()); name = file.name; wins = windowsOf(data);
    if (!wins.length) { wins = null; clear(`${name}: ${data.close.length} usable rows. Expected a date and a close per row, and more than ${HIST_DAYS + N_STEPS} days.`); return; }
    run();
  });
  $("#own-cost").addEventListener("change", run);
}
