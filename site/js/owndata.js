// "Try it on your own prices": the real-data test (dhlab.realdata) on a CSV the visitor picks.
// The file is read by this page and never leaves the browser.
import { HEDGERS, N_STEPS, DT, runHedger, summarize } from "./engine.js";

export const HIST_DAYS = 21, VOL_LO = 0.15, VOL_HI = 0.35, MIN_WINDOWS = 60;

// Rows of (date, close); the header is optional, bad rows are skipped. Mirrors dhlab.realdata.read_csv.
export function parseCSV(text) {
  const rows = text.replace(/^\uFEFF/, "").split(/\r?\n/).map((l) => l.match(/("[^"]*"|[^,;\t]*)([,;\t]|$)/g)?.map((c) => c.replace(/[,;\t]$/, "").replace(/^"|"$/g, "").trim()) ?? []);
  const head = (rows[0] ?? []).map((c) => c.toLowerCase());
  const iDate = Math.max(0, head.findIndex((c) => c.includes("date")));
  let iClose = -1;
  for (const n of ["adj close", "close", "price", "sp500"]) if (iClose < 0) iClose = head.findIndex((c) => c.startsWith(n));
  if (iClose < 0) iClose = 1;
  const px = new Map();
  for (const r of rows) {
    const d = (r[iDate] ?? "").slice(0, 10), v = Number((r[iClose] ?? "").replace(/,/g, "") || NaN);
    if (/^\d{4}-\d{2}-\d{2}$/.test(d) && v > 0) px.set(d, v);
  }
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

export function runWindows(wins, policy, cost) {
  const pl = new Float64Array(wins.length), tv = new Float64Array(wins.length);
  wins.forEach((w, i) => { const r = runHedger(policy, w.spot, 1, Math.min(Math.max(w.quote, VOL_LO), VOL_HI), cost); pl[i] = r.pl[0]; tv[i] = r.turnover[0]; });
  return summarize(pl, tv);
}

export function renderOwnData(host, nets, rule, scales) {
  host.innerHTML = `<div class="panel own">
    <p class="chart-title">Try it on your own prices</p>
    <p>Pick a CSV of daily prices you have the right to use, for example S&amp;P 500 closes: a date column (YYYY-MM-DD) and a close column.
    The file is read by this page and is not uploaded anywhere.</p>
    <div class="own-ctl"><label class="btn" for="own-file">Choose a CSV file</label><input type="file" id="own-file" accept=".csv,.txt,text/csv" class="vh">
      <label>Cost <select id="own-cost"><option value="0.0005">5 bp</option><option value="0.001" selected>10 bp</option><option value="0.002">20 bp</option></select></label>
      <label>Windows <select id="own-sample"><option value="in">quote within 15–35%</option><option value="all">all, quote clipped</option></select></label></div>
    <p class="hint" id="own-status" aria-live="polite">No file chosen.</p>
    <div class="scroll"><table id="own-table"></table></div></div>`;
  const $ = (id) => host.querySelector(id), status = $("#own-status");
  let wins = null, name = "";
  const run = () => {
    if (!wins) return;
    const cost = Number($("#own-cost").value), use = $("#own-sample").value === "all" ? wins : wins.filter((w) => w.quote >= VOL_LO && w.quote <= VOL_HI);
    $("#own-table").innerHTML = "";
    if (use.length < MIN_WINDOWS) {
      status.textContent = `${name}: ${use.length} of ${wins.length.toLocaleString("en-US")} windows qualify; at least ${MIN_WINDOWS} are needed.${use.length < wins.length ? " Try all windows." : ""}`;
      return;
    }
    status.textContent = `Running on ${use.length.toLocaleString("en-US")} windows…`;
    setTimeout(() => {
      const hs = [["BS delta", HEDGERS.delta()], ["Whalley-Wilmott", HEDGERS.ww()], ["WW, tuned width", HEDGERS.ww(undefined, scales?.[String(cost)] ?? 1)],
        ["Neural band (mixture)", HEDGERS.nn(nets.mixture)], ["Neural +RV (mixture)", HEDGERS.nn(nets["rv-mixture"])]];
      if (rule) hs.push(["Two-line rule", HEDGERS.rule(rule)]);
      const res = hs.map(([n, p]) => [n, runWindows(use, p, cost)]), min = (k) => Math.min(...res.map(([, r]) => r[k]));
      const cell = (r, k) => `<td class="num ${r[k] === min(k) ? "best" : ""}">${r[k].toFixed(3)}</td>`;
      $("#own-table").innerHTML = `<thead><tr><th>Hedger</th><th>Price</th><th>CVaR 95</th><th>Std</th><th>Shares traded</th></tr></thead><tbody>`
        + res.map(([n, r]) => `<tr><td>${n}</td>${cell(r, "price")}${cell(r, "cvar95")}${cell(r, "std")}<td class="num">${r.turnover.toFixed(2)}</td></tr>`).join("") + "</tbody>";
      status.textContent = `${use.length.toLocaleString("en-US")} overlapping windows, ${use[0].start} to ${use[use.length - 1].start}. One trained network of each kind, no confidence intervals: `
        + "small differences mean little. Lower is better.";
    }, 30);
  };
  $("#own-file").addEventListener("change", async (e) => {
    const file = e.target.files[0]; if (!file) return;
    const data = parseCSV(await file.text()); name = file.name; wins = windowsOf(data);
    if (!wins.length) { wins = null; $("#own-table").innerHTML = ""; status.textContent = `${name}: ${data.close.length} usable rows. Expected a date (YYYY-MM-DD) and a close per row, and more than ${HIST_DAYS + N_STEPS} days.`; return; }
    run();
  });
  $("#own-cost").addEventListener("change", run); $("#own-sample").addEventListener("change", run);
}
