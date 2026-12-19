import { drawChart, legend } from "./charts.js";
import { renderNote } from "./note.js";

const $ = (id) => document.getElementById(id);
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const NAMES = { delta: "BS delta", leland: "Leland", ww: "Whalley-Wilmott", nn: "Neural band" };
const MODEL_DESC = {
  gbm: "Geometric Brownian motion: the Black-Scholes world.",
  merton: "Merton jump-diffusion: ~8 jumps a year, mean −2%, sd 4%. Total vol matches the slider.",
  heston: "Heston stochastic vol: v₀ = θ = vol², κ = 1.5, vol-of-vol 0.5, ρ = −0.7.",
};

const state = { model: "gbm", vol: 0.2, cost: 10, trainedOn: "same", belief: "true", n: 5000, seed: 1, pathIdx: 0 };
let req = 0, last = null;
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
worker.onerror = (e) => { $("status").textContent = "worker error: " + e.message; };

function seg(id, key) {
  $(id).addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    $(id).querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b));
    state[key] = b.dataset.v; schedule();
  });
}
seg("model", "model"); seg("belief", "belief");
$("vol").addEventListener("input", (e) => { state.vol = +e.target.value; schedule(); });
$("cost").addEventListener("input", (e) => { state.cost = +e.target.value; schedule(); });
$("paths").addEventListener("input", (e) => { state.n = +e.target.value; schedule(); });
$("trained").addEventListener("change", (e) => { state.trainedOn = e.target.value; schedule(); });
$("resample").addEventListener("click", () => { state.seed = (state.seed * 7919 + 13) % 1e6; schedule(); });
$("newpath").addEventListener("click", () => { state.pathIdx = (state.pathIdx + 1) % Math.min(state.n, 200); schedule(); });

let timer = null, busy = false, pending = false;
function schedule() {
  updateLabels();
  clearTimeout(timer);
  timer = setTimeout(run, 60);
}
function run() {
  if (busy) { pending = true; return; }
  busy = true; $("status").textContent = "simulating…";
  worker.postMessage({ ...state, cost: state.cost / 1e4, req: ++req });
}
worker.onmessage = ({ data }) => {
  busy = false;
  if (pending) { pending = false; run(); }
  last = data; render(data);
  $("status").textContent = `${state.n.toLocaleString("en-US")} paths × 30 days × 4 hedgers in ${Math.round(data.ms)} ms`;
};

function updateLabels() {
  $("vol-out").textContent = Math.round(state.vol * 100) + "%";
  $("cost-out").textContent = state.cost + " bp";
  $("paths-out").textContent = state.n.toLocaleString("en-US");
  $("model-desc").textContent = MODEL_DESC[state.model];
}

const fmt = (x, d = 2) => (Number.isFinite(x) ? x.toFixed(d) : "–");
function render(d) {
  const colors = { delta: css("--delta"), leland: css("--leland"), ww: css("--ww"), nn: css("--nn") };
  const keys = ["delta", "leland", "ww", "nn"];
  const best = (f) => keys.reduce((a, b) => (d.res[b][f] < d.res[a][f] ? b : a));
  const bp = best("price"), bc = best("cvar95"), bs = best("std");
  $("metrics").innerHTML =
    `<thead><tr><th>Hedger</th><th>Price</th><th>Mean P&amp;L</th><th>Std</th><th>CVaR 95</th><th>Turnover</th></tr></thead><tbody>` +
    keys.map((k) => {
      const r = d.res[k];
      return `<tr><td><span class="swatch" style="background:${colors[k]}"></span>${NAMES[k]}</td>
      <td class="num ${k === bp ? "best" : ""}">${fmt(r.price, 3)}</td><td class="num">${fmt(r.mean, 3)}</td>
      <td class="num ${k === bs ? "best" : ""}">${fmt(r.std, 3)}</td><td class="num ${k === bc ? "best" : ""}">${fmt(r.cvar95, 3)}</td>
      <td class="num">${fmt(r.turnover, 2)}</td></tr>`;
    }).join("") +
    `<tr><td style="color:var(--muted)">Black-Scholes price</td><td class="num" style="color:var(--muted)">${fmt(d.bs, 3)}</td><td colspan="4" style="text-align:left;color:var(--muted);font-size:12px">at the vol the hedgers use, ignoring costs</td></tr></tbody>`;

  const mids = d.edges.slice(0, -1).map((e, i) => (e + d.edges[i + 1]) / 2);
  drawChart($("hist"), {
    series: keys.map((k) => ({ x: mids, y: d.hist[k], color: colors[k], width: k === "leland" ? 1.4 : 2, dash: k === "leland" ? [4, 3] : [] })),
    xLabel: "P&L at maturity", yLabel: "density", yFmt: (v) => v.toFixed(2), xFmt: (v) => v.toFixed(1),
    yDomain: [0, Math.max(...keys.flatMap((k) => d.hist[k])) * 1.08],
  });
  legend($("hist-legend"), keys.map((k) => ({ label: NAMES[k], color: colors[k] })));

  const days = d.path.map((_, i) => i);
  drawChart($("spot"), {
    series: [{ x: days, y: d.path, color: css("--ink"), width: 1.8 }, { x: [0, 30], y: [100, 100], color: css("--muted"), width: 1, dash: [4, 4] }],
    xLabel: "trading day", height: 220, yFmt: (v) => v.toFixed(0),
  });
  const td = days.slice(0, 30);
  const alpha = (c, a) => { const ctx = document.createElement("canvas").getContext("2d"); ctx.fillStyle = c; const h = ctx.fillStyle; return h.startsWith("#") ? h + Math.round(a * 255).toString(16).padStart(2, "0") : h; };
  drawChart($("pos"), {
    bands: [
      { x: td, lo: d.bands.wwLo, hi: d.bands.wwHi, color: alpha(colors.ww, 0.16) },
      { x: td, lo: d.bands.nnLo, hi: d.bands.nnHi, color: alpha(colors.nn, 0.2) },
    ],
    series: keys.map((k) => ({ x: days, y: d.res[k].unit, color: colors[k], width: k === "delta" || k === "leland" ? 1.4 : 2.2, dash: k === "leland" ? [4, 3] : [], step: true })),
    xLabel: "trading day", height: 220, yFmt: (v) => v.toFixed(1),
    yDomain: [Math.min(0, ...d.bands.nnLo, ...d.bands.wwLo) - 0.02, Math.max(1, ...d.bands.nnHi, ...d.bands.wwHi) + 0.02],
  });
  legend($("pos-legend"), keys.map((k) => ({ label: NAMES[k], color: colors[k] })));
}

let resizeT = null;
new ResizeObserver(() => { clearTimeout(resizeT); resizeT = setTimeout(() => { if (last) render(last); window.dispatchEvent(new Event("redraw-note")); }, 120); }).observe(document.body);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (last) render(last); window.dispatchEvent(new Event("redraw-note")); });

updateLabels(); run();
Promise.all([fetch("data/results.json").then((r) => r.json()), fetch("data/networks.json").then((r) => r.json())])
  .then(([res, nets]) => renderNote($("note-body"), res, nets))
  .catch((e) => { $("note-body").innerHTML = `<p class="status">Could not load results: ${e.message}</p>`; });
