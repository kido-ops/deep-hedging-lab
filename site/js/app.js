import { drawChart, legend } from "./charts.js";
import { renderNote } from "./note.js";
import { startHero } from "./hero.js";
import { startPlay } from "./play.js";
import { startLearned } from "./learned.js";
import { attachCSV } from "./csv.js";

const $ = (id) => document.getElementById(id);
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const NAMES = { delta: "BS delta", leland: "Leland", ww: "Whalley-Wilmott", nn: "Neural band", nnrv: "Neural + realised vol", rule: "Two-line rule" };
const DASHED = { leland: [4, 3], nnrv: [6, 3], rule: [2, 2] };
const MODEL_DESC = {
  gbm: "Geometric Brownian motion: the Black-Scholes world.",
  merton: "Merton jump-diffusion: ~8 jumps a year, mean −2%, sd 4%. Total vol matches the slider.",
  heston: "Heston stochastic vol with S&P 500 estimates (Aït-Sahalia & Kimmel 2007): κ = 5.07, vol-of-vol 0.48, ρ = −0.77, v₀ = θ = vol².",
};

const state = { product: "call", model: "gbm", vol: 0.2, cost: 10, trainedOn: "same", belief: "true", n: 5000, seed: 1, pathIdx: 0 };

// ---------- permalink: the lab's state lives in the URL query (?model=heston&vol=0.3&…) ----------
const URL_KEYS = { product: ["call", "spread"], model: ["gbm", "merton", "heston"], trainedOn: ["same", "gbm", "merton", "heston", "mixture"], belief: ["true", "fixed"] };
const URL_NUM = { vol: [0.15, 0.35], cost: [0, 30], n: [1000, 20000], seed: [0, 1e6], pathIdx: [0, 199] };
function readURL() {
  const q = new URLSearchParams(location.search);
  for (const [k, ok] of Object.entries(URL_KEYS)) if (ok.includes(q.get(k))) state[k] = q.get(k);
  for (const [k, [lo, hi]] of Object.entries(URL_NUM)) {
    const v = parseFloat(q.get(k));
    if (Number.isFinite(v)) state[k] = Math.min(hi, Math.max(lo, v));
  }
  for (const [id, key] of [["model", "model"], ["belief", "belief"], ["product", "product"]])
    $(id).querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.v === state[key]));
  $("vol").value = state.vol; $("cost").value = state.cost; $("paths").value = state.n; $("trained").value = state.trainedOn;
}
function writeURL() {
  const q = new URLSearchParams();
  for (const k of [...Object.keys(URL_KEYS), ...Object.keys(URL_NUM)]) q.set(k, state[k]);
  history.replaceState(null, "", `${location.pathname}?${q}${location.hash}`);
}
readURL();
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
seg("model", "model"); seg("belief", "belief"); seg("product", "product");
$("vol").addEventListener("input", (e) => { state.vol = +e.target.value; schedule(); });
$("cost").addEventListener("input", (e) => { state.cost = +e.target.value; schedule(); });
$("paths").addEventListener("input", (e) => { state.n = +e.target.value; schedule(); });
$("trained").addEventListener("change", (e) => { state.trainedOn = e.target.value; schedule(); });
$("resample").addEventListener("click", () => { state.seed = (state.seed * 7919 + 13) % 1e6; schedule(); });
$("newpath").addEventListener("click", () => { state.pathIdx = (state.pathIdx + 1) % Math.min(state.n, 200); schedule(); });
$("copylink").addEventListener("click", async () => {
  writeURL();
  const url = `${location.origin}${location.pathname}${location.search}#lab`;
  try { await navigator.clipboard.writeText(url); $("copylink").textContent = "Link copied"; } catch { prompt("Copy this link:", url); }
  setTimeout(() => ($("copylink").textContent = "Copy link to this setup"), 1800);
});

let timer = null, busy = false, pending = false;
function schedule() {
  updateLabels(); writeURL();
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
  $("status").textContent = `${state.n.toLocaleString("en-US")} paths × 30 days × ${data.keys.length} hedgers in ${Math.round(data.ms)} ms`;
};

function updateLabels() {
  $("vol-out").textContent = Math.round(state.vol * 100) + "%";
  $("cost-out").textContent = state.cost + " bp";
  $("paths-out").textContent = state.n.toLocaleString("en-US");
  $("model-desc").textContent = MODEL_DESC[state.model];
  const spread = state.product === "spread";
  $("trained").disabled = spread;
  $("trained-note").textContent = spread
    ? "The call spread has one network per market model, so this choice is fixed to the market."
    : "Pick a different model to test misspecification.";
  $("product-desc").textContent = spread
    ? "Short the 100 call, long the 105 call: the payoff is capped at 5 and gamma turns negative above ~103."
    : "Short one 30-day call struck at 100, with the stock at 100.";
}

const fmt = (x, d = 2) => (Number.isFinite(x) ? x.toFixed(d) : "–");
function render(d) {
  const colors = { delta: css("--delta"), leland: css("--leland"), ww: css("--ww"), nn: css("--nn"), nnrv: css("--rv"), rule: css("--nn") };
  const keys = d.keys;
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
    series: keys.map((k) => ({ x: mids, y: d.hist[k], color: colors[k], width: k === "leland" ? 1.4 : 2, dash: DASHED[k] || [], name: NAMES[k] })),
    xLabel: "P&L at maturity", yLabel: "density", tipTitle: (x) => `P&L ≈ ${x.toFixed(2)}`, yFmt: (v) => v.toFixed(2), xFmt: (v) => v.toFixed(1),
    yDomain: [0, Math.max(...keys.flatMap((k) => d.hist[k])) * 1.08],
  });
  legend($("hist-legend"), keys.map((k) => ({ label: NAMES[k], color: colors[k], dash: !!DASHED[k] })));

  const days = d.path.map((_, i) => i);
  drawChart($("spot"), {
    series: [{ x: days, y: d.path, color: css("--ink"), width: 1.8, name: "Spot" }, { x: [0, 30], y: [100, 100], color: css("--muted"), width: 1, dash: [4, 4] }],
    xLabel: "trading day", height: 220, yFmt: (v) => v.toFixed(0), tipTitle: (x) => `Day ${x}`, tipFmt: (v) => v.toFixed(2),
  });
  const td = days.slice(0, 30);
  const alpha = (c, a) => { const ctx = document.createElement("canvas").getContext("2d"); ctx.fillStyle = c; const h = ctx.fillStyle; return h.startsWith("#") ? h + Math.round(a * 255).toString(16).padStart(2, "0") : h; };
  drawChart($("pos"), {
    bands: [
      { x: td, lo: d.bands.wwLo, hi: d.bands.wwHi, color: alpha(colors.ww, 0.16), swatch: colors.ww, name: "WW band" },
      { x: td, lo: d.bands.nnLo, hi: d.bands.nnHi, color: alpha(colors.nn, 0.2), swatch: colors.nn, name: "Network band" },
    ],
    series: keys.map((k) => ({ x: days, y: d.res[k].unit, color: colors[k], width: k === "delta" || k === "leland" ? 1.4 : 2.2, dash: DASHED[k] || [], step: true, name: NAMES[k] })),
    xLabel: "trading day", height: 220, hoverX: td, tipTitle: (x) => `Day ${x} · shares held`, yFmt: (v) => v.toFixed(1),
    yDomain: [Math.min(0, ...d.bands.nnLo, ...d.bands.wwLo, ...keys.flatMap((k) => d.res[k].unit)) - 0.02,
      Math.max(state.product === "spread" ? 0.6 : 1, ...d.bands.nnHi, ...d.bands.wwHi, ...keys.flatMap((k) => d.res[k].unit)) + 0.02],
  });
  legend($("pos-legend"), keys.map((k) => ({ label: NAMES[k], color: colors[k], dash: !!DASHED[k] })));
}

let resizeT = null;
new ResizeObserver(() => { clearTimeout(resizeT); resizeT = setTimeout(() => { if (last) render(last); window.dispatchEvent(new Event("redraw-note")); }, 120); }).observe(document.body);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (last) render(last); window.dispatchEvent(new Event("redraw-note")); });

updateLabels(); run();
attachCSV($("metrics"), "deep-hedging-lab-lab-results.csv");
startLearned().catch((e) => { $("hm-summary").textContent = "heatmaps unavailable: " + e.message; });
startPlay().catch((e) => { $("play-day").textContent = "game unavailable: " + e.message; });
startHero().catch((e) => { $("hero-title").textContent = "animation unavailable: " + e.message; });

const optional = (u) => fetch(u).then((r) => (r.ok ? r.json() : null)).catch(() => null);
Promise.all([fetch("data/results.json").then((r) => r.json()), fetch("data/networks.json").then((r) => r.json()), optional("data/extensions.json"), optional("data/realdata.json"), optional("data/advanced.json"), optional("data/walkforward.json")])
  .then(([res, nets, ext, real, adv, wf]) => { heroStats(res, ext); renderNote($("note-body"), res, nets, ext, real && real.rows ? real : null, adv, wf); })
  .catch((e) => { $("note-body").innerHTML = `<p class="status">Could not load results: ${e.message}</p>`; });

// Three headline numbers, computed from the study files rather than typed in.
function heroStats(res, ext) {
  const at = (m, c) => res.in_model.find((r) => r.model === m && r.cost === c);
  const j = at("merton", 0.001).hedgers;
  const cells = res.in_model.filter((r) => r.cost > 0);
  const wins = cells.filter((r) => ["ww", "delta", "leland", "ww_tuned"].every((b) => r.tests[`nn_vs_${b}`].sig === -1)).length;
  const rec = ["gbm", "heston", "merton"].map((m) => { const h = at(m, 0.001).hedgers; return (h.ww.price - h.distilled.price) / (h.ww.price - h.nn.price); });
  const items = [
    [`${Math.round((100 * (j.ww.price - j.nn.price)) / j.ww.price)}%`, "lower hedging price than Whalley-Wilmott when the stock can jump (10 bp cost)"],
    [`${wins}/${cells.length}`, "market and cost settings where the network beats every classical hedger, Holm-corrected"],
    [`${Math.round(100 * Math.min(...rec))}%+`, "of that edge recovered by a six-number formula distilled from the network"],
  ];
  $("hero-stats").innerHTML = items.map(([v, l]) => `<div><dt>${v}</dt><dd>${l}</dd></div>`).join("");
}
