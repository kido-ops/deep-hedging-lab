// The opening animation: one simulated path at a time, revealed day by day,
// with the positions of BS delta, Whalley-Wilmott and the neural band and the
// trading costs each has paid so far. Same engine and networks as the lab.
import { simulate, runHedger, HEDGERS, nnBand, PRODUCTS, N_STEPS, DT, STRIKE } from "./engine.js";
import { drawChart, legend } from "./charts.js";

const $ = (id) => document.getElementById(id);
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const SCENES = [
  { model: "merton", label: "Jumps", vol: 0.2, cost: 0.002 },
  { model: "heston", label: "Heston", vol: 0.25, cost: 0.002 },
  { model: "gbm", label: "GBM", vol: 0.2, cost: 0.002 },
];
const KEYS = ["delta", "ww", "nn"];
const NAMES = { delta: "BS delta", ww: "Whalley-Wilmott", nn: "Neural band" };
const DAY_MS = 260, HOLD_MS = 2600;
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;

let nets = null, scene = 0, seed = 11, cur = null, raf = 0, visible = true;
let progress = 0, last = 0, held = 0; // days revealed, last frame time, ms spent on the finished path

function build() {
  const sc = SCENES[scene], legs = PRODUCTS.call;
  const spot = simulate(sc.model, sc.vol, 1, seed);
  const net = nets[sc.model];
  const pol = { delta: HEDGERS.delta(legs), ww: HEDGERS.ww(legs), nn: HEDGERS.nn(net) };
  const runs = {};
  for (const k of KEYS) runs[k] = runHedger(pol[k], spot, 1, sc.vol, sc.cost, legs);
  const lo = [], hi = [];
  for (let t = 0; t < N_STEPS; t++) {
    const [a, b] = nnBand(net, Math.log(spot[t] / STRIKE), (N_STEPS - t) * DT, sc.vol, sc.cost);
    lo.push(a); hi.push(b);
  }
  // cumulative cost and shares traded per day
  const cum = {};
  for (const k of KEYS) {
    const u = runs[k].unit, c = [], tv = [];
    let cc = 0, vv = 0, prev = 0;
    for (let t = 0; t < N_STEPS; t++) { const d = Math.abs(u[t] - prev); cc += sc.cost * d * spot[t]; vv += d; prev = u[t]; c.push(cc); tv.push(vv); }
    cum[k] = { cost: c, traded: tv, pl: runs[k].pl[0] };
  }
  // fixed per path so the axis never jumps while the path is revealed; at least 0.4 shares tall
  const all = [...lo, ...hi, ...KEYS.flatMap((k) => Array.from(runs[k].unit))];
  let pmin = Math.min(...all), pmax = Math.max(...all);
  if (pmax - pmin < 0.4) { const mid = (pmin + pmax) / 2; pmin = mid - 0.2; pmax = mid + 0.2; }
  const posDomain = [Math.max(-0.05, pmin - 0.04), Math.min(1.05, pmax + 0.04)];
  cur = { posDomain, sc, spot: Array.from(spot), units: Object.fromEntries(KEYS.map((k) => [k, Array.from(runs[k].unit)])), lo, hi, cum };
  $("hero-title").textContent = `${sc.label} · ${Math.round(sc.vol * 100)}% vol · ${sc.cost * 1e4} bp cost`;
}

function frame(now) {
  if (!cur) return;
  // rAF timestamps can trail performance.now(): clamp so the clock never runs backwards
  const dt = Math.max(0, Math.min(now - last, 100)); last = now;  // time spent hidden is not counted
  if (progress < N_STEPS) progress = Math.min(N_STEPS, progress + dt / DAY_MS); else held += dt;
  draw(progress);
  if (held >= HOLD_MS) { next(); return; }
  if (visible && !document.hidden) raf = requestAnimationFrame(frame);
}

function draw(p) {
  const colors = { delta: css("--delta"), ww: css("--ww"), nn: css("--nn") };
  const day = Math.floor(p), frac = p - day;
  // reveal up to the fractional day: integer points plus one interpolated tip
  const reveal = (arr, last = N_STEPS) => {
    const xs = [], ys = [];
    for (let t = 0; t <= Math.min(day, last); t++) { xs.push(t); ys.push(arr[t]); }
    if (day < last && frac > 0) { xs.push(day + frac); ys.push(arr[day] + (arr[day + 1] - arr[day]) * frac); }
    return { x: xs, y: ys };
  };
  const s = reveal(cur.spot);
  const smin = Math.min(...cur.spot, STRIKE), smax = Math.max(...cur.spot, STRIKE), pad = (smax - smin) * 0.12 + 0.5;
  drawChart($("hero-spot"), {
    series: [{ x: [0, 30], y: [STRIKE, STRIKE], color: css("--muted"), width: 1, dash: [4, 4] }, { ...s, color: css("--ink"), width: 2 }],
    xDomain: [0, 30], yDomain: [smin - pad, smax + pad], height: 150, yFmt: (v) => v.toFixed(0), xTicks: [], tight: true,
  });
  const upto = Math.min(day, N_STEPS - 1), bx = [], blo = [], bhi = [];
  for (let t = 0; t <= upto; t++) { bx.push(t); blo.push(cur.lo[t]); bhi.push(cur.hi[t]); }
  if (upto + 1 <= N_STEPS - 1 && frac > 0) { bx.push(upto + frac); blo.push(cur.lo[upto]); bhi.push(cur.hi[upto]); }
  const pos = (k) => { const xs = [], ys = []; for (let t = 0; t <= Math.min(day, N_STEPS - 1); t++) { xs.push(t); ys.push(cur.units[k][t]); } xs.push(Math.min(p, N_STEPS)); ys.push(cur.units[k][Math.min(day, N_STEPS - 1)]); return { x: xs, y: ys }; };
  drawChart($("hero-pos"), {
    bands: [{ x: bx, lo: blo, hi: bhi, color: css("--nn") + "40" }],
    series: KEYS.map((k) => ({ ...pos(k), color: colors[k], width: k === "delta" ? 1.4 : 2.2, step: true })),
    xDomain: [0, 30], yDomain: cur.posDomain, height: 150, yFmt: (v) => v.toFixed(1), xLabel: "trading day",
  });
  const d = Math.min(day, N_STEPS - 1), done = p >= N_STEPS;
  $("hero-readout").innerHTML =
    `<div class="ro-head"><span>Day ${Math.min(day, N_STEPS)} / 30</span><span>${done ? "P&amp;L on this path" : "costs paid so far"}</span></div>` +
    KEYS.map((k) => {
      const c = cur.cum[k], v = done ? c.pl : c.cost[d];
      const w = done ? null : Math.min(100, (100 * c.cost[d]) / Math.max(...KEYS.map((q) => cur.cum[q].cost[N_STEPS - 1]), 1e-9));
      return `<div class="ro-row"><span><i style="background:${colors[k]}"></i>${NAMES[k]}</span>${w === null ? "" : `<b style="width:${w.toFixed(1)}%;background:${colors[k]}"></b>`}<em>${v.toFixed(2)}</em></div>`;
    }).join("");
}

function next() {
  seed = (seed * 48271) % 2147483647; scene = (scene + 1) % SCENES.length;
  build(); progress = reduced ? N_STEPS : 0; held = 0;
  if (reduced) { draw(N_STEPS); return; }
  resume();
}

function resume() {
  if (!cur || reduced || !visible || document.hidden) return;
  cancelAnimationFrame(raf); last = performance.now(); raf = requestAnimationFrame(frame);
}

export async function startHero() {
  const el = $("hero-live"); if (!el) return;
  nets = await fetch("data/networks.json").then((r) => r.json());
  legend($("hero-legend"), [...KEYS.map((k) => ({ label: NAMES[k], color: css(`--${k}`) })), { label: "neural no-trade band", color: css("--nn") + "55" }]);
  build();
  if (reduced) { progress = N_STEPS; draw(N_STEPS); } else resume();
  $("hero-next").addEventListener("click", next);
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; resume(); }).observe(el);
  document.addEventListener("visibilitychange", resume);
  window.addEventListener("redraw-note", () => { if (cur) draw(progress); });
}
