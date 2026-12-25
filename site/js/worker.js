// Runs the Monte Carlo off the main thread.
import { simulate, runHedger, summarize, HEDGERS, nnBand, wwWidth, claimDelta, bsPrice, realisedVol, PRODUCTS, N_STEPS, DT, STRIKE } from "./engine.js";

let nets = null, rules = {};
const ready = Promise.all([
  fetch(new URL("../data/networks.json", import.meta.url)).then((r) => r.json()).then((j) => (nets = j)),
  // optional: the distilled six-number rules (absent until dhlab.distill has run)
  fetch(new URL("../data/distilled.json", import.meta.url)).then((r) => (r.ok ? r.json() : {})).then((j) => (rules = j)).catch(() => {}),
]);

// Which network serves a request: the call networks follow the "trained on" choice;
// the spread has one network per market model.
function pickNets(p) {
  const base = p.trainedOn === "same" ? p.model : p.trainedOn;
  if (p.product === "spread") return { nn: nets[`spread-${p.model}`] };
  return { nn: nets[base], nnrv: nets[`rv-${base}`] };
}

self.onmessage = async ({ data: p }) => {
  await ready;
  const t0 = performance.now();
  const n = p.n, T = N_STEPS + 1, legs = PRODUCTS[p.product];
  const spot = simulate(p.model, p.vol, n, p.seed);
  const belief = p.belief === "fixed" ? 0.2 : p.vol;
  const chosen = pickNets(p);
  const policies = { delta: HEDGERS.delta(legs) };
  if (p.product === "call") policies.leland = HEDGERS.leland(legs);
  policies.ww = HEDGERS.ww(legs);
  policies.nn = HEDGERS.nn(chosen.nn);
  if (chosen.nnrv) policies.nnrv = HEDGERS.nn(chosen.nnrv);
  const rule = rules[p.trainedOn === "same" ? p.model : p.trainedOn];
  if (p.product === "call" && rule) policies.rule = HEDGERS.rule(rule.refined);

  const res = {}, pls = {}, runs = {};
  for (const [k, pol] of Object.entries(policies)) {
    const r = runHedger(pol, spot, n, belief, p.cost, legs);
    res[k] = { ...summarize(r.pl, r.turnover), unit: Array.from(r.unit.subarray(p.pathIdx * T, (p.pathIdx + 1) * T)) };
    pls[k] = r.pl; runs[k] = r;
  }
  const all = Float64Array.from(Object.values(pls).flatMap((a) => Array.from(a))).sort();
  const lo = all[Math.floor(0.005 * all.length)], hi = all[Math.floor(0.995 * all.length)];
  // smooth densities: the central 99% on a fine grid, Gaussian kernel (Silverman bandwidth), from binned counts
  const G = 160, kx = Array.from({ length: G }, (_, i) => lo + ((hi - lo) * (i + 0.5)) / G), kde = {}, dx = (hi - lo) / G;
  for (const k of Object.keys(pls)) {
    const s = Float64Array.from(pls[k]).sort(), iqr = s[Math.floor(0.75 * n)] - s[Math.floor(0.25 * n)], bw = Math.max(0.9 * Math.min(res[k].std, iqr / 1.34) * n ** -0.2, dx);
    const pad = Math.ceil((4 * bw) / dx), c = new Float64Array(G + 2 * pad);
    for (const x of pls[k]) { const b = Math.floor((x - lo) / dx) + pad; if (b >= 0 && b < c.length) c[b]++; }
    const w = Array.from({ length: 2 * pad + 1 }, (_, j) => Math.exp(-0.5 * (((j - pad) * dx) / bw) ** 2) / (bw * Math.sqrt(2 * Math.PI) * n));
    kde[k] = kx.map((_, i) => { let v = 0; for (let j = 0; j <= 2 * pad; j++) v += w[j] * c[i + j]; return v; });
  }
  // tail: the loss exceeded with probability p, down to the 10 worst paths
  const probs = []; for (let p = 0.5; p * n >= 10; p /= 1.25) probs.push(p);
  const tail = { p: probs };
  for (const k of Object.keys(pls)) { const s = Float64Array.from(pls[k]).sort(); tail[k] = probs.map((p) => -s[Math.floor(p * n)]); }
  // density maps, one scale for all: P&L against the final price, and shares held through time
  const fine = Math.min(1, Math.max(0.62, Math.sqrt(n / 20000))), NX = Math.round(64 * fine), NYM = Math.round(56 * fine), ends = Float64Array.from({ length: n }, (_, i) => spot[i * T + N_STEPS]).sort();
  const q = (a, f) => a[Math.min(a.length - 1, Math.floor(f * a.length))];
  const maps = { nx: NX, ny: NYM, x: [q(ends, 0.005), q(ends, 0.995)], y: [q(all, 0.003), q(all, 0.997)], u: p.product === "call" ? [-0.05, 1.05] : [-0.1, 0.6], pl: {}, unit: {}, mean: {} };
  for (const k of ["delta", "ww", "nn"]) {
    const g = new Array(NX * NYM).fill(0), sum = new Float64Array(NX), cnt = new Float64Array(NX), r = runs[k];
    for (let i = 0; i < n; i++) {
      const a = Math.floor(((spot[i * T + N_STEPS] - maps.x[0]) / (maps.x[1] - maps.x[0])) * NX), b = Math.floor(((r.pl[i] - maps.y[0]) / (maps.y[1] - maps.y[0])) * NYM);
      if (a >= 0 && a < NX) { sum[a] += r.pl[i]; cnt[a]++; if (b >= 0 && b < NYM) g[b * NX + a]++; }
    }
    maps.pl[k] = g; maps.mean[k] = Array.from(sum, (v, i) => (cnt[i] >= 5 ? v / cnt[i] : NaN));
    const h = new Array(N_STEPS * NYM).fill(0);
    for (let i = 0; i < n; i++) for (let t = 0; t < N_STEPS; t++) { const b = Math.floor(((r.unit[i * T + t] - maps.u[0]) / (maps.u[1] - maps.u[0])) * NYM); if (b >= 0 && b < NYM) h[b * N_STEPS + t]++; }
    maps.unit[k] = h;
  }
  // sample path detail with both bands
  const path = Array.from(spot.subarray(p.pathIdx * T, (p.pathIdx + 1) * T));
  const bands = { nnLo: [], nnHi: [], wwLo: [], wwHi: [], delta: [], rv: [] };
  for (let t = 0; t < N_STEPS; t++) {
    const lm = Math.log(path[t] / STRIKE), tau = (N_STEPS - t) * DT, rv = realisedVol(path, t, belief);
    const [a, b] = nnBand(chosen.nn, lm, tau, belief, p.cost, rv);
    const d = claimDelta(legs, lm, tau, belief), w = wwWidth(lm, tau, belief, p.cost, legs);
    bands.nnLo.push(a); bands.nnHi.push(b); bands.wwLo.push(d - w); bands.wwHi.push(d + w); bands.delta.push(d); bands.rv.push(rv);
  }
  self.postMessage({ res, kx, kde, tail, maps, path, bands, bs: bsPrice(belief, undefined, legs), ms: performance.now() - t0, req: p.req, keys: Object.keys(policies) });
};
