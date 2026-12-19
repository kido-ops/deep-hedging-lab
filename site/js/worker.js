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

  const res = {}, pls = {};
  for (const [k, pol] of Object.entries(policies)) {
    const r = runHedger(pol, spot, n, belief, p.cost, legs);
    res[k] = { ...summarize(r.pl, r.turnover), unit: Array.from(r.unit.subarray(p.pathIdx * T, (p.pathIdx + 1) * T)) };
    pls[k] = r.pl;
  }
  // common histogram over the central 99% of all P&Ls
  const all = Float64Array.from(Object.values(pls).flatMap((a) => Array.from(a))).sort();
  const lo = all[Math.floor(0.005 * all.length)], hi = all[Math.floor(0.995 * all.length)], bins = 50;
  const edges = Array.from({ length: bins + 1 }, (_, i) => lo + ((hi - lo) * i) / bins);
  const hist = {};
  for (const k of Object.keys(pls)) {
    const c = new Array(bins).fill(0);
    for (const x of pls[k]) { const b = Math.floor(((x - lo) / (hi - lo)) * bins); if (b >= 0 && b < bins) c[b]++; }
    hist[k] = c.map((v) => v / n / ((hi - lo) / bins));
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
  self.postMessage({ res, edges, hist, path, bands, bs: bsPrice(belief, undefined, legs), ms: performance.now() - t0, req: p.req, keys: Object.keys(policies) });
};
