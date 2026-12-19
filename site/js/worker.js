// Runs the Monte Carlo off the main thread.
import { simulate, runHedger, summarize, HEDGERS, nnBand, wwWidth, bsDelta, bsPrice, N_STEPS, DT, STRIKE } from "./engine.js";

let nets = null;
const ready = fetch(new URL("../data/networks.json", import.meta.url)).then((r) => r.json()).then((j) => (nets = j));

self.onmessage = async ({ data: p }) => {
  await ready;
  const t0 = performance.now();
  const n = p.n, T = N_STEPS + 1;
  const spot = simulate(p.model, p.vol, n, p.seed);
  const belief = p.belief === "fixed" ? 0.2 : p.vol;
  const net = nets[p.trainedOn === "same" ? p.model : p.trainedOn];
  const policies = { delta: HEDGERS.delta(), leland: HEDGERS.leland(), ww: HEDGERS.ww(), nn: HEDGERS.nn(net) };
  const res = {}, pls = {};
  for (const [k, pol] of Object.entries(policies)) {
    const r = runHedger(pol, spot, n, belief, p.cost);
    res[k] = { ...summarize(r.pl, r.turnover), unit: Array.from(r.unit.subarray(p.pathIdx * T, (p.pathIdx + 1) * T)) };
    pls[k] = r.pl;
  }
  // common histogram over the central 99% of all P&Ls
  const all = Float64Array.from([...pls.delta, ...pls.leland, ...pls.ww, ...pls.nn]).sort();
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
  const bands = { nnLo: [], nnHi: [], wwLo: [], wwHi: [], delta: [] };
  for (let t = 0; t < N_STEPS; t++) {
    const lm = Math.log(path[t] / STRIKE), tau = (N_STEPS - t) * DT;
    const [a, b] = nnBand(net, lm, tau, belief, p.cost), d = bsDelta(lm, tau, belief), w = wwWidth(lm, tau, belief, p.cost);
    bands.nnLo.push(a); bands.nnHi.push(b); bands.wwLo.push(d - w); bands.wwHi.push(d + w); bands.delta.push(d);
  }
  self.postMessage({ res, edges, hist, path, bands, bs: bsPrice(belief), ms: performance.now() - t0, req: p.req });
};
