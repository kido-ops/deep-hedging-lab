// Deep Hedging Lab - browser engine.
// A port of the Python study (src/dhlab) so the site can re-run it live:
// pfhedge's GBM / Merton / Heston (Andersen QE) schemes, BS delta,
// Whalley-Wilmott band, and the exported band network. Conventions match
// pfhedge.nn.functional.pl: short one call, cost on every trade incl. the
// opening one, no trade (and no cost) at maturity.

export const S0 = 100, STRIKE = 100, N_STEPS = 30, DT = 1 / 250, MATURITY = N_STEPS * DT;
export const JUMP_RATE = 8, JUMP_MEAN = -0.02, JUMP_STD = 0.04;
export const JUMP_VAR = JUMP_RATE * (JUMP_MEAN ** 2 + JUMP_STD ** 2);
export const HESTON = { kappa: 5.07, xi: 0.48, rho: -0.767 }; // Ait-Sahalia & Kimmel (2007), S&P 500
export const COST_SCALE = 0.003, RISK_AVERSION = 1, ES_LEVEL = 0.05;
export const RV_LAMBDA = 0.9, RV_CLIP = 1.5, SHIFT_MAX = 0.5;
// Claims the dealer is short: sum of weight * (S_T - K)^+ (mirrors dhlab.markets.PRODUCTS)
export const PRODUCTS = {
  call: [[100, 1]],
  spread: [[100, 1], [105, -1]],
};

// ---------- random numbers ----------
export function rng(seed) {
  let a = seed >>> 0;
  const uniform = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  const normal = () => {
    if (spare !== null) { const s = spare; spare = null; return s; }
    let u = 0; while (u === 0) u = uniform();
    const v = uniform(), m = Math.sqrt(-2 * Math.log(u));
    spare = m * Math.sin(2 * Math.PI * v);
    return m * Math.cos(2 * Math.PI * v);
  };
  const poisson = (lam) => { // Knuth, fine for small lam*dt
    const L = Math.exp(-lam); let k = 0, p = 1;
    do { k++; p *= uniform(); } while (p > L);
    return k - 1;
  };
  return { uniform, normal, poisson };
}

// ---------- market models ----------
// Returns Float64Array of n * (N_STEPS + 1) spots, row-major by path.
export function simulate(model, vol, n, seed) {
  const T = N_STEPS + 1, out = new Float64Array(n * T), R = rng(seed), sq = Math.sqrt(DT);
  if (model === "gbm") {
    for (let i = 0; i < n; i++) {
      let x = Math.log(S0); out[i * T] = S0;
      for (let t = 1; t < T; t++) { x += -0.5 * vol * vol * DT + vol * sq * R.normal(); out[i * T + t] = Math.exp(x); }
    }
  } else if (model === "merton") {
    const sig = Math.sqrt(Math.max(vol * vol - JUMP_VAR, 1e-8));
    const drift = (-0.5 * sig * sig - JUMP_RATE * (Math.exp(JUMP_MEAN + JUMP_STD ** 2 / 2) - 1)) * DT;
    for (let i = 0; i < n; i++) {
      let x = Math.log(S0); out[i * T] = S0;
      for (let t = 1; t < T; t++) {
        const k = R.poisson(JUMP_RATE * DT);
        const jump = k ? JUMP_MEAN * k + R.normal() * JUMP_STD * Math.sqrt(k) : 0;
        x += drift + sig * sq * R.normal() + jump; out[i * T + t] = Math.exp(x);
      }
    }
  } else if (model === "heston") {
    const { kappa, xi, rho } = HESTON, theta = vol * vol, e = Math.exp(-kappa * DT);
    const k0 = (-rho * kappa * theta * DT) / xi, g = 0.5;
    const k1 = g * DT * ((kappa * rho) / xi - 0.5) - rho / xi, k2 = g * DT * ((kappa * rho) / xi - 0.5) + rho / xi;
    const k3 = g * DT * (1 - rho * rho), k4 = k3;
    for (let i = 0; i < n; i++) {
      let v = theta, x = Math.log(S0); out[i * T] = S0;
      for (let t = 1; t < T; t++) {
        // Andersen QE step for the CIR variance (as in pfhedge.stochastic.cir)
        const m = theta + (v - theta) * e;
        const s2 = (v * xi * xi * e * (1 - e)) / kappa + (theta * xi * xi * (1 - e) ** 2) / (2 * kappa);
        const psi = s2 / Math.max(m * m, 1e-12);
        let v1;
        if (psi <= 1.5) {
          const b = Math.sqrt(2 / psi - 1 + Math.sqrt(2 / psi) * Math.sqrt(2 / psi - 1)), a = m / (1 + b * b);
          v1 = a * (b + R.normal()) ** 2;
        } else {
          const u = R.uniform(), p = (psi - 1) / (psi + 1), beta = (1 - p) / Math.max(m, 1e-12);
          v1 = u > p ? Math.log((1 - p) / Math.max(1 - u, 1e-12)) / beta : 0;
        }
        x += k0 + k1 * v + k2 * v1 + Math.sqrt(k3 * v + k4 * v1) * R.normal();
        v = v1; out[i * T + t] = Math.exp(x);
      }
    }
  } else throw new Error("unknown model " + model);
  return out;
}

// ---------- Black-Scholes ----------
function erf(x) { // Abramowitz & Stegun 7.1.26
  const s = Math.sign(x); x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
export const ncdf = (x) => 0.5 * (1 + erf(x / Math.SQRT2));
export const npdf = (x) => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
export const d1 = (lm, tau, vol) => (lm + 0.5 * vol * vol * tau) / (vol * Math.sqrt(tau));
export const bsDelta = (lm, tau, vol) => ncdf(d1(lm, tau, vol));
export const bsGamma = (lm, tau, vol) => npdf(d1(lm, tau, vol)) / (STRIKE * Math.exp(lm) * vol * Math.sqrt(tau));
// Greeks of a multi-leg claim; lm is always log(S / 100) and each leg is re-centred on its strike.
export function claimDelta(legs, lm, tau, vol) {
  let d = 0; for (const [k, w] of legs) d += w * bsDelta(lm + Math.log(STRIKE / k), tau, vol); return d;
}
export function claimGamma(legs, lm, tau, vol) {
  let g = 0;
  for (const [k, w] of legs) { const l = lm + Math.log(STRIKE / k); g += (w * npdf(d1(l, tau, vol))) / (STRIKE * Math.exp(lm) * vol * Math.sqrt(tau)); }
  return g;
}
export function claimPayoff(legs, s) { let p = 0; for (const [k, w] of legs) p += w * Math.max(s - k, 0); return p; }
export function bsPrice(vol, tau = MATURITY, legs = PRODUCTS.call) {
  let p = 0;
  for (const [k, w] of legs) { const a = (Math.log(S0 / k) + 0.5 * vol * vol * tau) / (vol * Math.sqrt(tau)); p += w * (S0 * ncdf(a) - k * ncdf(a - vol * Math.sqrt(tau))); }
  return p;
}
// Leland (1985): delta at an adjusted vol, sigma_L^2 = sigma^2 (1 + sqrt(2/pi) * 2c / (sigma sqrt(dt)))
export const lelandVol = (vol, cost) => vol * Math.sqrt(1 + (Math.sqrt(2 / Math.PI) * 2 * cost) / (vol * Math.sqrt(DT)));
export const wwWidth = (lm, tau, vol, cost, legs = PRODUCTS.call, a = RISK_AVERSION) =>
  Math.cbrt((cost * 1.5 * claimGamma(legs, lm, tau, vol) ** 2 * STRIKE * Math.exp(lm)) / a);

// ---------- band network ----------
const softplus = (x) => (x > 20 ? x : Math.log1p(Math.exp(x)));
export function nnFeatures(lm, tau, vol, cost, rv) {
  const f = [lm / (vol * Math.sqrt(tau)), Math.sqrt(tau / MATURITY), vol / 0.2 - 1, Math.sqrt(Math.max(cost, 0) / COST_SCALE)];
  if (rv !== undefined) f.push(Math.min(Math.max(Math.log(rv / vol), -RV_CLIP), RV_CLIP));
  return f;
}
export function mlp(net, x) {
  let h = x;
  net.layers.forEach((L, li) => {
    const o = new Array(L.b.length);
    for (let j = 0; j < L.b.length; j++) {
      let s = L.b[j]; const w = L.W[j];
      for (let k = 0; k < h.length; k++) s += w[k] * h[k];
      o[j] = li < net.layers.length - 1 ? Math.max(0, s) : s;
    }
    h = o;
  });
  return h;
}
// net: { layers, use_rv, shift, product }. rv defaults to the quote (no history yet).
export function nnBand(net, lm, tau, vol, cost, rv = vol) {
  const legs = PRODUCTS[net.product || "call"];
  const o = mlp(net, nnFeatures(lm, tau, vol, cost, net.use_rv ? rv : undefined));
  const c = claimDelta(legs, lm, tau, vol) + (net.shift ? SHIFT_MAX * Math.tanh(o[2]) : 0);
  return [c - softplus(o[0]), c + softplus(o[1])];
}

// ---------- distilled rule (dhlab.distill): six numbers per market model ----------
const RULE_EXP_MAX = 2;  // band at most e^2 = 7.4 shares from delta (mirrors hedgers.RULE_EXP_MAX)
// upper = delta + exp(u0) W^u1 e^(u2 z), lower = delta - exp(l0) W^l1 e^(l2 z),
// W = Whalley-Wilmott half-width, z = log(S/K) / (vol sqrt(tau)).
export function ruleBand(rule, lm, tau, vol, cost) {
  const d = bsDelta(lm, tau, vol);
  if (!(cost > 0)) return [d, d];
  const lw = Math.log(Math.max(wwWidth(lm, tau, vol, cost), 1e-12)), z = lm / (vol * Math.sqrt(tau));
  const [u0, u1, u2] = rule.up, [l0, l1, l2] = rule.lo;
  const e = (x) => Math.exp(Math.min(x, RULE_EXP_MAX));  // far outside the training range the exponent can overflow
  return [d - e(l0 + l1 * lw + l2 * z), d + e(u0 + u1 * lw + u2 * z)];
}

// ---------- hedgers ----------
const clamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi);
// Each factory takes the claim's legs and returns policy(lm, tau, vol, cost, prev, rv) -> shares.
export const HEDGERS = {
  naked: () => () => 0,
  delta: (legs = PRODUCTS.call) => (lm, tau, vol) => claimDelta(legs, lm, tau, vol),
  leland: (legs = PRODUCTS.call) => (lm, tau, vol, cost) => claimDelta(legs, lm, tau, lelandVol(vol, cost)),
  ww: (legs = PRODUCTS.call, scale = 1) => (lm, tau, vol, cost, prev) => {
    const d = claimDelta(legs, lm, tau, vol), w = scale * wwWidth(lm, tau, vol, cost, legs);
    return clamp(prev, d - w, d + w);
  },
  nn: (net) => (lm, tau, vol, cost, prev, rv) => { const [lo, hi] = nnBand(net, lm, tau, vol, cost, rv); return clamp(prev, lo, hi); },
  limited: (net) => { const h = HEDGERS.nn(net); return (...a) => clamp(h(...a), 0, 1); }, // dhlab.diagnostics.Capped: never more than one share
  rule: (rule) => (lm, tau, vol, cost, prev) => { const [lo, hi] = ruleBand(rule, lm, tau, vol, cost); return clamp(prev, lo, hi); },
};

// Running EWMA realised vol of one path up to day t, started at the quote (as dhlab.hedgers.rollout).
export function realisedVol(path, t, quote, offset = 0) {
  let v2 = quote * quote;
  for (let k = 1; k <= t; k++) { const r = Math.log(path[offset + k] / path[offset + k - 1]); v2 = RV_LAMBDA * v2 + (1 - RV_LAMBDA) * (r * r) / DT; }
  return Math.sqrt(v2);
}

// Positions (n x (N_STEPS+1)) and terminal P&L for one hedger on given paths.
export function runHedger(policy, spot, n, volBelief, cost, legs = PRODUCTS.call) {
  const T = N_STEPS + 1, unit = new Float64Array(n * T), pl = new Float64Array(n), turnover = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let prev = 0, gain = 0, c = 0, tv = 0, v2 = volBelief * volBelief;
    for (let t = 0; t < N_STEPS; t++) {
      const s = spot[i * T + t], lm = Math.log(s / STRIKE), tau = (N_STEPS - t) * DT;
      if (t > 0) { const r = Math.log(s / spot[i * T + t - 1]); v2 = RV_LAMBDA * v2 + (1 - RV_LAMBDA) * (r * r) / DT; }
      const u = policy(lm, tau, volBelief, cost, prev, Math.sqrt(v2));
      c += cost * Math.abs(u - prev) * s; tv += Math.abs(u - prev);
      gain += u * (spot[i * T + t + 1] - s);
      unit[i * T + t] = u; prev = u;
    }
    unit[i * T + N_STEPS] = prev;
    pl[i] = gain - c - claimPayoff(legs, spot[i * T + N_STEPS]);
    turnover[i] = tv;
  }
  return { unit, pl, turnover };
}

// ---------- metrics ----------
export function summarize(pl, turnover) {
  const n = pl.length; let m = 0; for (const x of pl) m += x; m /= n;
  let v = 0; for (const x of pl) v += (x - m) ** 2; v /= n - 1;
  const sorted = Float64Array.from(pl).sort(), k = Math.max(1, Math.floor(ES_LEVEL * n));
  let es = 0; for (let i = 0; i < k; i++) es += sorted[i]; es = -es / k;
  let mx = -Infinity; for (const x of pl) mx = Math.max(mx, -RISK_AVERSION * x);
  let se = 0; for (const x of pl) se += Math.exp(-RISK_AVERSION * x - mx);
  const ent = (mx + Math.log(se / n)) / RISK_AVERSION;
  let tv = 0; if (turnover) { for (const x of turnover) tv += x; tv /= n; }
  return { mean: m, std: Math.sqrt(v), cvar95: es, entropic: ent, price: ent, turnover: tv };
}
