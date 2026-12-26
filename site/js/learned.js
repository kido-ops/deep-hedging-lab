// "What the network learned": the band as a function of moneyness and time to
// expiry, evaluated live from the exported weights, next to Whalley-Wilmott.
import { paperFrame, chartFont, chartPointers } from "./charts.js";
import { nnBand, wwWidth, bsDelta, N_STEPS, DT, STRIKE } from "./engine.js";

const $ = (id) => document.getElementById(id);
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const DAYS = Array.from({ length: N_STEPS }, (_, i) => N_STEPS - i); // 30 .. 1 days left (x axis: day 0 .. 29)
const NY = 41, MNY = Array.from({ length: NY }, (_, i) => 1.1 - (0.2 * i) / (NY - 1)); // S/K from 1.10 (top) to 0.90
const st = { model: "gbm", cost: 10, vol: 0.2 };
let nets = null, grids = null;

const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
const dark = () => matchMedia("(prefers-color-scheme: dark)").matches && document.documentElement.dataset.theme !== "light";
// sequential: one hue, near-surface for zero; diverging: red <- gray -> blue
function seqColor(t) {
  const stops = dark() ? ["#182235", "#1b4a86", "#338ced", "#9dc8f7"] : ["#f1f6fd", "#9dc8f7", "#2370cd", "#0e3d7e"];
  const x = Math.min(Math.max(t, 0), 1) * (stops.length - 1), i = Math.min(Math.floor(x), stops.length - 2);
  return mix(hex(stops[i]), hex(stops[i + 1]), x - i);
}
function divColor(t) { // t in [-1, 1]
  const mid = hex(dark() ? "#383838" : "#ececec");
  const pos = hex(dark() ? "#5b9ff0" : "#1b64be"), neg = hex(dark() ? "#f07067" : "#c4342f");
  const a = Math.min(Math.abs(t), 1);
  return mix(mid, t >= 0 ? pos : neg, a);
}

function compute() {
  const net = nets[st.model], cost = st.cost / 1e4, vol = st.vol;
  const nnW = [], wwW = [], off = [];
  for (let j = 0; j < NY; j++) {
    const lm = Math.log(MNY[j]), r1 = [], r2 = [], r3 = [];
    for (const d of DAYS) {
      const tau = d * DT, [lo, hi] = nnBand(net, lm, tau, vol, cost), delta = bsDelta(lm, tau, vol);
      r1.push(hi - lo); r2.push(2 * wwWidth(lm, tau, vol, cost)); r3.push((lo + hi) / 2 - delta);
    }
    nnW.push(r1); wwW.push(r2); off.push(r3);
  }
  // colour scales stop at the 95th percentile so the blow-up of WW at expiry does not wash out the rest
  const q95 = (a) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(0.95 * (s.length - 1))]; };
  const wmax = Math.max(q95([...nnW.flat(), ...wwW.flat()]), 0.02);
  const omax = Math.max(q95(off.flat().map(Math.abs)), 0.02);
  grids = { nnW, wwW, off, wmax, omax };
}

function paint(canvas, grid, color) {
  const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = Math.round(Math.min(220, Math.max(150, w * 0.62)));
  canvas.style.height = h + "px"; canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
  const m = { l: 42, r: 6, t: 6, b: 40 }, cw = (w - m.l - m.r) / N_STEPS, ch = (h - m.t - m.b) / NY;
  for (let j = 0; j < NY; j++) for (let i = 0; i < N_STEPS; i++) {
    ctx.fillStyle = `rgb(${color(grid[j][i]).join(",")})`;
    ctx.fillRect(m.l + i * cw, m.t + j * ch, Math.ceil(cw), Math.ceil(ch));
  }
  // strike line and axes
  const yK = m.t + ((1.1 - 1) / 0.2) * (h - m.t - m.b);
  ctx.strokeStyle = css("--ink"); ctx.globalAlpha = 0.5; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(m.l, yK); ctx.lineTo(w - m.r, yK); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
  ctx.fillStyle = css("--ink"); ctx.font = `13px ${chartFont()}`; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  [1.1, 1.05, 1, 0.95, 0.9].forEach((v) => ctx.fillText(v.toFixed(2), m.l - 5, m.t + ((1.1 - v) / 0.2) * (h - m.t - m.b)));
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  [30, 20, 10, 1].forEach((d) => ctx.fillText(String(d), m.l + (N_STEPS - d + 0.5) * cw, h - m.b + 5));
  ctx.fillText("days to expiry", (m.l + w - m.r) / 2, h - 17);
  paperFrame(ctx, { m, w, h, X: (d) => m.l + (N_STEPS - d + 0.5) * cw, Y: (v) => m.t + ((1.1 - v) / 0.2) * (h - m.t - m.b), xt: [30, 20, 10], yt: [1.05, 1, 0.95], minor: false });
  canvas._geom = { m, cw, ch, w, h };
}

function scale(el, color, lo, hi, fmt) {
  const stops = Array.from({ length: 11 }, (_, i) => `rgb(${color(lo + ((hi - lo) * i) / 10).join(",")})`);
  el.innerHTML = `<span>${fmt(lo)}</span><i style="background:linear-gradient(90deg,${stops.join(",")})"></i><span>${fmt(hi)}</span>`;
}

function render() {
  if (!grids) return;
  const g = grids;
  paint($("hm-nn"), g.nnW, (v) => seqColor(v / g.wmax));
  paint($("hm-ww"), g.wwW, (v) => seqColor(v / g.wmax));
  paint($("hm-off"), g.off, (v) => divColor(v / g.omax));
  scale($("hm-scale-w"), (t) => seqColor(t), 0, 1, (t) => (t * g.wmax).toFixed(2) + (t > 0 ? "+" : ""));
  scale($("hm-scale-o"), (t) => divColor(t), -1, 1, (t) => (t < 0 ? "≤ −" : "≥ +") + Math.abs(t * g.omax).toFixed(2));
  const atm = (grid) => grid[(NY - 1) / 2][15];
  $("hm-summary").textContent =
    `At the money with 15 days left the network's band is ${atm(g.nnW).toFixed(3)} shares wide against ${atm(g.wwW).toFixed(3)} for Whalley-Wilmott ` +
    `(${(atm(g.nnW) / atm(g.wwW)).toFixed(2)}×).`;
}

function hover(canvas, grid, fmt) {
  const tip = $("hm-tip");
  chartPointers(canvas, (e) => {
    tip._source = canvas;
    const G = canvas._geom; if (!G || !grids) return;
    const r = canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const i = Math.floor((x - G.m.l) / G.cw), j = Math.floor((y - G.m.t) / G.ch);
    if (i < 0 || i >= N_STEPS || j < 0 || j >= NY) { tip.hidden = true; return; }
    tip.hidden = false;
    tip.innerHTML = `S/K ${MNY[j].toFixed(3)} · ${DAYS[i]} days left<br><b>${fmt(grids[grid][j][i])}</b>`;
    const pr = canvas.closest(".heat").getBoundingClientRect();
    tip.style.left = Math.min(e.clientX - pr.left + 12, pr.width - 170) + "px"; tip.style.top = e.clientY - pr.top + 12 + "px";
  }, () => { if (tip._source === canvas) tip.hidden = true; });
}

export async function startLearned() {
  if (!$("learned")) return;
  nets = await fetch("data/networks.json").then((r) => r.json());
  $("hm-model").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    $("hm-model").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b));
    st.model = b.dataset.v; compute(); render();
  });
  $("hm-cost").addEventListener("input", (e) => { st.cost = +e.target.value; $("hm-cost-out").textContent = st.cost + " bp"; compute(); render(); });
  $("hm-vol").addEventListener("input", (e) => { st.vol = +e.target.value; $("hm-vol-out").textContent = Math.round(st.vol * 100) + "%"; compute(); render(); });
  hover($("hm-nn"), "nnW", (v) => `band width ${v.toFixed(3)} shares`);
  hover($("hm-ww"), "wwW", (v) => `band width ${v.toFixed(3)} shares`);
  hover($("hm-off"), "off", (v) => `centre ${v >= 0 ? "+" : ""}${v.toFixed(3)} vs delta`);
  window.addEventListener("redraw-note", render);
  compute(); render();
}
