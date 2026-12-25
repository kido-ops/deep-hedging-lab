// Density maps in the style of a persistence spectrum: how often each (x, y) is visited, log colour scale.
import { paperFrame, chartFont } from "./charts.js";
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
// ColorBrewer YlGnBu (light page) and its reverse (dark page): lightness changes monotonically, readable in grey and by colour-blind readers
const RAMP = ["#ffffd9", "#edf8b1", "#c7e9b4", "#7fcdbb", "#41b6c4", "#1d91c0", "#225ea8", "#253494", "#081d58"].map(hex);
const dark = () => matchMedia("(prefers-color-scheme: dark)").matches && document.documentElement.dataset.theme !== "light";
export function densityColor(t) {
  const r = dark() ? RAMP.slice().reverse() : RAMP, x = Math.min(Math.max(t, 0), 1) * (r.length - 1), i = Math.min(Math.floor(x), r.length - 2);
  return r[i].map((v, k) => Math.round(v + (r[i + 1][k] - v) * (x - i)));
}
// spec: { grid (row 0 = lowest y), nx, ny, x: [lo, hi], y: [lo, hi], max, xt, yt, xLabel, yLabel, title, line: { x, y }, height }
export function drawDensity(canvas, spec) {
  const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = spec.height || Math.round(Math.max(236, Math.min(270, w * 0.9)));
  if (!w) return;
  canvas.style.height = h + "px"; canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d"), fs = 13, m = { l: spec.yLabel ? 52 : 34, r: 6, t: 24, b: spec.xLabel ? 42 : 22 };
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
  const pw = w - m.l - m.r, ph = h - m.t - m.b, X = (v) => m.l + ((v - spec.x[0]) / (spec.x[1] - spec.x[0])) * pw, Y = (v) => m.t + ph - ((v - spec.y[0]) / (spec.y[1] - spec.y[0])) * ph;
  const off = Object.assign(document.createElement("canvas"), { width: spec.nx, height: spec.ny }), o = off.getContext("2d"), img = o.createImageData(spec.nx, spec.ny);
  for (let j = 0; j < spec.ny; j++) for (let i = 0; i < spec.nx; i++) {
    const c = spec.grid[j * spec.nx + i], p = 4 * ((spec.ny - 1 - j) * spec.nx + i);
    if (c > 0) { const [r, g, b] = densityColor(0.12 + (0.88 * Math.log(c)) / Math.log(Math.max(spec.max, 2))); img.data.set([r, g, b, 255], p); }
  }
  o.putImageData(img, 0, 0); ctx.imageSmoothingEnabled = false; ctx.drawImage(off, m.l, m.t, pw, ph);
  if (spec.line) {
    ctx.save(); ctx.beginPath(); ctx.rect(m.l, m.t, pw, ph); ctx.clip();
    for (const [color, width] of [[css("--bg"), 3.6], [css("--bad"), 1.6]]) {
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath(); let on = false;
      spec.line.x.forEach((v, i) => { const y = spec.line.y[i]; if (!Number.isFinite(y)) { on = false; return; } on ? ctx.lineTo(X(v), Y(y)) : ctx.moveTo(X(v), Y(y)); on = true; });
      ctx.stroke();
    }
    ctx.restore();
  }
  paperFrame(ctx, { m, w, h, X, Y, xt: spec.xt, yt: spec.yt });
  ctx.fillStyle = css("--ink"); ctx.font = `${fs}px ${chartFont()}`;
  ctx.textAlign = "right"; ctx.textBaseline = "middle"; spec.yt.forEach((v) => ctx.fillText(String(v).replace("-", "−"), m.l - 5, Y(v)));
  ctx.textAlign = "center"; ctx.textBaseline = "top"; spec.xt.forEach((v) => ctx.fillText(String(v), X(v), h - m.b + 5));
  if (spec.xLabel) ctx.fillText(spec.xLabel, m.l + pw / 2, h - fs - 4);
  if (spec.yLabel) { ctx.save(); ctx.textBaseline = "middle"; ctx.translate(10, m.t + ph / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(spec.yLabel, 0, 0); ctx.restore(); }
  ctx.textAlign = "left"; ctx.textBaseline = "alphabetic"; ctx.font = `600 ${fs + 0.5}px ${chartFont()}`; ctx.fillText(spec.title, m.l, m.t - 8);
}
export function densityScale(el, max, label) {
  el.innerHTML = `<span>${label}: 1</span><i style="background:linear-gradient(90deg,${Array.from({ length: 11 }, (_, i) => `rgb(${densityColor(0.12 + 0.088 * i).join(",")})`).join(",")})"></i><span>${max.toLocaleString("en-US")} (log scale)</span>`;
}
