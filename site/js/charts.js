// Minimal responsive canvas charts (no dependencies).

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function niceTicks(lo, hi, count = 5) {
  if (!(hi > lo)) { hi = lo + 1; }
  const span = hi - lo, step0 = span / count, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => span / s <= count) || 10 * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * span; v += step) out.push(+v.toFixed(10));
  return out;
}

// spec: { series:[{x,y,color,width,dash,step,fill}], bands:[{x,lo,hi,color}],
//         errors:[{x,y,lo,hi,color}], xLabel, yLabel, xFmt, yFmt, xDomain, yDomain,
//         height, zeroLine, vlines:[{x,color,label}] }
export function drawChart(canvas, spec) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || canvas.parentElement.clientWidth;
  const h = spec.height || Math.max(200, Math.min(320, w * 0.55));
  canvas.style.height = h + "px";
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
  const narrow = w < 420;
  const m = { l: narrow ? 44 : 54, r: 12, t: 12, b: spec.xLabel ? 42 : 26 };
  const xs = [], ys = [];
  (spec.series || []).forEach((s) => { xs.push(...s.x); ys.push(...s.y.filter(Number.isFinite)); });
  (spec.bands || []).forEach((b) => { xs.push(...b.x); ys.push(...b.lo, ...b.hi); });
  (spec.errors || []).forEach((e) => { xs.push(...e.x); ys.push(...e.lo, ...e.hi); });
  let [x0, x1] = spec.xDomain || [Math.min(...xs), Math.max(...xs)];
  if (spec.xPad) { const px = (x1 - x0) * spec.xPad; x0 -= px; x1 += px; }
  let [y0, y1] = spec.yDomain || [Math.min(...ys), Math.max(...ys)];
  if (!spec.yDomain) { const pad = (y1 - y0 || 1) * 0.06; y0 -= pad; y1 += pad; }
  if (spec.zeroLine && !spec.yDomain) { y0 = Math.min(y0, 0); y1 = Math.max(y1, 0); }
  const X = (v) => m.l + ((v - x0) / (x1 - x0 || 1)) * (w - m.l - m.r);
  const Y = (v) => h - m.b - ((v - y0) / (y1 - y0 || 1)) * (h - m.t - m.b);
  const grid = css("--grid"), ink = css("--muted");
  ctx.font = `${narrow ? 10 : 11}px ${css("--font-ui")}`; ctx.fillStyle = ink; ctx.strokeStyle = grid; ctx.lineWidth = 1;
  const xf = spec.xFmt || ((v) => v), yf = spec.yFmt || ((v) => v);
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  niceTicks(y0, y1, narrow ? 4 : 5).forEach((v) => {
    ctx.beginPath(); ctx.moveTo(m.l, Y(v)); ctx.lineTo(w - m.r, Y(v)); ctx.stroke();
    ctx.fillText(yf(v), m.l - 6, Y(v));
  });
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  (spec.xTicks || niceTicks(x0, x1, narrow ? 4 : 6)).forEach((v) => ctx.fillText(xf(v), X(v), h - m.b + 6));
  if (spec.xLabel) ctx.fillText(spec.xLabel, (m.l + w - m.r) / 2, h - 16);
  if (spec.yLabel && !narrow) { ctx.save(); ctx.translate(11, (m.t + h - m.b) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(spec.yLabel, 0, -4); ctx.restore(); }
  if (spec.zeroLine && y0 < 0 && y1 > 0) {
    ctx.strokeStyle = ink; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(m.l, Y(0)); ctx.lineTo(w - m.r, Y(0)); ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.save(); ctx.beginPath(); ctx.rect(m.l, m.t - 2, w - m.l - m.r, h - m.t - m.b + 4); ctx.clip();
  (spec.bands || []).forEach((b) => {
    ctx.fillStyle = b.color; ctx.beginPath();
    b.x.forEach((v, i) => (i ? ctx.lineTo(X(v), Y(b.hi[i])) : ctx.moveTo(X(v), Y(b.hi[i]))));
    for (let i = b.x.length - 1; i >= 0; i--) ctx.lineTo(X(b.x[i]), Y(b.lo[i]));
    ctx.closePath(); ctx.fill();
  });
  (spec.vlines || []).forEach((v) => {
    ctx.strokeStyle = v.color; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(X(v.x), m.t); ctx.lineTo(X(v.x), h - m.b); ctx.stroke(); ctx.setLineDash([]);
  });
  (spec.series || []).forEach((s) => {
    ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2; ctx.setLineDash(s.dash || []); ctx.beginPath();
    let started = false;
    s.x.forEach((xv, i) => {
      const yv = s.y[i]; if (!Number.isFinite(yv)) { started = false; return; }
      if (!started) { ctx.moveTo(X(xv), Y(yv)); started = true; }
      else if (s.step) { ctx.lineTo(X(xv), Y(s.y[i - 1])); ctx.lineTo(X(xv), Y(yv)); }
      else ctx.lineTo(X(xv), Y(yv));
    });
    ctx.stroke(); ctx.setLineDash([]);
    if (s.fill) { ctx.lineTo(X(s.x[s.x.length - 1]), Y(Math.max(y0, 0))); ctx.lineTo(X(s.x[0]), Y(Math.max(y0, 0))); ctx.closePath(); ctx.fillStyle = s.fill; ctx.fill(); }
    if (s.dots) { ctx.fillStyle = s.color; s.x.forEach((xv, i) => { ctx.beginPath(); ctx.arc(X(xv), Y(s.y[i]), 3, 0, 7); ctx.fill(); }); }
  });
  (spec.errors || []).forEach((e) => {
    ctx.strokeStyle = e.color; ctx.fillStyle = e.color; ctx.lineWidth = 1.5;
    e.x.forEach((xv, i) => {
      const px = X(xv);
      ctx.beginPath(); ctx.moveTo(px, Y(e.lo[i])); ctx.lineTo(px, Y(e.hi[i])); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(px - 4, Y(e.lo[i])); ctx.lineTo(px + 4, Y(e.lo[i])); ctx.moveTo(px - 4, Y(e.hi[i])); ctx.lineTo(px + 4, Y(e.hi[i])); ctx.stroke();
      ctx.beginPath(); ctx.arc(px, Y(e.y[i]), 3.5, 0, 7); ctx.fill();
    });
  });
  ctx.restore();
}

export function legend(el, items) {
  el.innerHTML = items.map((i) => `<span class="key"><i style="background:${i.color}${i.dash ? ";opacity:.6" : ""}"></i>${i.label}</span>`).join("");
}
