// Minimal responsive canvas charts (no dependencies).

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export function niceTicks(lo, hi, count = 5) {
  if (!(hi > lo)) { hi = lo + 1; }
  const span = hi - lo, step0 = span / count, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => span / s <= count) || 10 * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * span; v += step) out.push(+v.toFixed(10));
  return out;
}

// spec: { series:[{x,y,color,width,dash,step,fill,name}], bands:[{x,lo,hi,color,name}],
//         errors:[{x,y,lo,hi,color,name}], points:[{x,y,color,r,name,tip,text,hollow}],
//         xLabel, yLabel, xFmt, yFmt, xDomain, yDomain, height, zeroLine, vlines:[{x,color}],
//         hover: "x" (default: crosshair snapped to x, every named layer listed)
//              | "nearest" (closest point) | false,
//         hoverX: x positions to snap to (for dodged errors), tipTitle(x), tipFmt(v) }
// Only layers with a `name` appear in the tooltip.
// Two looks, chosen by the CSS variable --chart: "paper" (journal figure: full frame, inward ticks,
// serif, no grid, one marker shape per method) and the plain one used by the guided tour.
export function marker(ctx, kind, x, y, r) {
  ctx.beginPath();
  if (kind === "square") ctx.rect(x - r * 0.88, y - r * 0.88, r * 1.76, r * 1.76);
  else if (kind === "triangle" || kind === "down") { const s = kind === "down" ? -1 : 1; ctx.moveTo(x, y - s * r * 1.15); ctx.lineTo(x + r * 1.08, y + s * r * 0.8); ctx.lineTo(x - r * 1.08, y + s * r * 0.8); ctx.closePath(); }
  else if (kind === "diamond") { ctx.moveTo(x, y - r * 1.3); ctx.lineTo(x + r * 1.1, y); ctx.lineTo(x, y + r * 1.3); ctx.lineTo(x - r * 1.1, y); ctx.closePath(); }
  else if (kind === "cross") { const a = r * 0.9, b = r * 0.32; ctx.moveTo(x - a, y - b); for (const [p, q] of [[-b, -b], [-b, -a], [b, -a], [b, -b], [a, -b], [a, b], [b, b], [b, a], [-b, a], [-b, b], [-a, b]]) ctx.lineTo(x + p, y + q); ctx.closePath(); }
  else ctx.arc(x, y, r, 0, 7);
}
export const isPaper = () => css("--chart") === "paper";
export const chartFont = () => css(isPaper() ? "--font-fig" : "--font-ui");

// Frame with ticks on all four sides, pointing in; minor ticks halfway between the labelled ones.
export function paperFrame(ctx, { m, w, h, X, Y, xt, yt, minor = true }) {
  const L = m.l, R = w - m.r, T = m.t, B = h - m.b;
  ctx.save(); ctx.strokeStyle = css("--axis"); ctx.lineWidth = 1; ctx.setLineDash([]);
  ctx.strokeRect(L + 0.5, T + 0.5, R - L - 1, B - T - 1);
  const mids = (t) => (minor && t.length > 1 ? [t[0] - (t[1] - t[0]) / 2, ...t.map((v, i) => v + ((t[i + 1] ?? v + v - t[i - 1]) - v) / 2)] : []);
  const tick = (x0, y0, x1, y1) => { ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke(); };
  for (const [vals, len] of [[xt, 5], [mids(xt), 3]]) vals.forEach((v) => { const p = Math.round(X(v)) + 0.5; if (p > L + 1 && p < R - 1) { tick(p, B, p, B - len); tick(p, T, p, T + len); } });
  for (const [vals, len] of [[yt, 5], [mids(yt), 3]]) vals.forEach((v) => { const p = Math.round(Y(v)) + 0.5; if (p > T + 1 && p < B - 1) { tick(L, p, L + len, p); tick(R, p, R - len, p); } });
  ctx.restore();
}
export function drawChart(canvas, spec) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || canvas.parentElement.clientWidth;
  const h = spec.height || Math.max(200, Math.min(320, w * 0.55));
  canvas.style.height = h + "px";
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
  const paper = isPaper(), font = chartFont();
  const narrow = w < 420, fs = spec.fontSize || (paper ? (narrow ? 12 : 13.5) : narrow ? 10 : 11);
  const m = { l: spec.marginLeft ?? (paper ? (spec.yLabel ? 60 : 42) : narrow ? 44 : 54), r: spec.marginRight ?? 12, t: paper ? 8 : 12, b: spec.xLabel ? 30 + fs : 15 + fs };
  const xs = [], ys = [];
  (spec.series || []).forEach((s) => { xs.push(...s.x); ys.push(...s.y.filter(Number.isFinite)); });
  (spec.bands || []).forEach((b) => { xs.push(...b.x); ys.push(...b.lo, ...b.hi); });
  (spec.errors || []).forEach((e) => { xs.push(...e.x); ys.push(...e.lo, ...e.hi); });
  (spec.points || []).forEach((p) => { xs.push(p.x); ys.push(p.y); });
  let [x0, x1] = spec.xDomain || [Math.min(...xs), Math.max(...xs)];
  if (spec.xPad) { const px = (x1 - x0) * spec.xPad; x0 -= px; x1 += px; }
  let [y0, y1] = spec.yDomain || [Math.min(...ys), Math.max(...ys)];
  if (!spec.yDomain) { const pad = (y1 - y0 || 1) * 0.06; y0 -= pad; y1 += pad; }
  if (spec.zeroLine && !spec.yDomain) { y0 = Math.min(y0, 0); y1 = Math.max(y1, 0); }
  const X = (v) => m.l + ((v - x0) / (x1 - x0 || 1)) * (w - m.l - m.r);
  const Y = (v) => h - m.b - ((v - y0) / (y1 - y0 || 1)) * (h - m.t - m.b);
  const grid = css("--grid"), ink = css(paper ? "--ink" : "--muted");
  ctx.font = `${fs}px ${font}`; ctx.fillStyle = ink; ctx.strokeStyle = grid; ctx.lineWidth = 1;
  const mn = (g) => (v) => String(g(v)).replace(/^-/, "−"), xf = mn(spec.xFmt || ((v) => v)), yf = mn(spec.yFmt || ((v) => v));
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  const yt = spec.yTicks || niceTicks(y0, y1, narrow ? 4 : 5), xt = spec.xTicks || niceTicks(x0, x1, narrow ? 4 : 6);
  yt.forEach((v) => {
    if (!paper) { ctx.beginPath(); ctx.moveTo(m.l, Y(v)); ctx.lineTo(w - m.r, Y(v)); ctx.stroke(); }
    ctx.fillText(yf(v), m.l - 6, Y(v));
  });
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  xt.forEach((v) => ctx.fillText(xf(v), X(v), h - m.b + 6));
  if (spec.xLabel) ctx.fillText(spec.xLabel, (m.l + w - m.r) / 2, h - fs - 5);
  if (spec.yLabel && (paper || !narrow)) { ctx.save(); ctx.textBaseline = paper ? "middle" : "top"; ctx.translate(paper ? 13 : 11, (m.t + h - m.b) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(spec.yLabel, 0, -4); ctx.restore(); }
  if (spec.zeroLine && y0 < 0 && y1 > 0) {
    ctx.strokeStyle = paper ? css("--axis") : ink; ctx.lineWidth = paper ? 0.8 : 1; ctx.setLineDash(paper ? [] : [3, 3]); ctx.beginPath(); ctx.moveTo(m.l, Y(0)); ctx.lineTo(w - m.r, Y(0)); ctx.stroke(); ctx.setLineDash([]);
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
  const dot = (kind, x, y, r, color, open) => {  // open markers are filled with the page colour, as in print
    marker(ctx, paper ? kind : "circle", x, y, r);
    if (paper && open) { ctx.fillStyle = css("--bg"); ctx.fill(); ctx.strokeStyle = color; ctx.lineWidth = 1.3; ctx.setLineDash([]); ctx.stroke(); } else { ctx.fillStyle = color; ctx.fill(); }
  };
  (spec.series || []).forEach((s) => {
    ctx.strokeStyle = s.color; ctx.lineWidth = (s.width || 2) * (paper ? 0.75 : 1); ctx.lineJoin = "round"; ctx.setLineDash(s.dash || []); ctx.beginPath();
    let started = false;
    s.x.forEach((xv, i) => {
      const yv = s.y[i]; if (!Number.isFinite(yv)) { started = false; return; }
      if (!started) { ctx.moveTo(X(xv), Y(yv)); started = true; }
      else if (s.step) { ctx.lineTo(X(xv), Y(s.y[i - 1])); ctx.lineTo(X(xv), Y(yv)); }
      else ctx.lineTo(X(xv), Y(yv));
    });
    ctx.stroke(); ctx.setLineDash([]);
    if (s.fill) { ctx.lineTo(X(s.x[s.x.length - 1]), Y(Math.max(y0, 0))); ctx.lineTo(X(s.x[0]), Y(Math.max(y0, 0))); ctx.closePath(); ctx.fillStyle = s.fill; ctx.fill(); }
    if (s.dots) s.x.forEach((xv, i) => dot(s.marker, X(xv), Y(s.y[i]), paper ? 4 : 3, s.color, s.open));
  });
  (spec.errors || []).forEach((e) => {
    e.x.forEach((xv, i) => {
      ctx.strokeStyle = e.color; ctx.lineWidth = paper ? 1.1 : 1.5;
      const px = X(xv), c = paper ? 3 : 4;
      ctx.beginPath(); ctx.moveTo(px, Y(e.lo[i])); ctx.lineTo(px, Y(e.hi[i])); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(px - c, Y(e.lo[i])); ctx.lineTo(px + c, Y(e.lo[i])); ctx.moveTo(px - c, Y(e.hi[i])); ctx.lineTo(px + c, Y(e.hi[i])); ctx.stroke();
      dot(e.marker, px, Y(e.y[i]), paper ? 4 : 3.5, e.color, e.open);
    });
  });
  (spec.points || []).forEach((p) => {
    const r = p.r || 5;
    ctx.beginPath(); ctx.arc(X(p.x), Y(p.y), r + 2, 0, 7); ctx.fillStyle = css("--bg"); ctx.fill();
    marker(ctx, paper ? p.marker : "circle", X(p.x), Y(p.y), r);
    if (p.hollow) { ctx.strokeStyle = p.color; ctx.lineWidth = 2; ctx.stroke(); } else { ctx.fillStyle = p.color; ctx.fill(); }
  });
  ctx.restore();
  if (paper) paperFrame(ctx, { m, w, h, X, Y, xt, yt, minor: spec.minor !== false });
  // free-form annotations drawn by the caller in data coordinates
  if (spec.overlay) { ctx.save(); spec.overlay(ctx, { X, Y, m, w, h, fs, css }); ctx.restore(); }
  // direct labels at the end of each series that has `label` (text in ink, a colour swatch carries identity)
  if (spec.endLabels) {
    ctx.font = `600 ${fs}px ${font}`; ctx.textBaseline = "middle"; ctx.textAlign = "left";
    const labs = (spec.series || []).filter((s) => s.label).map((s) => {
      let i = s.x.length - 1; while (i > 0 && !Number.isFinite(s.y[i])) i--;
      return { s, x: X(s.x[i]), y: Y(s.y[i]) };
    }).sort((a, b) => a.y - b.y);
    for (let i = 1; i < labs.length; i++) labs[i].y = Math.max(labs[i].y, labs[i - 1].y + fs + 5);
    const over = labs.length ? labs[labs.length - 1].y - (h - m.b) : 0;
    if (over > 0) labs.forEach((l) => (l.y -= over));
    labs.forEach((l) => {
      ctx.strokeStyle = l.s.color; ctx.lineWidth = 3; ctx.setLineDash([]);
      ctx.beginPath(); ctx.moveTo(l.x + 6, l.y); ctx.lineTo(l.x + 16, l.y); ctx.stroke();
      ctx.fillStyle = css("--ink"); ctx.fillText(l.s.label, l.x + 21, l.y);
    });
    ctx.font = `${fs}px ${font}`;
  }
  ctx.fillStyle = css("--ink"); ctx.textAlign = "left"; ctx.textBaseline = "middle";
  const label = (t, x, y) => { if (paper) { ctx.strokeStyle = css("--bg"); ctx.lineWidth = 4; ctx.lineJoin = "round"; ctx.strokeText(t, x, y); } ctx.fillText(t, x, y); };
  (spec.points || []).filter((p) => p.text).forEach((p) => {
    const r = p.r || 5;
    if (p.textPos === "below" || p.textPos === "above") {
      // centred under/over the point, kept inside the plot
      const tw = ctx.measureText(p.text).width, cx = Math.min(Math.max(X(p.x), m.l + tw / 2), w - m.r - tw / 2);
      ctx.textAlign = "center";
      label(p.text, cx, Y(p.y) + (p.textPos === "below" ? r + 9 : -r - 9));
      ctx.textAlign = "left";
      return;
    }
    const tx = X(p.x) + r + 6, right = p.textPos === "left" || tx + ctx.measureText(p.text).width > w - m.r;
    ctx.textAlign = right ? "right" : "left";
    label(p.text, right ? X(p.x) - r - 6 : tx, Y(p.y));
  });
  canvas._chart = { spec, X, Y, m, w, h, xf, yf };
  if (spec.hover !== false) attachHover(canvas);
}

// ---------- hover layer: crosshair + tooltip (DOM overlay, no canvas redraw) ----------

const esc = (t) => String(t).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
const sw = (c, dash) => `<i class="ch-sw" style="${dash ? `background:repeating-linear-gradient(90deg,${c} 0 4px,transparent 4px 6px)` : `background:${c}`}"></i>`;

function overlay(canvas) {
  if (canvas._ov) return canvas._ov;
  const host = canvas.parentElement;
  if (getComputedStyle(host).position === "static") host.style.position = "relative";
  const mk = (cls) => { const d = document.createElement("div"); d.className = cls; d.hidden = true; host.appendChild(d); return d; };
  const ov = { line: mk("ch-line"), tip: mk("ch-tip"), dots: [] };
  ov.tip.setAttribute("role", "status");
  ov.hide = () => { ov.line.hidden = ov.tip.hidden = true; ov.dots.forEach((d) => (d.hidden = true)); };
  ov.dot = (i, x, y, color) => {
    if (!ov.dots[i]) ov.dots[i] = mk("ch-dot");
    Object.assign(ov.dots[i].style, { left: x + "px", top: y + "px", background: color });
    ov.dots[i].hidden = false;
  };
  canvas._ov = ov;
  return ov;
}

function nearestIdx(xs, target) {
  let best = 0;
  for (let i = 1; i < xs.length; i++) if (Math.abs(xs[i] - target) < Math.abs(xs[best] - target)) best = i;
  return best;
}

// Touch pointers leave the canvas immediately after a tap. Keep the value readable.
export function chartPointers(canvas, show, hide) {
  let timer;
  const inspect = (e) => {
    clearTimeout(timer);
    show(e);
    if (e.pointerType === "touch") timer = setTimeout(hide, 3200);
  };
  canvas.addEventListener("pointermove", inspect);
  canvas.addEventListener("pointerdown", inspect);
  canvas.addEventListener("pointerleave", (e) => { if (e.pointerType !== "touch") hide(); });
  canvas.addEventListener("pointercancel", () => { clearTimeout(timer); hide(); });
}

function attachHover(canvas) {
  if (canvas._hoverBound) return;
  canvas._hoverBound = true;
  const move = (ev) => {
    const c = canvas._chart; if (!c) return;
    const ov = overlay(canvas), { spec, X, Y, m, w, h, xf } = c;
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
    if (mx < m.l - 8 || mx > w - m.r + 8 || my < 0 || my > h) { ov.hide(); return; }
    const off = { x: canvas.offsetLeft, y: canvas.offsetTop };
    const tf = spec.tipFmt || ((v) => (Math.abs(v) >= 100 ? v.toFixed(1) : v.toFixed(3)));
    ov.dots.forEach((d) => (d.hidden = true));
    let title, rows = [], ax;
    if (spec.hover === "nearest") {
      const pts = (spec.points || []).filter((p) => p.name);
      if (!pts.length) return;
      const d2 = (p) => (X(p.x) - mx) ** 2 + (Y(p.y) - my) ** 2;
      const p = pts.reduce((a, b) => (d2(b) < d2(a) ? b : a));
      if (d2(p) > 40 ** 2) { ov.hide(); return; }
      ov.dot(0, off.x + X(p.x), off.y + Y(p.y), p.color);
      title = `${sw(p.color, p.hollow)}${esc(p.name)}`;
      rows = (p.tip || []).map(([k, v]) => `<span>${esc(k)}</span><b>${esc(v)}</b>`);
      ax = X(p.x); ov.line.hidden = true;
    } else {
      const layers = [
        ...(spec.bands || []).filter((b) => b.name).map((b) => ({ ...b, kind: "band" })),
        ...(spec.series || []).filter((s) => s.name).map((s) => ({ ...s, kind: "line" })),
        ...(spec.errors || []).filter((e) => e.name).map((e) => ({ ...e, kind: "err" })),
      ];
      if (!layers.length) { ov.hide(); return; }
      const base = spec.hoverX || layers[0].x;
      let k = 0;
      for (let i = 1; i < base.length; i++) if (Math.abs(X(base[i]) - mx) < Math.abs(X(base[k]) - mx)) k = i;
      const bx = base[k];
      ax = X(bx);
      Object.assign(ov.line.style, { left: off.x + ax + "px", top: off.y + m.t + "px", height: h - m.t - m.b + "px" });
      ov.line.hidden = false;
      title = esc(spec.tipTitle ? spec.tipTitle(bx) : `${spec.xLabel || "x"}: ${xf(bx)}`);
      let di = 0;
      const seen = new Set();
      layers.forEach((L) => {
        const i = L.x.length === base.length ? k : nearestIdx(L.x, bx);
        const key = L.name + "|" + L.kind;
        if (seen.has(key)) return; seen.add(key);
        if (L.kind === "band") {
          rows.push(`<span>${sw(L.swatch || L.color)}${esc(L.name)}</span><b>${tf(L.lo[i])} – ${tf(L.hi[i])}</b>`);
        } else {
          const y = L.y[i]; if (!Number.isFinite(y)) return;
          const ci = L.kind === "err" ? ` <em>[${tf(L.lo[i])}, ${tf(L.hi[i])}]</em>` : "";
          rows.push(`<span>${sw(L.color, L.dash && L.dash.length)}${esc(L.name)}</span><b>${tf(y)}${ci}</b>`);
          ov.dot(di++, off.x + X(L.x[i]), off.y + Y(y), L.color);
        }
      });
    }
    ov.tip.innerHTML = `<div class="ch-tt">${title}</div>${rows.length ? `<div class="ch-rows">${rows.join("")}</div>` : ""}`;
    ov.tip.hidden = false;
    const tw = ov.tip.offsetWidth, th = ov.tip.offsetHeight;
    let left = off.x + ax + 14;
    if (left + tw > off.x + w) left = off.x + ax - tw - 14;
    left = Math.max(off.x, left);
    const top = Math.min(Math.max(off.y + my - th / 2, off.y), off.y + h - th);
    Object.assign(ov.tip.style, { left: left + "px", top: top + "px" });
  };
  chartPointers(canvas, move, () => canvas._ov && canvas._ov.hide());
}

const SHAPE = {
  circle: '<circle cx="14" cy="6" r="3.6"/>', square: '<rect x="10.8" y="2.8" width="6.4" height="6.4"/>', triangle: '<path d="M14 1.6l4 7.2h-8z"/>',
  down: '<path d="M14 10.4l4-7.2h-8z"/>', diamond: '<path d="M14 1.2l4 4.8-4 4.8-4-4.8z"/>', cross: '<path d="M12.8 2.4h2.4v2.4h2.4v2.4h-2.4v2.4h-2.4V7.2h-2.4V4.8h2.4z"/>',
};
// items: { label, color, dash: true | [on, off], marker, open, line: false (marker only), area: true (shaded band) }
export function legend(el, items) {
  if (!isPaper()) {
    const sw = (i) => (i.dash ? `background:repeating-linear-gradient(90deg,${i.color} 0 5px,transparent 5px 8px)` : `background:${i.color}`);
    el.innerHTML = items.map((i) => `<span class="key"><i style="${sw(i)}"></i>${i.label}</span>`).join("");
    return;
  }
  el.innerHTML = items.map((i) => {
    const dash = Array.isArray(i.dash) ? i.dash.join(" ") : i.dash ? "5 3" : "";
    const line = i.area ? `<rect x="1" y="1" width="26" height="10" fill="${i.color}"/>` : i.line === false ? "" : `<path d="M0 6h28" stroke="${i.color}" stroke-width="1.6" stroke-dasharray="${dash}"/>`;
    return `<span class="key"><svg width="28" height="12" aria-hidden="true">${line}${i.marker ? `<g ${i.open ? `fill="var(--bg)" stroke="${i.color}" stroke-width="1.3"` : `fill="${i.color}"`}>${SHAPE[i.marker]}</g>` : ""}</svg>${i.label}</span>`;
  }).join("");
}
