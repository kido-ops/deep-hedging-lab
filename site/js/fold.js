// Folds "heading + everything up to the next heading" into a <details>, with a one-line answer under the title.
// Charts are redrawn on opening, since a closed one has no width.
export function fold(headings, answer = () => "", open = () => false) {
  for (const h of headings) {
    const d = document.createElement("details"), s = document.createElement("summary"), body = [];
    d.className = "q"; h.before(d);
    for (let n = h.nextSibling; n && !/^H[23]$/.test(n.nodeName); n = n.nextSibling) body.push(n);
    s.append(h); d.append(s, ...body);
    const a = answer(h.id); if (a) { const p = document.createElement("p"); p.className = "q-a"; p.textContent = a; s.append(p); }
    d.open = open(h.id);
    d.addEventListener("toggle", () => { if (d.open) window.dispatchEvent(new Event("redraw-note")); });
  }
}

export function openAll(button, host) {
  button.addEventListener("click", () => {
    const open = button.getAttribute("aria-pressed") !== "true";
    host.querySelectorAll("details.q").forEach((d) => { d.open = open; });
    button.setAttribute("aria-pressed", open); button.textContent = open ? "Close all" : "Open all";
  });
}

// A link to something inside a closed question opens every level above it, then scrolls there.
export function reveal(id) {
  const t = id && document.getElementById(id);
  if (!t) return;
  for (let d = t.closest("details"); d; d = d.parentElement.closest("details")) d.open = true;
  const own = t.querySelector(":scope > details.q"); if (own) own.open = true;
  t.scrollIntoView();
}
