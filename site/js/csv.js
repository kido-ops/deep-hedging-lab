// "Download CSV" for any rendered table: reads the table as shown (same numbers, same rounding).
const cellText = (c) => c.innerText.replace(/\s*\n\s*/g, " ").replace(/−/g, "-").trim();
const quote = (t) => (/[",\n]/.test(t) ? `"${t.replace(/"/g, '""')}"` : t);

export function tableToCSV(table) {
  return [...table.rows].map((row) => [...row.cells].map((c) => quote(cellText(c))).join(",")).join("\n");
}

export function attachCSV(table, filename, label = "Download CSV") {
  if (!table || table.dataset.csv) return;
  table.dataset.csv = "1";
  const btn = document.createElement("button");
  btn.className = "btn btn-sm csv-btn";
  btn.type = "button";
  btn.textContent = label;
  btn.setAttribute("aria-label", `${label}: ${filename}`);
  btn.addEventListener("click", () => {
    const blob = new Blob([tableToCSV(table) + "\n"], { type: "text/csv;charset=utf-8" });
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: filename });
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  const anchor = table.closest(".scroll") || table;
  anchor.insertAdjacentElement("afterend", btn);
}
