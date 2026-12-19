"""Print the study's headline tables as Markdown (used for the README)."""
import json
from pathlib import Path

R = json.loads((Path(__file__).resolve().parents[1] / "results" / "results.json").read_text())
NAME = {"gbm": "GBM", "merton": "Merton", "heston": "Heston"}


def saved(d):  # WW price - NN price, positive = network better
    return -d[0], -d[2], -d[1]


def fmt(t, n=3):
    v, lo, hi = t
    return f"{v:+.{n}f} [{lo:+.{n}f}, {hi:+.{n}f}]"


print("### In-model: indifference price (lower is better), vol 20%\n")
print("| Model | Cost (bp) | BS delta | Whalley-Wilmott | Neural band | NN seeds 0/1/2 | Saved vs WW [95% CI] | CVaR95 saved vs WW |")
print("|---|---:|---:|---:|---:|---:|---:|---:|")
for r in R["in_model"]:
    h = r["hedgers"]
    best = min(("delta", "ww", "nn"), key=lambda k: h[k]["price"])
    p = {k: (f"**{h[k]['price']:.3f}**" if k == best else f"{h[k]['price']:.3f}") for k in ("delta", "ww", "nn")}
    print(
        f"| {NAME[r['model']]} | {round(r['cost'] * 1e4)} | {p['delta']} | {p['ww']} | "
        f"{p['nn']} | {' / '.join(f'{p:.3f}' for p in r['nn_seed_prices'])} | "
        f"{fmt(saved(r['diff']['nn_minus_ww_entropic']))} | {fmt(saved(r['diff']['nn_minus_ww_cvar95']))} |"
    )

print(f"\n### Cross-model misspecification ({round(R['config']['cross_cost'] * 1e4)} bp): price saved vs WW\n")
models = ["gbm", "heston", "merton"]
print("| trained \\ tested | " + " | ".join(NAME[m] for m in models) + " |")
print("|---|" + "---:|" * len(models))
for t in models:
    cells = []
    for e in models:
        row = next(c for c in R["cross"] if c["train"] == t and c["eval"] == e)
        s = saved(row["minus_ww_entropic"])
        agree = sum(1 for q in row["seeds"] if (q["minus_ww_entropic"][1] > 0) == (row["minus_ww_entropic"][1] > 0) and (q["minus_ww_entropic"][2] < 0) == (row["minus_ww_entropic"][2] < 0))
        cells.append(f"{fmt(s)} ({agree}/{len(row['seeds'])} seeds)")
    print(f"| {NAME[t]} | " + " | ".join(cells) + " |")

print(f"\n### Wrong vol level (hedgers assume {R['config']['believed_vol']:.0%}, {round(R['config']['cross_cost'] * 1e4)} bp)\n")
print("| Model | True vol | WW | Neural band | NN told true vol | Saved vs WW [95% CI] |")
print("|---|---:|---:|---:|---:|---:|")
for r in R["wrong_vol"]:
    h = r["hedgers"]
    print(f"| {NAME[r['model']]} | {r['true_vol']:.0%} | {h['ww']['price']:.3f} | {h['nn']['price']:.3f} | {h['nn_informed']['price']:.3f} | {fmt(saved(r['nn_minus_ww_entropic']))} |")
