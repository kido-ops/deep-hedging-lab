"""Print the study's headline tables as Markdown (used for the README)."""
import json
from pathlib import Path

R = json.loads((Path(__file__).resolve().parents[1] / "results" / "results.json").read_text())
NAME = {"gbm": "GBM", "merton": "Merton", "heston": "Heston", "mixture": "Mixture"}
HEDGERS = ["delta", "leland", "ww", "ww_tuned", "nn", "nn_mix"]


def saved(d):  # baseline price - NN price, positive = network better
    return -d[0], -d[2], -d[1]


def fmt(t, n=3):
    v, lo, hi = t
    return f"{v:+.{n}f} [{lo:+.{n}f}, {hi:+.{n}f}]"


def sig(q):
    return 1 if q[1] > 0 else (-1 if q[2] < 0 else 0)


print("### In-model: indifference price (lower is better), vol 20%\n")
print("| Model | Cost (bp) | BS delta | Leland | WW | WW tuned (k) | Neural band | NN mixture | NN seeds | NN saved vs WW | NN saved vs tuned WW |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for r in R["in_model"]:
    h = r["hedgers"]
    best = min(HEDGERS, key=lambda k: h[k]["price"])
    p = {k: (f"**{h[k]['price']:.3f}**" if k == best else f"{h[k]['price']:.3f}") for k in HEDGERS}
    print(
        f"| {NAME[r['model']]} | {round(r['cost'] * 1e4)} | {p['delta']} | {p['leland']} | {p['ww']} | {p['ww_tuned']} ({r['ww_scale']}) | "
        f"{p['nn']} | {p['nn_mix']} | {' / '.join(f'{x:.3f}' for x in r['nn_seed_prices'])} | "
        f"{fmt(saved(r['diff']['nn_minus_ww_entropic']))} | {fmt(saved(r['diff']['nn_minus_ww_tuned_entropic']))} |"
    )

evals = ["gbm", "heston", "merton"]
trains = ["gbm", "heston", "merton", "mixture"]
cx = {(c["train"], c["eval"]): c for c in R["cross"]}
print(f"\n### Cross-model misspecification ({round(R['config']['cross_cost'] * 1e4)} bp): price saved vs WW (seeds agreeing), worst-case regret\n")
print("| trained \\ tested | " + " | ".join(NAME[m] for m in evals) + " | Worst regret vs specialist |")
print("|---|" + "---:|" * (len(evals) + 1))
for t in trains:
    cells = []
    for e in evals:
        row = cx[(t, e)]
        agree = sum(1 for q in row["seeds"] if sig(q["minus_ww_entropic"]) == sig(row["minus_ww_entropic"]))
        cells.append(f"{fmt(saved(row['minus_ww_entropic']))} ({agree}/{len(row['seeds'])})")
    regret = max(cx[(t, e)]["nn"]["price"] - cx[(t, e)]["oracle_price"] for e in evals)
    print(f"| {NAME[t]} | " + " | ".join(cells) + f" | {regret:.3f} |")

print(f"\n### Wrong vol level (hedgers assume {R['config']['believed_vol']:.0%}, {round(R['config']['cross_cost'] * 1e4)} bp)\n")
print("| Model | True vol | Leland | WW | WW tuned | Neural band | NN mixture | NN told true vol | NN saved vs WW |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for r in R["wrong_vol"]:
    h = r["hedgers"]
    print(
        f"| {NAME[r['model']]} | {r['true_vol']:.0%} | {h['leland']['price']:.3f} | {h['ww']['price']:.3f} | {h['ww_tuned']['price']:.3f} | "
        f"{h['nn']['price']:.3f} | {h['nn_mix']['price']:.3f} | {h['nn_informed']['price']:.3f} | {fmt(saved(r['nn_minus_ww_entropic']))} |"
    )
