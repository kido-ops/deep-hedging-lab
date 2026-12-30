"""Matched 2x2 book mix and exposure ramp experiment, separate test shocks."""

import json
from pathlib import Path

import numpy as np
import torch
from desk_transfer import training_books

from dhlab.desk.inference import contrast, draws, interval
from dhlab.desk.market import LEGS
from dhlab.desk.study import MODELS, dataset, evaluate, fit, predictions


def design(sample, varied):
    books = training_books(sample)
    return books if varied else [books[0]] + [LEGS] * (len(books) - 1)


def main():
    torch.set_num_threads(1)
    root = Path("site/data")
    source = json.loads((root / "desk.json").read_text())
    p = np.array(source["params"])
    out = {"seeds": source["seeds"], "markets": {}}
    models = {}
    for varied in (False, True):
        for broad in (False, True):
            key = ("Mixed" if varied else "Single") + (" broad" if broad else " narrow")
            models[key] = [
                fit(p, a, b, design(b, varied), broad=broad) for a, b in source["seeds"]
            ]
            print(key, flush=True)
    pairs = {
        "mixNarrow": ("Single narrow", "Mixed narrow"),
        "mixBroad": ("Single broad", "Mixed broad"),
        "rampSingle": ("Single narrow", "Single broad"),
        "rampMixed": ("Mixed narrow", "Mixed broad"),
    }
    effects = {"pairs": pairs, "markets": {}}
    aggregate = {k: [] for k in pairs}
    for i, m in enumerate(MODELS):
        effects["markets"][m] = {}
        rows = {}
        for name, book in source["books"].items():
            d = dataset(m, 20000, 96000 + i, p, legs=np.vstack([book, LEGS[-1]]))
            rows[name] = {}
            losses = {}
            for k, nets in models.items():
                u = predictions(d, nets).mean(0)[:, :, None]
                stats, losses[k] = evaluate(d, u, None, 40)
                rows[name][k] = {q: stats[q] for q in ("risk", "cost")}
            boot = draws(losses, 126000 + i)
            point = {k: v["risk"] for k, v in rows[name].items()}
            effects["markets"][m][name] = {
                k: contrast(point, boot, a, b) for k, (a, b) in pairs.items()
            }
            for k, (a, b) in pairs.items():
                aggregate[k].append(
                    np.r_[
                        effects["markets"][m][name][k][0], 100 * (1 - boot[b] / boot[a])
                    ]
                )
            print(m, name, flush=True)
        out["markets"][m] = rows
        print(m, flush=True)
    effects["summary"] = {}
    for k, mat in aggregate.items():
        arr = np.stack(mat)
        med = np.median(arr, axis=0)
        idx = int(np.argmin(arr[:, 0]))
        effects["summary"][k] = {
            "median": interval(med[0], med[1:]),
            "wins": int((arr[:, 0] > 0).sum()),
            "worst": float(arr[idx, 0]),
            "market": MODELS[idx // len(source["books"])],
            "book": list(source["books"])[idx % len(source["books"])],
        }
    (root / "effects.json").write_text(
        json.dumps(effects, indent=2, allow_nan=False) + "\n"
    )
    (root / "ablation.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
