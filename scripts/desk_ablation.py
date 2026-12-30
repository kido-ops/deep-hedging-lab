"""Matched 2x2 book mix and exposure ramp experiment, separate test shocks."""

import json
from pathlib import Path

import numpy as np
import torch
from desk_transfer import training_books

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
    for i, m in enumerate(MODELS):
        rows = {}
        for name, book in source["books"].items():
            d = dataset(m, 20000, 96000 + i, p, legs=np.vstack([book, LEGS[-1]]))
            rows[name] = {}
            for k, nets in models.items():
                u = predictions(d, nets).mean(0)[:, :, None]
                stats, _ = evaluate(d, u, None, 40)
                rows[name][k] = {q: stats[q] for q in ("risk", "cost")}
        out["markets"][m] = rows
        print(m, flush=True)
    (root / "ablation.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
