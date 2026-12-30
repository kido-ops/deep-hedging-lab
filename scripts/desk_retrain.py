"""Independent ensembles, common test paths and crossed bootstrap."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from desk_transfer import training_books

from dhlab.desk.inference import ROOT, draws, interval
from dhlab.desk.market import LEGS
from dhlab.desk.study import MODELS, dataset, evaluate, fit, linear, predictions, tail


def replicate(group):
    torch.set_num_threads(1)
    doc = json.loads((ROOT / "desk.json").read_text())
    p = np.array(doc["params"])
    nets = []
    for j in range(20):
        seed = 72000 + group * 20 + j
        nets.append(fit(p, seed, seed + 1000, training_books(seed + 1000)))
        print(group, j, flush=True)
    results = {}
    for i, m in enumerate(MODELS):
        for name, book in doc["books"].items():
            d = dataset(m, 4096, 81000 + i, p, legs=np.vstack([book, LEGS[-1]]))
            u = predictions(d, nets).mean(0)[:, :, None]
            results[m, name] = [
                evaluate(d, v, None, 40)[1] for v in (linear(d, 1, 0), u)
            ]
    return results


def summarize(rows, seed):
    losses = {"delta": rows[0][0], **{j: r[1] for j, r in enumerate(rows)}}
    boot = draws(losses, seed)
    gaps = np.array([tail(a) - tail(b) for a, b in rows])
    matrix = np.stack([boot["delta"] - boot[j] for j in range(len(rows))]).T
    ids = np.random.default_rng(83000).integers(len(rows), size=matrix.shape)
    joint = np.take_along_axis(matrix, ids, axis=1).mean(1)
    return {
        "gaps": gaps.tolist(),
        "sd": float(gaps.std(ddof=1)),
        "paths": interval(gaps.mean(), matrix.mean(1)),
        "joint": interval(gaps.mean(), joint),
    }


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        runs = list(pool.map(replicate, range(6)))
    out = {
        m: {
            name: summarize([run[m, name] for run in runs], 82000 + i)
            for market, name in runs[0]
            if market == m
        }
        for i, m in enumerate(MODELS)
    }
    (ROOT / "retrain.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
