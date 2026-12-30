"""Independent book transfer diagnostics for the published desk."""

import json
from pathlib import Path

import numpy as np
import torch

from dhlab.desk.market import LEGS
from dhlab.desk.study import (
    MODELS,
    Joint,
    dataset,
    evaluate,
    fit,
    linear,
    paired,
    predictions,
)


def training_books(sample):
    rng = np.random.default_rng(sample)
    books = [np.array([[1, 100, 30, 0], LEGS[-1]])]
    for j in range(21):
        k = int(rng.choice([90, 95, 100, 105]))
        t = int(rng.choice([25, 40, 65, 85]))
        q = int(rng.choice([-90, -55, -25, 25, 55, 90]))
        side = int(rng.choice([-1, 1]))
        legs = [[side, k, t, q]]
        if j % 3 == 1:
            legs.append([side, k + 5, t, -q])
        if j % 3 == 2:
            legs.append([-side, k + 10, t, -q])
        books.append(np.array([*legs, LEGS[-1]]))
    return books


def main():
    torch.set_num_threads(1)
    dest = Path("site/data")
    source = json.loads((dest / "desk.json").read_text())
    p = np.array(source["params"])
    original = []
    for weights in source["weights"]:
        net = Joint()
        net.load_state_dict({k: torch.tensor(v) for k, v in weights.items()})
        original.append(net.eval())
    general = [fit(p, a, b, training_books(b)) for a, b in source["seeds"]]
    print("trained", flush=True)
    out = {
        "weights": [
            {k: v.tolist() for k, v in n.state_dict().items()} for n in general
        ],
        "seeds": source["seeds"],
        "markets": {},
    }
    for i, m in enumerate(MODELS):
        cfg = source["cases"][m + "-moneyness"]["40"]["params"]["Linear"]
        out["markets"][m] = {}
        for name, book in source["books"].items():
            legs = np.vstack([book, LEGS[-1]])
            rows = {}
            for sample, seed in [
                ("audit", 84000),
                ("fresh", 94000),
                ("inverse", 95000),
            ]:
                d = dataset(
                    m,
                    20000,
                    seed + i,
                    p,
                    legs=legs * [1, 1, 1, -1 if sample == "inverse" else 1],
                )
                target = -d["book"][:, :-1, 1:2]
                policies = {
                    "Joint net": predictions(d, original).mean(0)[:, :, None],
                    "Net delta": target.clip(-200, 200),
                    "Unhedged": np.zeros_like(target),
                    "Linear": linear(d, *cfg),
                }
                if sample != "audit":
                    policies["General"] = predictions(d, general).mean(0)[:, :, None]
                results = {k: evaluate(d, u, None, 40) for k, u in policies.items()}
                losses = {k: v[1] for k, v in results.items()}
                ci = paired(losses, seed + 100 + i)
                if sample == "audit":
                    for key, (stats, _) in results.items():
                        np.testing.assert_allclose(
                            stats["risk"],
                            source["transfer"][m][name]["test"][key]["risk"],
                            atol=0.0001,
                        )
                else:
                    ci["againstGeneral"] = paired(
                        {
                            "Joint net": losses["General"],
                            "Unhedged": losses["Unhedged"],
                            "Net delta": losses["Net delta"],
                        },
                        seed + 100 + i,
                    )
                rows[sample] = {
                    "risk": {k: v[0]["risk"] for k, v in results.items()},
                    "intervals": ci,
                    "cost": {k: v[0]["cost"] for k, v in results.items()},
                }
            out["markets"][m][name] = rows
            print(m, name, flush=True)
    (dest / "transfer_books.json").write_text(
        json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
