"""Export trained band networks as plain JSON weights for the browser.

Format: {tag: {"layers": [{"W": [[out x in]], "b": [out]}, ...], "use_rv": bool,
"shift": bool, "product": "call" | "spread"}}, ReLU between layers, identity at the
end. Tags follow dhlab.train.tag: "gbm", "rv-heston", "spread-merton", ...
The browser forward pass lives in site/js/engine.js; tests/test_js_parity.py
checks it against torch.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch

from .hedgers import BandNet
from .markets import MODELS
from .walkforward import load, net_path
from .train import MIXTURE, ROOT, TRAIN_MODELS, load_net, model_path, tag

SITE = ROOT / "site"
EXPORT_SEED = 0


# (variant, product, models) exported to the site; seed 0 of each
EXPORTS = [
    ("base", "call", TRAIN_MODELS),
    ("rv", "call", (*MODELS, MIXTURE)),
    ("robust", "call", MODELS),
    ("base", "spread", MODELS),
]


def net_to_dict(net: BandNet) -> dict:
    layers = [m for m in net.mlp.modules() if isinstance(m, torch.nn.Linear)]
    return {
        "layers": [
            {
                "W": [[round(v, 7) for v in row] for row in m.weight.detach().tolist()],
                "b": [round(v, 7) for v in m.bias.detach().tolist()],
            }
            for m in layers
        ],
        "use_rv": net.use_rv,
        "shift": net.shift,
        "product": net.product.name,
    }


def main() -> None:
    out = SITE / "data"
    out.mkdir(parents=True, exist_ok=True)
    nets = {}
    for variant, product, models in EXPORTS:
        for m in models:
            if model_path(m, EXPORT_SEED, variant, product).exists():
                nets[tag(m, variant, product)] = net_to_dict(load_net(m, EXPORT_SEED, variant, product))
    for kind, fold in (("wide", None), ("hist", "2010"), ("limit", "2010")):  # the walk-forward networks behind "Try it on your own prices"
        if net_path(kind, EXPORT_SEED, fold).exists():
            nets[f"{kind}-{fold}" if fold else kind] = net_to_dict(load(kind, EXPORT_SEED, fold))
    (out / "networks.json").write_text(json.dumps(nets, separators=(",", ":")))
    for name in ["results.json", "extensions.json", "distilled.json", "realdata.json", "walkforward.json", "diagnostics.json", "quotes.json", "limits.json", "advanced.json"]:
        res = ROOT / "results" / name
        if res.exists():
            shutil.copy(res, out / name)
        elif name == "realdata.json":
            # the real-data test needs a download; the site shows how to run it when absent
            (out / name).write_text(json.dumps({"available": False}))
    print(f"exported {len(nets)} networks to {out}")


if __name__ == "__main__":
    main()
