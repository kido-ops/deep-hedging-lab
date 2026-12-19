"""Export trained band networks as plain JSON weights for the browser.

Format: {"model": ..., "layers": [{"W": [[out x in]], "b": [out]}, ...]}, ReLU
between layers, identity at the end. The browser forward pass lives in
site/js/engine.js; tests/test_export.py checks it against torch.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch

from .hedgers import BandNet
from .train import TRAIN_MODELS
from .train import ROOT, model_path

SITE = ROOT / "site"
EXPORT_SEED = 0


def net_to_dict(net: BandNet) -> dict:
    layers = [m for m in net.mlp.modules() if isinstance(m, torch.nn.Linear)]
    return {
        "layers": [
            {
                "W": [[round(v, 7) for v in row] for row in m.weight.detach().tolist()],
                "b": [round(v, 7) for v in m.bias.detach().tolist()],
            }
            for m in layers
        ]
    }


def main() -> None:
    out = SITE / "data"
    out.mkdir(parents=True, exist_ok=True)
    nets = {}
    for m in TRAIN_MODELS:
        net = BandNet()
        net.load_state_dict(torch.load(model_path(m, EXPORT_SEED), weights_only=True))
        nets[m] = net_to_dict(net)
    (out / "networks.json").write_text(json.dumps(nets, separators=(",", ":")))
    res = ROOT / "results" / "results.json"
    if res.exists():
        shutil.copy(res, out / "results.json")
    print(f"exported {len(nets)} networks to {out}")


if __name__ == "__main__":
    main()
