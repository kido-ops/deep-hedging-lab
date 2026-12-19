"""Train one band network per market model over a continuum of (cost, vol)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .hedgers import COST_SCALE, BandNet, rollout
from .markets import MODELS, VOL_RANGE, Market
from .metrics import entropic, hedge_pl

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models"
MIXTURE = "mixture"  # trained on a random market model per condition
TRAIN_MODELS = (*MODELS, MIXTURE)


def sample_condition(gen: torch.Generator) -> tuple[float, float]:
    """Cost: 0 with prob 0.15, else uniform on (0, 30 bps]. Vol: uniform on VOL_RANGE."""
    u = torch.rand(3, generator=gen).tolist()
    cost = 0.0 if u[0] < 0.15 else u[1] * COST_SCALE
    vol = VOL_RANGE[0] + u[2] * (VOL_RANGE[1] - VOL_RANGE[0])
    return cost, vol


def train(
    model: str,
    seed: int = 0,
    steps: int = 1500,
    paths_per_condition: int = 1024,
    conditions_per_step: int = 8,
    lr: float = 2e-3,
    log_every: int = 100,
) -> tuple[BandNet, list[float]]:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(10_000 + seed)
    net = BandNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    history = []
    for step in range(steps):
        losses = []
        for _ in range(conditions_per_step):
            cost, vol = sample_condition(gen)
            # "mixture": domain randomisation over the three market models
            m = MODELS[int(torch.randint(len(MODELS), (1,), generator=gen))] if model == MIXTURE else model
            spot = Market(m, vol).simulate(paths_per_condition)
            unit = rollout(net, spot, vol, cost)
            losses.append(entropic(hedge_pl(spot, unit, cost)))
        loss = torch.stack(losses).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        history.append(loss.item())
        if log_every and step % log_every == 0:
            print(f"[{model} seed={seed}] step {step:5d} loss {loss.item():.4f}", flush=True)
    return net, history


def model_path(model: str, seed: int) -> Path:
    return MODEL_DIR / f"bandnet_{model}_seed{seed}.pt"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(TRAIN_MODELS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=1500)
    args = p.parse_args()
    MODEL_DIR.mkdir(exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    for model in args.models:
        for seed in args.seeds:
            t0 = time.time()
            net, hist = train(model, seed=seed, steps=args.steps)
            torch.save(net.state_dict(), model_path(model, seed))
            (MODEL_DIR / f"bandnet_{model}_seed{seed}.history.json").write_text(json.dumps(hist))
            print(f"saved {model_path(model, seed).name} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
