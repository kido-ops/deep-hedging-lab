"""Run from root with PYTHONPATH=src. One process per seed."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from dhlab.diagnostics import Capped
from dhlab.hedgers import rollout
from dhlab.metrics import cvar, hedge_pl
from dhlab.realdata import french, windows
from dhlab.walkforward import MAIN_COST, VOL_WIDE, make_net, past, premium, sim_batch

SEEDS = range(100, 120)
OUT = Path("models/cvar")


def data():
    dates, levels = french()
    n = next(i for i, d in enumerate(dates) if d >= "2010")
    return dates[:n], levels[:n]


def fit(net, batch, seed, steps, lr):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 10000)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    h = Capped(net)
    history = []
    for i in range(steps):
        s, q = batch(512, g)
        u = rollout(h, s, q, MAIN_COST)
        loss = cvar(hedge_pl(s, u, MAIN_COST) / premium(q))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if i % 50 == 0 or i == steps - 1:
            history.append([i + 1, float(loss.detach())])
    return history


def train(seed, source):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = make_net()
    history = {"wide": fit(net, sim_batch, seed, 600, 0.002)}
    OUT.mkdir(exist_ok=True)
    torch.save(net.state_dict(), OUT / f"wide_{seed}.pt")
    dates, level = source
    history["source_hash"] = hashlib.sha256(json.dumps([dates, level.tolist()]).encode()).hexdigest()
    s, q, st = windows(dates, level)
    for fold in ("1990", "2010"):
        m = past(dates, st, fold)
        sp, qu = s[m], q[m].clamp(*VOL_WIDE)

        def batch(n, g, sp=sp, qu=qu):
            idx = torch.randint(len(sp), (n,), generator=g)
            return sp[idx], qu[idx]

        tuned = make_net()
        tuned.load_state_dict(net.state_dict())
        history[fold] = fit(tuned, batch, seed + int(fold), 250, 0.0005)
        torch.save(tuned.state_dict(), OUT / f"{fold}_{seed}.pt")
    (OUT / f"{seed}.json").write_text(json.dumps(history, indent=1) + "\n")
    print(seed, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--cache", type=Path, help="Temporary local French data, never commit")
    args = parser.parse_args()
    train(args.seed, torch.load(args.cache, weights_only=True) if args.cache else data())
