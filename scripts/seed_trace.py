"""Attribution for the original limited policies, using the original H.10 endpoint."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from dhlab.diagnostics import Capped
from dhlab.hedgers import rollout
from dhlab.limits import CURRENCIES
from dhlab.metrics import hedge_pl
from dhlab.realdata import windows
from dhlab.walkforward import VOL_WIDE, fold_of, h10, load, parse_h10, premium


def panel(folder):
    hashes = json.loads(Path("results/fx_audit.json").read_text())["hashes"]
    for code in CURRENCIES:
        d, p = parse_h10((Path(folder) / f"{code}.html").read_text("latin1")) if folder else h10(code)
        n = d.index("2026-11-04") + 31
        d, p = d[:n], p[:n]
        if hashlib.sha256(json.dumps([d, p.tolist()]).encode()).hexdigest() != hashes[code]:
            raise ValueError("H.10 series changed: " + code)
        s, q, st = windows(d, p)
        yield code, s, q.clamp(*VOL_WIDE), st, d[d.index(st[0]) :]


@torch.no_grad()
def run(folder):
    torch.set_num_threads(2)
    all_loss, records = [], []
    for code, s, q, st, d in panel(folder):
        units = torch.empty((3, *s.shape))
        for f in ("1990", "2010"):
            mask = torch.tensor([fold_of(t) == f for t in st])
            for i in range(3):
                units[i, mask] = rollout(Capped(load("limit", i, f)), s[mask], q[mask], 0.001)
        loss = torch.stack([-hedge_pl(s, u, 0.001) / premium(q) for u in units]).double()
        all_loss.append(loss)
        for j in loss[2].topk(5).indices.tolist():
            h = units[:, j, :-1].double()
            trade = torch.diff(h, prepend=torch.zeros(3, 1, dtype=h.dtype))
            fee = trade.abs() * 0.001 * s[j, :-1]
            gain = h * s[j].diff()
            gap = (fee - gain) / premium(q[j])
            excess = gap[2] - gap[:2].mean(0)
            assert abs(excess.sum() - (loss[2, j] - loss[:2, j].mean())) < 0.0001
            records.append(
                {
                    "code": code,
                    "start": st[j],
                    "end": d[j + 30],
                    "loss": loss[:, j].tolist(),
                    "quote": q[j].item(),
                    "premium": premium(q[j]).item(),
                    "largest_gap_day": d[j + int(excess.argmax()) + 1],
                    "trace": [
                        {
                            "day": d[j + k],
                            "next_day": d[j + k + 1],
                            "move": s[j].diff()[k].item(),
                            "held": h[:, k].tolist(),
                            "trade": trade[:, k].tolist(),
                            "fees": fee[:, k].tolist(),
                            "extra_loss": excess[k].item(),
                        }
                        for k in range(30)
                    ],
                }
            )
    L = torch.stack(all_loss, 1)
    worst = sorted(records, key=lambda r: -r["loss"][2])[:5]
    event = worst[0]["largest_gap_day"]
    keep = np.array([not (x < event <= d[i + 30]) for i, x in enumerate(st)])
    risk = lambda x: x.exp().mean((1, 2)).log().tolist()
    out = {
        "risk": risk(L),
        "event": event,
        "without_event": risk(L[:, :, keep]),
        "event_weight": (L[:, :, ~keep].exp().sum((1, 2)) / L.exp().sum((1, 2))).tolist(),
        "worst": worst,
    }
    Path("results/seed_trace.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)
