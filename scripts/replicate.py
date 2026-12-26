"""Independent replication of wide training only, without historical tuning."""

import sys

import torch
from cvar_train import OUT, fit, make_net, sim_batch

if __name__ == "__main__":
    torch.set_num_threads(1)
    for seed in map(int, sys.argv[1:]):
        torch.manual_seed(seed)
        model = make_net()
        fit(model, sim_batch, seed, 600, 0.002)
        torch.save(model.state_dict(), OUT / f"wide_{seed}.pt")
        print(seed, flush=True)
