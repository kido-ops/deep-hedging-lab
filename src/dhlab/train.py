"""Train band networks over a continuum of (cost, vol).

One network per (variant, product, market model, seed):

* variant ``base``   - the original no-transaction band network, told the true vol.
* variant ``robust`` - trained with a noisy vol quote (lognormal error, sd 25%) and a
                       movable band centre, but no view of the path's history.
* variant ``rv``     - same noisy quote and movable centre, plus the path's EWMA
                       realised vol as a fifth input. ``robust`` vs ``rv`` isolates
                       the value of that one piece of information.
* variant ``dh``     - the plain deep hedger (no band): the architecture ablation.
* variants ``a0.5``, ``a2``, ``a5`` - the base network trained for another entropic
                       risk aversion; ``cvar`` - trained to minimise CVaR 95 instead.
* product ``spread`` - the base network for the 100/105 call spread.
* product ``digital`` - the base network for the near-digital (ten 99.5/100.5 call spreads).
* variants ``fx`` and ``fx2`` - trained under fixed + quadratic-impact costs: ``fx`` is the
                       usual band network, ``fx2`` the two-band network (TwoBandNet).
* variant ``vs``     - Heston only: stock plus variance swap, two bands (BandNet2).
* variant ``gru``    - a band network with a GRU memory of the path (GRUBand); with ``rbergomi``
                       as the training market, alongside ``base`` and ``rv`` networks trained there.
* variant ``sv``     - Heston only: the +RV network fed the true instantaneous variance instead
                       of an EWMA estimate (what the exact Heston optimum sees).
* products ``asian`` and ``uoc`` (dhlab.pathdep) - path-dependent claims, with variants ``told``
                       (band around the analytic delta, told the path state), ``state`` (told too, but
                       with a movable centre), ``markov`` (no path
                       state, movable centre) and ``gru`` (no path state, a GRU memory of the path).
* ``--steps`` other than 2000 - the training-budget study; the file tag gets a ``b<steps>-`` prefix.
* variant ``adv``    - adversarial training: each condition draws four perturbed markets
                       (model, jump rate, vol of vol, true vol vs quote) and the loss is the
                       worst of the four, instead of their average as in the mixture.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .hedgers import COST_SCALE, VS_COST_MULT, BandNet, BandNet2, DeepHedgeNet, GRUBand, TwoBandNet, rollout, rollout2
from .markets import HESTON_KAPPA, HESTON_XI, HORIZONS, JUMP_RATE, MODELS, PRODUCTS, VOL_RANGE, Market, var_swap_value
from .pathdep import PATH_PRODUCTS, PathProduct, make_path_net, rollout_path
from .metrics import FIXED_COST, IMPACT, cvar, entropic, general_pl, hedge_pl, two_instrument_pl

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models"
ALL_PRODUCTS = {**PRODUCTS, **PATH_PRODUCTS}
MIXTURE = "mixture"  # trained on a random market model per condition
TRAIN_MODELS = (*MODELS, MIXTURE)
OBJECTIVES = {"base": ("entropic", 1.0), "a0.5": ("entropic", 0.5), "a2": ("entropic", 2.0), "a5": ("entropic", 5.0), "cvar": ("cvar", None)}
VARIANTS = ("base", "robust", "rv", "dh", "a0.5", "a2", "a5", "cvar", "fx", "fx2", "vs", "adv", "gru", "sv", "told", "state", "markov")
DEFAULT_STEPS = 2000  # networks trained with another budget get a "b<steps>-" tag (training-budget study)
FX_SMOOTH = 0.01  # training surrogate for the fixed-cost indicator (shares)
ADV_CANDIDATES = 4
QUOTE_NOISE = 0.25  # sd of log(quoted vol / true vol) for the robust and rv variants
QUOTE_CLIP = (0.08, 0.6)


def make_net(variant: str = "base", product: str = "call"):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    if product in PATH_PRODUCTS:  # Asian / barrier: told the path state, Markov, or GRU
        return make_path_net(variant, product)
    if variant == "sv":  # sees the true Heston variance through the +RV input
        net = BandNet(use_rv=True, shift=True, product=PRODUCTS[product])
        net.uses_true_var = True
        return net
    if variant == "dh":
        return DeepHedgeNet(product=PRODUCTS[product])
    if variant == "gru":
        return GRUBand(product=PRODUCTS[product])
    if variant == "fx2":
        return TwoBandNet(product=PRODUCTS[product])
    if variant == "vs":
        return BandNet2(HESTON_KAPPA, product=PRODUCTS[product])
    return BandNet(use_rv=variant == "rv", shift=variant in ("robust", "rv"), product=PRODUCTS[product])


def objective(variant: str, pl: torch.Tensor) -> torch.Tensor:
    kind, a = OBJECTIVES.get(variant, ("entropic", 1.0))
    return cvar(pl) if kind == "cvar" else entropic(pl, a=a)


def noisy_quote(true_vol: float, n: int, gen: torch.Generator) -> torch.Tensor:
    """One quoted vol per path: the true vol times a lognormal error."""
    z = torch.randn(n, generator=gen)
    return (true_vol * (QUOTE_NOISE * z).exp()).clamp(*QUOTE_CLIP)


def sample_condition(gen: torch.Generator) -> tuple[float, float]:
    """Cost: 0 with prob 0.15, else uniform on (0, 30 bps]. Vol: uniform on VOL_RANGE."""
    u = torch.rand(3, generator=gen).tolist()
    cost = 0.0 if u[0] < 0.15 else u[1] * COST_SCALE
    vol = VOL_RANGE[0] + u[2] * (VOL_RANGE[1] - VOL_RANGE[0])
    return cost, vol


def adversarial_market(m_vol: float, gen: torch.Generator, n_steps: int, dt: float) -> tuple[Market, float]:
    """One perturbed market around the nominal: any of the three models, jump rate and vol of vol
    scaled by up to 2x either way, true vol off the quote by a lognormal error (sd 20%)."""
    u = torch.rand(4, generator=gen).tolist()
    m = MODELS[int(u[0] * len(MODELS)) % len(MODELS)]
    true_vol = float(min(max(m_vol * torch.exp(0.2 * torch.randn(1, generator=gen)).item(), VOL_RANGE[0]), VOL_RANGE[1]))
    rate = JUMP_RATE * 2 ** (2 * u[1] - 1)
    if m == "merton":  # keep the diffusive part positive
        rate = min(rate, 0.9 * true_vol**2 / Market("merton", true_vol).jump_var * JUMP_RATE)
    return Market(m, true_vol, n_steps, dt, jump_rate=rate, xi=HESTON_XI * 2 ** (2 * u[2] - 1)), m_vol


def train_step_loss(net, model, variant, prod, gen, n, conditions, n_steps, dt):
    """Loss of one training step (mean over ``conditions`` sampled (cost, vol) conditions)."""
    if variant == "vs":
        losses = []
        for _ in range(conditions):
            cost, vol = sample_condition(gen)
            spot, var = Market("heston", vol, n_steps, dt).simulate_with_var(n)
            us, uv = rollout2(net, spot, var, cost, HESTON_KAPPA, dt=dt)
            losses.append(entropic(two_instrument_pl(spot, us, var_swap_value(var, dt), uv, cost, VS_COST_MULT, prod)))
        return torch.stack(losses).mean()
    if variant == "adv":
        losses = []
        for _ in range(conditions // 2):
            cost, vol = sample_condition(gen)
            cand = []
            for _ in range(ADV_CANDIDATES):
                mk, quote = adversarial_market(vol, gen, n_steps, dt)
                spot = mk.simulate(n // 2)
                cand.append(entropic(hedge_pl(spot, rollout(net, spot, quote, cost, dt=dt), cost, prod)))
            losses.append(torch.stack(cand).max())  # the worst of the candidate markets
        return torch.stack(losses).mean()
    if isinstance(prod, PathProduct):
        spots, vols, costs = [], [], []
        for _ in range(conditions):
            cost, vol = sample_condition(gen)
            spots.append(Market(model, vol, n_steps, dt).simulate(n))
            vols.append(vol)
            costs.append(cost)
        spot = torch.cat(spots)
        unit = rollout_path(net, spot, torch.tensor(vols).repeat_interleave(n), torch.tensor(costs).repeat_interleave(n), prod, dt=dt)
        return torch.stack([entropic(hedge_pl(spot[i * n:(i + 1) * n], unit[i * n:(i + 1) * n], c, prod)) for i, c in enumerate(costs)]).mean()
    spots, quotes, costs, vars_ = [], [], [], []
    for _ in range(conditions):
        cost, vol = sample_condition(gen)
        # "mixture": domain randomisation over the three market models
        m = MODELS[int(torch.randint(len(MODELS), (1,), generator=gen))] if model == MIXTURE else model
        sp, va = Market(m, vol, n_steps, dt).simulate_with_var(n)
        spots.append(sp)
        vars_.append(va)
        quotes.append(noisy_quote(vol, n, gen) if variant in ("robust", "rv") else torch.full((n,), vol))
        costs.append(cost)
    # one batched rollout over all conditions (identical maths to one rollout per condition)
    spot = torch.cat(spots)
    unit = rollout(net, spot, torch.cat(quotes), torch.tensor(costs).repeat_interleave(n), dt=dt,
                   var=torch.cat(vars_) if getattr(net, "uses_true_var", False) else None)
    if variant in ("fx", "fx2"):
        pls = [general_pl(spot[i * n:(i + 1) * n], unit[i * n:(i + 1) * n], c, prod, FIXED_COST, IMPACT, FX_SMOOTH) for i, c in enumerate(costs)]
    else:
        pls = [hedge_pl(spot[i * n:(i + 1) * n], unit[i * n:(i + 1) * n], c, prod) for i, c in enumerate(costs)]
    return torch.stack([objective(variant, x) for x in pls]).mean()


def train(
    model: str,
    seed: int = 0,
    variant: str = "base",
    product: str = "call",
    steps: int = 2000,
    horizon: str = "30d",
    paths_per_condition: int = 1024,
    conditions_per_step: int = 8,
    lr: float = 2e-3,
    log_every: int = 100,
) -> tuple[torch.nn.Module, list[float]]:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(10_000 + seed)
    net = make_net(variant, product)
    prod = ALL_PRODUCTS[product]
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    history = []
    n = paths_per_condition
    n_steps, dt = HORIZONS[horizon]
    for step in range(steps):
        loss = train_step_loss(net, model, variant, prod, gen, n, conditions_per_step, n_steps, dt)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        history.append(loss.item())
        if log_every and step % log_every == 0:
            print(f"[{tag(model, variant, product, steps=steps)} seed={seed}] step {step:5d} loss {loss.item():.4f}", flush=True)
    return net, history


def tag(model: str, variant: str = "base", product: str = "call", horizon: str = "30d", steps: int = DEFAULT_STEPS) -> str:
    """File tag, e.g. ``heston``, ``rv-heston``, ``spread-gbm``, ``60d-gbm``, ``b8000-gru-rbergomi``
    (base 30-day call nets trained for the default budget keep the plain name)."""
    t = model if product == "call" else f"{product}-{model}"
    t = t if horizon == "30d" else f"{horizon}-{t}"
    t = t if variant == "base" else f"{variant}-{t}"
    return t if steps == DEFAULT_STEPS else f"b{steps}-{t}"


def model_path(model: str, seed: int, variant: str = "base", product: str = "call", horizon: str = "30d", steps: int = DEFAULT_STEPS) -> Path:
    return MODEL_DIR / f"bandnet_{tag(model, variant, product, horizon, steps)}_seed{seed}.pt"


def load_net(model: str, seed: int, variant: str = "base", product: str = "call", horizon: str = "30d", steps: int = DEFAULT_STEPS):
    net = make_net(variant, product)
    net.load_state_dict(torch.load(model_path(model, seed, variant, product, horizon, steps), weights_only=True))
    return net.eval()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(TRAIN_MODELS), help="also accepts rbergomi")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--variant", choices=VARIANTS, default="base")
    p.add_argument("--product", choices=list(ALL_PRODUCTS), default="call")
    p.add_argument("--horizon", choices=list(HORIZONS), default="30d")
    p.add_argument("--threads", type=int, default=0, help="torch threads (0 = torch default)")
    args = p.parse_args()
    MODEL_DIR.mkdir(exist_ok=True)
    if args.threads:
        torch.set_num_threads(args.threads)
    for model in args.models:
        for seed in args.seeds:
            t0 = time.time()
            net, hist = train(model, seed=seed, steps=args.steps, variant=args.variant, product=args.product, horizon=args.horizon)
            path = model_path(model, seed, args.variant, args.product, args.horizon, args.steps)
            torch.save(net.state_dict(), path)
            path.with_suffix(".history.json").write_text(json.dumps(hist))
            print(f"saved {path.name} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
