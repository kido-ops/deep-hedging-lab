"""Market models for the study, all simulated with pfhedge's generators.

Every model is parameterised by a single *vol level* ``vol`` (annualised total
volatility of log returns) so that GBM, Merton and Heston are comparable:

* GBM:    sigma = vol.
* Merton: fixed jump intensity / size distribution; the diffusive sigma is set
          so that total variance sigma_d^2 + lambda (m^2 + s^2) equals vol^2.
* Heston: v0 = theta = vol^2, with fixed kappa, xi (vol of vol) and rho.

Spot starts at S0 = 100, strike K = 100, maturity = 30 trading days (dt = 1/250).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from pfhedge.stochastic import generate_geometric_brownian, generate_heston, generate_merton_jump

S0 = 100.0
STRIKE = 100.0
N_STEPS = 30  # hedging dates t = 0..29, maturity at t = 30
DT = 1.0 / 250.0
MATURITY = N_STEPS * DT

# Merton jump parameters (per year): ~1 jump per 30-day option on average
JUMP_RATE = 8.0
JUMP_MEAN = -0.02
JUMP_STD = 0.04
JUMP_VAR = JUMP_RATE * (JUMP_MEAN**2 + JUMP_STD**2)  # 0.016

# Heston parameters
HESTON_KAPPA = 1.5
HESTON_XI = 0.5
HESTON_RHO = -0.7

MODELS = ("gbm", "merton", "heston")
VOL_RANGE = (0.15, 0.35)  # Merton requires vol^2 > JUMP_VAR


@dataclass(frozen=True)
class Market:
    model: str
    vol: float = 0.2

    def __post_init__(self) -> None:
        if self.model not in MODELS:
            raise ValueError(f"unknown model {self.model!r}")
        if self.model == "merton" and self.vol**2 <= JUMP_VAR:
            raise ValueError("Merton vol level must exceed jump variance")

    @property
    def merton_sigma(self) -> float:
        return math.sqrt(self.vol**2 - JUMP_VAR)

    def simulate(self, n_paths: int, generator_seed: int | None = None) -> torch.Tensor:
        """Returns spot paths of shape (n_paths, N_STEPS + 1)."""
        if generator_seed is not None:
            torch.manual_seed(generator_seed)
        n = N_STEPS + 1
        if self.model == "gbm":
            return generate_geometric_brownian(n_paths, n, init_state=(S0,), sigma=self.vol, dt=DT)
        if self.model == "merton":
            return generate_merton_jump(
                n_paths,
                n,
                init_state=(S0,),
                sigma=self.merton_sigma,
                jump_per_year=JUMP_RATE,
                jump_mean=JUMP_MEAN,
                jump_std=JUMP_STD,
                dt=DT,
            )
        spot, _ = generate_heston(
            n_paths,
            n,
            init_state=(S0, self.vol**2),
            kappa=HESTON_KAPPA,
            theta=self.vol**2,
            sigma=HESTON_XI,
            rho=HESTON_RHO,
            dt=DT,
        )
        return spot


def payoff(spot: torch.Tensor) -> torch.Tensor:
    """Payoff of the European call the hedger is short."""
    return (spot[:, -1] - STRIKE).clamp(min=0.0)
