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

# Heston parameters: the S&P 500 estimates of Ait-Sahalia and Kimmel (2007, JFE 83(2),
# 413-452), fitted to index and VIX time series, i.e. physical-measure dynamics, which is
# what a hedging simulation needs. Their long-run variance (0.0457, ~21% vol) is replaced by
# v0 = theta = vol^2 so the vol level stays a free, comparable input across models.
HESTON_KAPPA = 5.07
HESTON_XI = 0.48
HESTON_RHO = -0.767

# Rough Bergomi (Bayer, Friz and Gatheral 2016), used only for evaluation: no network is
# trained on it. H and rho are close to their S&P 500 fit; xi0 = vol^2 keeps the vol level comparable.
RB_H = 0.1
RB_ETA = 1.9
RB_RHO = -0.9
RB_SUBSTEPS = 8  # variance simulated on a grid 8x finer than the hedging dates

MODELS = ("gbm", "merton", "heston")
EVAL_MODELS = (*MODELS, "rbergomi")

# Contract horizons for the horizon study: (rebalancing dates, dt). "30d" is the main study.
HORIZONS = {
    "30d": (N_STEPS, DT),        # 30 trading days, rebalanced daily
    "60d": (60, DT),             # 60 trading days, rebalanced daily
    "30d2x": (60, DT / 2),       # 30 trading days, rebalanced twice a day
}
VOL_RANGE = (0.15, 0.35)  # Merton requires vol^2 > JUMP_VAR


@dataclass(frozen=True)
class Market:
    model: str
    vol: float = 0.2
    n_steps: int = N_STEPS
    dt: float = DT
    jump_rate: float = JUMP_RATE  # Merton intensity per year (perturbed in adversarial training)
    xi: float = HESTON_XI  # Heston vol of vol (perturbed in adversarial training)

    def __post_init__(self) -> None:
        if self.model not in EVAL_MODELS:
            raise ValueError(f"unknown model {self.model!r}")
        if self.model == "merton" and self.vol**2 <= self.jump_var:
            raise ValueError("Merton vol level must exceed jump variance")

    @property
    def jump_var(self) -> float:
        return self.jump_rate * (JUMP_MEAN**2 + JUMP_STD**2)

    @property
    def merton_sigma(self) -> float:
        return math.sqrt(self.vol**2 - self.jump_var)

    def simulate(self, n_paths: int, generator_seed: int | None = None) -> torch.Tensor:
        """Returns spot paths of shape (n_paths, n_steps + 1)."""
        return self.simulate_with_var(n_paths, generator_seed)[0]

    def simulate_with_var(self, n_paths: int, generator_seed: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Spot paths and the instantaneous variance path (constant vol^2 except under Heston).
        Same random draws as ``simulate``: the spot paths are identical for a given seed."""
        if generator_seed is not None:
            torch.manual_seed(generator_seed)
        n, dt = self.n_steps + 1, self.dt
        flat = lambda s: (s, torch.full_like(s, self.vol**2))  # noqa: E731
        if self.model == "gbm":
            return flat(generate_geometric_brownian(n_paths, n, init_state=(S0,), sigma=self.vol, dt=dt))
        if self.model == "rbergomi":
            return rbergomi(n_paths, self.n_steps, dt, xi0=self.vol**2)
        if self.model == "merton":
            return flat(generate_merton_jump(
                n_paths,
                n,
                init_state=(S0,),
                sigma=self.merton_sigma,
                jump_per_year=self.jump_rate,
                jump_mean=JUMP_MEAN,
                jump_std=JUMP_STD,
                dt=dt,
            ))
        spot, var = generate_heston(
            n_paths,
            n,
            init_state=(S0, self.vol**2),
            kappa=HESTON_KAPPA,
            theta=self.vol**2,
            sigma=self.xi,
            rho=HESTON_RHO,
            dt=dt,
        )
        return spot, var


def rbergomi(
    n_paths: int, n_steps: int, dt: float, xi0: float, H: float = RB_H, eta: float = RB_ETA, rho: float = RB_RHO,
    substeps: int = RB_SUBSTEPS, chunk: int = 20_000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rough Bergomi spot and variance on the hedging dates, by the hybrid scheme with kappa = 1
    (Bennedsen, Lunde and Pakkanen 2017), as in the reference code of McCrickerd and Pakkanen (2018):

        V_t = xi0 exp(eta Y_t - eta^2 t^(2H) / 2),  Y_t = sqrt(2H) int_0^t (t - s)^(H - 1/2) dW_s,
        dS_t = S_t sqrt(V_t) (rho dW_t + sqrt(1 - rho^2) dW'_t).

    Spot is stepped on the fine grid and sampled every ``substeps``; the forward variance curve is flat."""
    a = H - 0.5
    m = n_steps * substeps
    h = dt / substeps
    # joint covariance of (dW_i, int_{t_i}^{t_i+1} (t_i+1 - s)^a dW_s) on one fine step
    cov = torch.tensor([[h, h ** (a + 1) / (a + 1)], [h ** (a + 1) / (a + 1), h ** (2 * a + 1) / (2 * a + 1)]], dtype=torch.float64)
    chol = torch.linalg.cholesky(cov).float()
    k = torch.arange(2, m + 1, dtype=torch.float64)
    b = ((k ** (a + 1) - (k - 1) ** (a + 1)) / (a + 1)) ** (1 / a)  # optimal evaluation points
    gamma = torch.cat([torch.zeros(2, dtype=torch.float64), (b * h) ** a]).float()  # kernel weights for lags >= 2
    t_fine = torch.arange(m + 1, dtype=torch.float64).float() * h
    spots, vars_ = [], []
    for start in range(0, n_paths, chunk):
        n = min(chunk, n_paths - start)
        z = torch.randn(n, m, 2) @ chol.T
        dw1, y1 = z[..., 0], z[..., 1]
        # Y at fine date i: the exact integral over the last step (y1[i - 1]) plus the Riemann part
        # sum_{k >= 2} gamma[k] dW_{i - k}, by FFT convolution
        L = 2 * m + 2
        conv = torch.fft.irfft(torch.fft.rfft(dw1, L) * torch.fft.rfft(gamma, L), L)[:, : m + 1]
        y = conv.clone()
        y[:, 1:] += y1
        y = math.sqrt(2 * H) * y
        v = xi0 * torch.exp(eta * y - 0.5 * eta**2 * t_fine ** (2 * a + 1))
        dw2 = torch.randn(n, m) * math.sqrt(h)
        db = rho * dw1 + math.sqrt(1 - rho**2) * dw2
        logs = torch.cumsum(v[:, :-1].sqrt() * db - 0.5 * v[:, :-1] * h, dim=1)
        s = S0 * torch.cat([torch.zeros(n, 1), logs], dim=1).exp()
        spots.append(s[:, ::substeps])
        vars_.append(v[:, ::substeps])
    return torch.cat(spots), torch.cat(vars_)


def var_swap_value(var: torch.Tensor, dt: float, kappa: float = HESTON_KAPPA, theta: float | torch.Tensor | None = None) -> torch.Tensor:
    """Buehler et al. (2019, section 5) variance swap under Heston, marked at each date:
    S2_t = int_0^t v_s ds + L(t, v_t),  L(t, v) = (v - theta)(1 - e^{-kappa tau}) / kappa + theta tau,
    with the accrued part by the trapezoid rule on the simulation grid. ``var`` is (N, n + 1)."""
    n = var.size(1) - 1
    theta = var[:, :1] if theta is None else theta  # v0 = theta in this study
    tau = (n - torch.arange(n + 1, dtype=var.dtype)) * dt
    accrued = torch.cat([torch.zeros_like(var[:, :1]), torch.cumsum(0.5 * (var[:, 1:] + var[:, :-1]) * dt, dim=1)], dim=1)
    return accrued + (var - theta) * (1 - torch.exp(-kappa * tau)) / kappa + theta * tau


@dataclass(frozen=True)
class Product:
    """A portfolio of European calls the dealer is short: sum_k weight_k (S_T - K_k)^+.

    ``call`` is the at-the-money call of the main study. ``spread`` is the 100/105
    bull call spread (short the 100 call, long the 105 call from the dealer's side),
    whose gamma changes sign between the strikes: the standard Whalley-Wilmott and
    Leland formulas are derived for a single convex payoff and only approximate it.
    """

    name: str
    legs: tuple[tuple[float, float], ...]  # (strike, weight)

    def payoff(self, spot: torch.Tensor) -> torch.Tensor:
        st = spot[:, -1]
        return sum(w * (st - k).clamp(min=0.0) for k, w in self.legs)


CALL = Product("call", ((STRIKE, 1.0),))
SPREAD = Product("spread", ((STRIKE, 1.0), (105.0, -1.0)))
# A near-digital: ten 99.5/100.5 call spreads, i.e. a cash-or-nothing option paying $10 above 100
# smoothed over one dollar. Its gamma near the strike explodes as expiry approaches.
DIGITAL = Product("digital", ((99.5, 10.0), (100.5, -10.0)))
LONG = Product("long", ((STRIKE, -1.0),))  # the other side of the trade: the dealer owns the call
PRODUCTS = {p.name: p for p in (CALL, SPREAD, DIGITAL, LONG)}


def payoff(spot: torch.Tensor, product: Product = CALL) -> torch.Tensor:
    """Payoff of the claim the hedger is short (the ATM call by default)."""
    return product.payoff(spot)
