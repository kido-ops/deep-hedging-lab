"""Synthetic quote calibration and portfolio marks for the desk experiment."""

import numpy as np

from . import _native

# side, strike, trading days, signed option units. Last row is a tradable hedge.
LEGS = np.array(
    [
        [1, 100, 30, -100],
        [1, 105, 30, 50],
        [-1, 95, 60, -80],
        [-1, 90, 90, 30],
        [1, 100, 60, 0.0],
    ]
)
TENORS = np.array([10, 20, 30, 45, 60, 90, 120])
STRIKES = np.arange(75.0, 126.0, 5.0)
DAYS = 10


def shocks(n, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, DAYS, 4))
    z[:, :, 2] = rng.poisson(8 / 250, size=(n, DAYS))
    return z


def svi(x, p):
    a, b, rho, center, width = p
    d = x - center
    return a + b * (rho * d + np.sqrt(d**2 + width**2))


def calibrate():
    """Fit raw SVI to synthetic total variance by profiled least squares."""
    x = np.log(STRIKES / 100)
    t = TENORS[:, None] / 250
    iv = 0.194 + 0.022 * t - 0.17 * x + 0.35 * x**2 + 0.0003 * np.sin(30 * x + 5 * t)
    target = (iv**2 * t).T
    best = np.full(len(TENORS), np.inf)
    params = np.zeros((len(TENORS), 5))
    for m in np.linspace(-0.16, 0.16, 33):
        for w in np.linspace(0.02, 0.44, 43):
            d = x - m
            design = np.stack([np.ones_like(d), d, np.hypot(d, w)], axis=1)
            coef = np.linalg.lstsq(design, target, rcond=None)[0]
            a, c, b = coef
            err = ((target - design @ coef) ** 2).sum(0)
            ok = (b > abs(c)) & (b + abs(c) < 2) & (err < best)
            ok &= a + w * np.sqrt(np.maximum(b * b - c * c, 0)) > 0
            best[ok] = err[ok]
            params[ok] = np.stack(
                [
                    a[ok],
                    b[ok],
                    c[ok] / b[ok],
                    np.full(ok.sum(), m),
                    np.full(ok.sum(), w),
                ],
                1,
            )
    if not np.isfinite(best).all():
        raise ValueError("no admissible SVI slice")
    fitted = np.sqrt(np.stack([svi(x, p) for p in params]) / t)
    return params, iv, fitted


def variance(x, days, params):
    if not TENORS[0] <= days <= TENORS[-1]:
        raise ValueError("tenor outside calibrated range")
    i = min(len(TENORS) - 2, np.searchsorted(TENORS, days, side="right") - 1)
    alpha = (days - TENORS[i]) / (TENORS[i + 1] - TENORS[i])
    return (1 - alpha) * svi(x, params[i]) + alpha * svi(x, params[i + 1])


def bs(s, k, t, iv, side):
    x = np.stack(np.broadcast_arrays(s, k, t, iv, side), axis=-1)
    return _native.greeks(x.reshape(-1, 5)).reshape(*x.shape[:-1], 4)


def diagnostics(params):
    k = np.arange(65.0, 136.0)
    d = np.arange(10, 121)
    w = np.stack([variance(np.log(k / 100), day, params) for day in d])
    t = d[:, None] / 250
    calls = bs(100, k, t, np.sqrt(w / t), 1)[..., 0]
    slopes = np.diff(calls, axis=1)
    return {
        "calendar": int((np.diff(w, axis=0) < -1e-10).sum()),
        "vertical": int(((slopes > 1e-10) | (slopes < -1 - 1e-10)).sum()),
        "butterfly": int((np.diff(slopes, axis=1) < -1e-10).sum()),
    }


def mark(paths, params, sticky="moneyness", legs=LEGS, *, pricing=bs):
    """Return price and frozen-IV Greeks for each leg, including the hedge call."""
    if sticky not in ("strike", "moneyness"):
        raise ValueError(sticky)
    out = np.empty((*paths.shape[:2], len(legs), 4))
    for j in range(paths.shape[1]):
        s, vol = paths[:, j, :].T
        for i, (side, k, expiry, _) in enumerate(legs):
            d = expiry - j
            x = np.log(k / (s if sticky == "moneyness" else 100.0))
            iv = np.sqrt(variance(x, d, params) * 250 / d) * np.clip(
                1 + (vol - 0.2) * np.exp(-3 * d / 250) / 0.2, 0.5, 2.0
            )
            out[:, j, i] = pricing(s, k, d / 250, iv, side)
    return out


def numpy_paths(z, model):
    """Independent vectorized reference using identical innovations."""
    out = np.empty((len(z), z.shape[1] + 1, 2))
    out[:, 0] = [100, 0.2]
    v = np.full(len(z), 0.024 if model == "Merton" else 0.04)
    for j in range(z.shape[1]):
        x, y, m, u = z[:, j].T
        a = np.maximum(v, 0)
        w = np.sqrt(a / 250)
        r = w * x - 0.5 * a / 250
        if model == "Merton":
            r += -0.02 * m + 0.04 * np.sqrt(m) * u - 8 * np.expm1(-0.0192) / 250
        if model == "Heston":
            v += 4 * (0.04 - a) / 250 + 0.45 * w * (-0.7 * x + np.sqrt(0.51) * y)
        out[:, j + 1, 0] = out[:, j, 0] * np.exp(r)
        out[:, j + 1, 1] = np.sqrt(np.maximum(0, v)) if model == "Heston" else 0.2
    return out
