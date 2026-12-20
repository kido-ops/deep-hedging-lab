"""Symbolic regression of the network's band: let the search choose the formula's form.

The two-line rule (dhlab.distill) fixes the form log(edge) = c0 + c1 log W + c2 z and only
fits its numbers. Here genetic programming (gplearn; Koza 1992, as in Schmidt and Lipson 2009)
searches over formulas built from + - * / sqrt log and constants, on the same visited states
and the same targets (the log band distances of the seed-averaged network), with a
parsimony penalty that keeps them short. Inputs:

    W   log of the textbook Whalley-Wilmott half-width
    z   standardised moneyness log(S/K) / (vol sqrt(tau))
    T   sqrt(tau / maturity)
    V   vol / 20%
    C   log(cost / 10 bp)

The discovered program becomes a hedger (SymbolicBand, evaluated in torch). Like the
two-line rule it is then refined: its constants are tuned on the hedging objective over the
training distribution, keeping its form. Writes results/symbolic.json.
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch
from pfhedge.nn.functional import clamp, ww_width
from torch import Tensor

from .distill import visited_states
from .hedgers import RULE_EXP_MAX, Hedger, product_delta, product_gamma, rollout
from .markets import CALL, MATURITY, MODELS, STRIKE, Market
from .metrics import entropic, hedge_pl
from .train import MIXTURE, ROOT, load_net, sample_condition

OUT = ROOT / "results" / "symbolic.json"
NAMES = ["W", "z", "T", "V", "C"]
ARITY = {"add": 2, "sub": 2, "mul": 2, "div": 2, "sqrt": 1, "log": 1, "neg": 1}


def features(lm: Tensor, tau: Tensor, vol: Tensor, cost: Tensor) -> Tensor:
    w = ww_width(product_gamma(CALL, lm, tau, vol), STRIKE * lm.exp(), cost).clamp(min=1e-12)
    return torch.stack([w.log(), lm / (vol * tau.sqrt()), (tau / MATURITY).sqrt(), vol / 0.2,
                        (cost.clamp(min=1e-6) / 1e-3).log()], -1)


# gplearn's protected operators, in torch
OPS = {
    "add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b,
    "div": lambda a, b: torch.where(b.abs() > 1e-3, a / torch.where(b.abs() > 1e-3, b, torch.ones_like(b)), torch.ones_like(a)),
    "sqrt": lambda a: a.abs().clamp(min=1e-12).sqrt(), "neg": lambda a: -a,  # clamp: finite gradient at 0
    "log": lambda a: torch.where(a.abs() > 1e-3, a.abs().clamp(min=1e-3).log(), torch.zeros_like(a)),
}


def to_tokens(program) -> list:
    """gplearn program (prefix list of functions, feature indices and floats) -> JSON tokens."""
    out = []
    for node in program:
        if hasattr(node, "arity"):
            out.append({"f": node.name})
        elif isinstance(node, (int, np.integer)):
            out.append({"x": int(node)})
        else:
            out.append({"c": float(node)})
    return out


def evaluate(tokens: list, X: Tensor, consts: Tensor | None = None) -> Tensor:
    """Evaluate prefix ``tokens`` on features X (N, 5); ``consts`` overrides the constants in order."""
    it, ci = iter(range(len(tokens))), [0]

    def rec():
        t = tokens[next(it)]
        if "f" in t:
            args = [rec() for _ in range(ARITY[t["f"]])]
            return OPS[t["f"]](*args)
        if "x" in t:
            return X[..., t["x"]]
        v = consts[ci[0]] if consts is not None else torch.tensor(t["c"], dtype=X.dtype)
        ci[0] += 1
        return v * torch.ones_like(X[..., 0])

    return rec()


def infix(tokens: list) -> str:
    it = iter(tokens)
    sym = {"add": "+", "sub": "−", "mul": "·", "div": "/"}

    def rec():
        t = next(it)
        if "f" in t:
            args = [rec() for _ in range(ARITY[t["f"]])]
            if t["f"] in sym:
                return f"({args[0]} {sym[t['f']]} {args[1]})"
            return f"−{args[0]}" if t["f"] == "neg" else f"{t['f']}({args[0]})"
        return NAMES[t["x"]] if "x" in t else f"{t['c']:.3g}"

    if (len(tokens) > 4 and tokens[0].get("f") == "add" and "c" in tokens[1] and tokens[2].get("f") == "mul"
            and "c" in tokens[3] and tokens[3]["c"] < 0):  # a + (-b) * g  ->  a − b · g
        next(it), next(it), next(it), next(it)
        return f"{tokens[1]['c']:.3g} − {-tokens[3]['c']:.3g} · {rec()}"
    s = rec()
    return s[1:-1] if s.startswith("(") and s.endswith(")") else s


# ---------- algebraic tidy-up: fold constant subtrees, pull the formula into a + b * g ----------
def _tree(tokens: list):
    it = iter(tokens)

    def rec():
        t = next(it)
        if "f" in t:
            return ("f", t["f"], [rec() for _ in range(ARITY[t["f"]])])
        return ("x", t["x"]) if "x" in t else ("c", t["c"])

    return rec()


def _tokens(node) -> list:
    if node[0] == "f":
        return [{"f": node[1]}] + [t for ch in node[2] for t in _tokens(ch)]
    return [{"x": node[1]}] if node[0] == "x" else [{"c": node[1]}]


def _fold(node):
    if node[0] != "f":
        return node
    kids = [_fold(k) for k in node[2]]
    if all(k[0] == "c" for k in kids):
        v = OPS[node[1]](*[torch.tensor(k[1], dtype=torch.float64) for k in kids])
        return ("c", float(v))
    return ("f", node[1], kids)


def _linear(node):
    """(a, b, g) with node == a + b * g, g None when the node is a constant."""
    if node[0] == "c":
        return node[1], 0.0, None
    if node[0] == "x":
        return 0.0, 1.0, node
    f, k = node[1], node[2]
    if f == "neg":
        a, b, g = _linear(k[0])
        return -a, -b, g
    if f in ("add", "sub"):
        sg = 1.0 if f == "add" else -1.0
        (a1, b1, g1), (a2, b2, g2) = _linear(k[0]), _linear(k[1])
        if g1 is None:
            return a1 + sg * a2, sg * b2, g2
        if g2 is None:
            return a1 + sg * a2, b1, g1
        if g1 == g2:
            return a1 + sg * a2, b1 + sg * b2, g1
    if f == "mul":
        (a1, b1, g1), (a2, b2, g2) = _linear(k[0]), _linear(k[1])
        if g1 is None:
            return a1 * a2, a1 * b2, g2
        if g2 is None:
            return a1 * a2, b1 * a2, g1
    if f == "div" and k[1][0] == "c" and abs(k[1][1]) > 1e-3:
        a, b, g = _linear(k[0])
        return a / k[1][1], b / k[1][1], g
    return 0.0, 1.0, ("f", f, [_simplify_inner(c) for c in k])


def _simplify_inner(node):
    """Inside a nonlinear function, rebuild each argument from its linear form a + b * g."""
    a, b, g = _linear(_fold(node))
    if g is None:
        return ("c", a)
    out = g if b == 1.0 else ("f", "neg", [g]) if b == -1.0 else ("f", "mul", [("c", b), g])
    return out if a == 0.0 else ("f", "add", [("c", a), out])


def tidy(tokens: list) -> list:
    """Same function, shorter expression: a + b * g with constants folded."""
    a, b, g = _linear(_fold(_tree(tokens)))
    if g is None:
        return [{"c": a}]
    return [{"f": "add"}, {"c": a}, {"f": "mul"}, {"c": b}, *_tokens(g)]


def n_consts(tokens: list) -> int:
    return sum("c" in t for t in tokens)


class SymbolicBand(Hedger):
    """upper = delta + exp(f_up(W, z, T, V, C)), lower = delta - exp(f_lo(...)); zero cost: delta."""

    name = "symbolic"

    def __init__(self, up: list, lo: list, cu=None, cl=None) -> None:
        super().__init__(CALL)
        self.up, self.lo = up, lo
        self.cu = torch.tensor([t["c"] for t in up if "c" in t]) if cu is None else cu
        self.cl = torch.tensor([t["c"] for t in lo if "c" in t]) if cl is None else cl

    def band(self, log_moneyness, tau, vol, cost, rv=None):
        delta = product_delta(CALL, log_moneyness, tau, vol)
        X = features(log_moneyness, tau, vol, cost)
        up = evaluate(self.up, X, self.cu).clamp(-12, RULE_EXP_MAX).exp()
        lo = evaluate(self.lo, X, self.cl).clamp(-12, RULE_EXP_MAX).exp()
        zero = cost <= 0
        return torch.where(zero, delta, delta - lo), torch.where(zero, delta, delta + up)

    def step(self, log_moneyness, tau, vol, cost, prev, rv=None):
        lower, upper = self.band(log_moneyness, tau, vol, cost)
        return clamp(prev, lower, upper)


@torch.no_grad()
def targets(model: str, seeds=(0, 1, 2)):
    nets = [load_net(model, s) for s in seeds]
    x = visited_states(model, nets)
    lm, tau, vol, cost = x.unbind(1)
    delta = product_delta(CALL, lm, tau, vol)
    bands = [net.band(lm, tau, vol, cost) for net in nets]
    up = torch.stack([hi - delta for _, hi in bands]).mean(0)
    lo = torch.stack([delta - l for l, _ in bands]).mean(0)
    X = features(lm, tau, vol, cost)
    keep = (X[:, 0] > math.log(1e-6)) & (up > 1e-5) & (lo > 1e-5)
    return X[keep], up[keep].log(), lo[keep].log()


MAX_SIZE = 15  # nodes: the readable end of the accuracy-length trade-off


def search(X: Tensor, y: Tensor, seed: int = 0, n_fit: int = 20_000, max_size: int = MAX_SIZE, population: int = 2000, generations: int = 20):
    """Run one search, then pick, among every program it visited with at most ``max_size`` nodes,
    the one with the best fit on held-out states (a point on the accuracy-length Pareto front).
    The chosen f is wrapped as a + b f with a, b by least squares, so the refinement always has
    constants to tune. Also returns the R2 of the best program of any size, for reference."""
    from gplearn.genetic import SymbolicRegressor
    gen = np.random.default_rng(seed)
    perm = gen.permutation(len(X))
    idx, val = perm[:n_fit], perm[n_fit:n_fit + 20_000]
    reg = SymbolicRegressor(
        population_size=population, generations=generations, tournament_size=20, function_set=("add", "sub", "mul", "div", "sqrt", "log", "neg"),
        const_range=(-2.0, 2.0), init_depth=(2, 4), parsimony_coefficient=0.002, p_crossover=0.7, p_subtree_mutation=0.1,
        p_hoist_mutation=0.05, p_point_mutation=0.1, max_samples=0.9, metric="mse", n_jobs=1, random_state=seed,
    )
    reg.fit(X[idx].numpy(), y[idx].numpy())
    Xv, yv = X[val].double(), y[val].double()

    def scored(tokens):
        f = evaluate(tokens, Xv)
        if not torch.isfinite(f).all() or f.std() < 1e-9:
            return None
        A = torch.stack([torch.ones_like(f), f], 1)
        coef = torch.linalg.lstsq(A, yv.unsqueeze(1)).solution.squeeze(1)
        r2 = 1 - ((yv - A @ coef) ** 2).mean().item() / yv.var().item()
        return r2, coef.tolist()

    best_any = scored(to_tokens(reg._program.program))
    seen, cands = set(), []
    for generation in reg._programs:
        for prog in generation or []:
            if prog is None or prog.length_ > max_size:
                continue
            key = str(prog)
            if key in seen:
                continue
            seen.add(key)
            cands.append(to_tokens(prog.program))
    best = None
    for tokens in cands:
        sc = scored(tokens)
        if sc and (best is None or sc[0] > best[0]):
            best = (sc[0], sc[1], tokens)
    r2, (a, b), f = best
    wrapped = [{"f": "add"}, {"c": a}, {"f": "mul"}, {"c": b}, *f]
    return wrapped, r2, (best_any[0] if best_any else None), len(f)


def refine(model: str, rule: SymbolicBand, steps: int = 300, conditions: int = 4, n_paths: int = 1024, seed: int = 0) -> SymbolicBand:
    """Tune the constants (form fixed) on the entropic objective, as dhlab.distill.refine does."""
    torch.manual_seed(30_000 + seed)
    gen = torch.Generator().manual_seed(31_000 + seed)
    cu, cl = rule.cu.clone().requires_grad_(True), rule.cl.clone().requires_grad_(True)
    if not (cu.numel() + cl.numel()):
        return rule
    opt = torch.optim.Adam([p for p in (cu, cl) if p.numel()], lr=0.02)
    for _ in range(steps):
        loss = 0.0
        for _ in range(conditions):
            cost, vol = sample_condition(gen)
            cost = max(cost, 1e-4)
            m = MODELS[int(torch.randint(len(MODELS), (1,), generator=gen))] if model == MIXTURE else model
            spot = Market(m, vol).simulate(n_paths)
            r = SymbolicBand(rule.up, rule.lo, cu, cl)
            loss = loss + entropic(hedge_pl(spot, rollout(r, spot, vol, cost), cost)) / conditions
        opt.zero_grad()
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in (cu, cl) if p.numel()], 1.0)
        if all(torch.isfinite(p.grad).all() for p in (cu, cl) if p.numel()):
            opt.step()
    return SymbolicBand(rule.up, rule.lo, cu.detach(), cl.detach())


def load_symbolic(kind: str = "refined") -> dict[str, SymbolicBand]:
    rules = json.loads(OUT.read_text())
    out = {}
    for m, r in rules.items():
        cu = torch.tensor(r[kind]["cu"]) if kind == "refined" else None
        cl = torch.tensor(r[kind]["cl"]) if kind == "refined" else None
        out[m] = SymbolicBand(r["up"], r["lo"], cu, cl)
    return out


def main() -> None:
    res = {}
    for m in (*MODELS, MIXTURE):
        X, yu, yl = targets(m)
        up, r2u, r2u_any, nu = search(X, yu, seed=1)
        lo, r2l, r2l_any, nl = search(X, yl, seed=2)
        up, lo = tidy(up), tidy(lo)
        rule = refine(m, SymbolicBand(up, lo))
        res[m] = {
            "up": up, "lo": lo, "formula_up": infix(up), "formula_lo": infix(lo), "r2_up": round(r2u, 3), "r2_lo": round(r2l, 3),
            "size_up": nu, "size_lo": nl, "n_states": len(X), "max_size": MAX_SIZE,
            "r2_up_any_size": None if r2u_any is None else round(r2u_any, 3), "r2_lo_any_size": None if r2l_any is None else round(r2l_any, 3),
            "fitted": {"cu": [t["c"] for t in up if "c" in t], "cl": [t["c"] for t in lo if "c" in t]},
            "refined": {"cu": [round(v, 5) for v in rule.cu.tolist()], "cl": [round(v, 5) for v in rule.cl.tolist()]},
        }
        print(m, "up:", res[m]["formula_up"], f"R2 {r2u:.3f}", "| lo:", res[m]["formula_lo"], f"R2 {r2l:.3f}", flush=True)
    OUT.write_text(json.dumps(res, indent=1))


def retidy() -> None:
    """Simplify formulas already in results/symbolic.json, then re-tune their constants."""
    res = json.loads(OUT.read_text())
    for m, r in res.items():
        up, lo = tidy(r["up"]), tidy(r["lo"])
        rule = refine(m, SymbolicBand(up, lo))
        r.update(up=up, lo=lo, formula_up=infix(up), formula_lo=infix(lo),
                 fitted={"cu": [t["c"] for t in up if "c" in t], "cl": [t["c"] for t in lo if "c" in t]},
                 refined={"cu": [round(v, 5) for v in rule.cu.tolist()], "cl": [round(v, 5) for v in rule.cl.tolist()]})
        print(m, "up:", r["formula_up"], "| lo:", r["formula_lo"], flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    import sys
    retidy() if "--tidy" in sys.argv else main()
