"""Distributed dispatch with exchange (sharing) ADMM.

Problem:  minimise sum_i f_i(x_i) + g(sum_i x_i)

Scaled-form iterations (Boyd et al. 2011, eq. 7.11), with xbar the mean of the
x_i and N the number of sub-microgrids:

    x_i <- argmin f_i(x_i) + rho/2 * || x_i - x_i^k + xbar^k - zbar^k + u^k ||^2     (in parallel, private)
    zbar <- argmin g(N zbar) + N rho/2 * || zbar - u^k - xbar^{k+1} ||^2               (aggregator)
    u    <- u + xbar^{k+1} - zbar^{k+1}

Each sub-microgrid only reveals its net-import profile x_i, never its load,
battery state or generator data. The aggregator only knows the tariff. The
scaled dual times rho, lambda_t = rho * u_t, is an hourly internal energy price
(INR/kWh) that the aggregator broadcasts.

Stopping criteria and residual balancing for rho follow Boyd et al. section 3.3-3.4.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np

from .centralized import DispatchResult
from .model import Microgrid, Tariff, build_local, grid_cost, grid_cost_value


@dataclass
class ADMMSettings:
    rho: float = 0.05
    max_iter: int = 500
    eps_abs: float = 1e-2  # kW per entry
    eps_rel: float = 1e-3
    adaptive_rho: bool = True
    mu: float = 10.0
    tau: float = 2.0
    solver: str = "CLARABEL"
    verbose: bool = False


@dataclass
class ADMMHistory:
    primal_residual: list[float] = field(default_factory=list)
    dual_residual: list[float] = field(default_factory=list)
    eps_primal: list[float] = field(default_factory=list)
    eps_dual: list[float] = field(default_factory=list)
    objective: list[float] = field(default_factory=list)
    rho: list[float] = field(default_factory=list)


class _Agent:
    """One sub-microgrid's private x-update problem, compiled once."""

    def __init__(self, mg: Microgrid, solver: str):
        self.model = build_local(mg)
        T = mg.horizon
        # rho/2 ||x - v||^2 written as 1/2 ||sqrt(rho) x - sqrt(rho) v||^2 so the problem is DPP
        # and CVXPY compiles it once, not once per iteration.
        self.sqrt_rho = cp.Parameter(nonneg=True)
        self.w = cp.Parameter(T)
        obj = self.model.cost + 0.5 * cp.sum_squares(self.sqrt_rho * self.model.x - self.w)
        self.problem = cp.Problem(cp.Minimize(obj), self.model.constraints)
        self.solver = solver

    def solve(self, v: np.ndarray, rho: float) -> np.ndarray:
        self.sqrt_rho.value = np.sqrt(rho)
        self.w.value = np.sqrt(rho) * v
        self.problem.solve(solver=self.solver, warm_start=True)
        if self.problem.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"{self.model.mg.name} x-update {self.problem.status}")
        return np.asarray(self.model.x.value).ravel()


class _Aggregator:
    """Utility-side z-update: proximal operator of the tariff g."""

    def __init__(self, n_agents: int, T: int, tariff: Tariff, outage: np.ndarray, solver: str):
        self.N = n_agents
        self.z = cp.Variable(T)
        self.sqrt_rho = cp.Parameter(nonneg=True)
        self.w = cp.Parameter(T)
        g, cons = grid_cost(n_agents * self.z, tariff, outage)
        obj = g + (n_agents / 2) * cp.sum_squares(self.sqrt_rho * self.z - self.w)
        self.problem = cp.Problem(cp.Minimize(obj), cons)
        self.solver = solver

    def solve(self, w: np.ndarray, rho: float) -> np.ndarray:
        self.sqrt_rho.value = np.sqrt(rho)
        self.w.value = np.sqrt(rho) * w
        self.problem.solve(solver=self.solver, warm_start=True)
        if self.problem.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"z-update {self.problem.status}")
        return np.asarray(self.z.value).ravel()


def solve_admm(
    microgrids: list[Microgrid],
    tariff: Tariff,
    outage: np.ndarray,
    settings: ADMMSettings | None = None,
) -> tuple[DispatchResult, ADMMHistory]:
    s = settings or ADMMSettings()
    N, T = len(microgrids), microgrids[0].horizon
    agents = [_Agent(mg, s.solver) for mg in microgrids]
    agg = _Aggregator(N, T, tariff, outage, s.solver)

    x = np.zeros((N, T))
    xbar = x.mean(axis=0)
    zbar = np.zeros(T)
    u = np.zeros(T)
    rho = s.rho
    hist = ADMMHistory()
    t0 = time.perf_counter()
    converged = False

    for k in range(s.max_iter):
        # x-update: every sub-microgrid solves its own problem (parallelisable).
        x_new = np.vstack([a.solve(x[i] - xbar + zbar - u, rho) for i, a in enumerate(agents)])
        xbar_new = x_new.mean(axis=0)
        # z-update at the aggregator, then dual update.
        zbar_new = agg.solve(u + xbar_new, rho)
        u = u + xbar_new - zbar_new

        # Residuals in the equivalent consensus form x_i = z_i, z_i = x_i - xbar + zbar.
        z_old = x - xbar + zbar
        z_new = x_new - xbar_new + zbar_new
        r = np.sqrt(N) * np.linalg.norm(xbar_new - zbar_new)
        d = rho * np.linalg.norm(z_new - z_old)
        eps_pri = np.sqrt(N * T) * s.eps_abs + s.eps_rel * max(np.linalg.norm(x_new), np.linalg.norm(z_new))
        eps_dual = np.sqrt(N * T) * s.eps_abs + s.eps_rel * np.sqrt(N) * np.linalg.norm(rho * u)

        x, xbar, zbar = x_new, xbar_new, zbar_new
        obj = sum(float(a.model.cost.value) for a in agents) + grid_cost_value(x.sum(axis=0), tariff)["total"]
        hist.primal_residual.append(float(r))
        hist.dual_residual.append(float(d))
        hist.eps_primal.append(float(eps_pri))
        hist.eps_dual.append(float(eps_dual))
        hist.objective.append(obj)
        hist.rho.append(rho)
        if s.verbose and k % 10 == 0:
            print(f"iter {k:4d}  r={r:10.3f}  s={d:10.3f}  rho={rho:.4g}  obj={obj:,.0f}")

        if r <= eps_pri and d <= eps_dual:
            converged = True
            break
        if s.adaptive_rho:
            if r > s.mu * d:
                rho *= s.tau
                u /= s.tau
            elif d > s.mu * r:
                rho /= s.tau
                u *= s.tau

    y = x.sum(axis=0)
    result = DispatchResult(
        objective=sum(float(a.model.cost.value) for a in agents) + grid_cost_value(y, tariff)["total"],
        local_costs={a.model.mg.name: float(a.model.cost.value) for a in agents},
        grid_bill=grid_cost_value(y, tariff),
        dispatch={a.model.mg.name: a.model.dispatch() for a in agents},
        aggregate_import=y,
        info={
            "converged": converged,
            "iterations": len(hist.objective),
            "wall_time_s": time.perf_counter() - t0,
            "final_rho": rho,
            "price_inr_per_kwh": rho * u,
            "max_outage_import_kw": float(np.abs(y[outage]).max()) if outage.any() else 0.0,
        },
    )
    return result, hist
