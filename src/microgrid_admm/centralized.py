"""Centralised LP: the exact optimum the distributed solver is checked against."""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from .model import Microgrid, Tariff, build_local, grid_cost, grid_cost_value


@dataclass
class DispatchResult:
    objective: float
    local_costs: dict[str, float]
    grid_bill: dict[str, float]
    dispatch: dict[str, dict[str, np.ndarray]]
    aggregate_import: np.ndarray
    info: dict


def solve_centralized(microgrids: list[Microgrid], tariff: Tariff, outage: np.ndarray, solver: str = "HIGHS") -> DispatchResult:
    locals_ = [build_local(mg) for mg in microgrids]
    y = sum(m.x for m in locals_)
    g, g_cons = grid_cost(y, tariff, outage)
    cons = g_cons + [c for m in locals_ for c in m.constraints]
    prob = cp.Problem(cp.Minimize(sum(m.cost for m in locals_) + g), cons)
    prob.solve(solver=solver)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"centralised problem {prob.status}")
    y_val = np.asarray(y.value).ravel()
    return DispatchResult(
        objective=float(prob.value),
        local_costs={m.mg.name: float(m.cost.value) for m in locals_},
        grid_bill=grid_cost_value(y_val, tariff),
        dispatch={m.mg.name: m.dispatch() for m in locals_},
        aggregate_import=y_val,
        info={"status": prob.status, "solve_time_s": prob.solver_stats.solve_time},
    )
