"""Reference strategies the coordinated dispatch is compared against."""

from __future__ import annotations

from dataclasses import replace

import cvxpy as cp
import numpy as np

from .centralized import DispatchResult, solve_centralized
from .model import Microgrid, Tariff, build_local, grid_cost, grid_cost_value


def uncontrolled_ev_profile(ev, T: int) -> np.ndarray:
    """EVs plug in at 17:00 and charge at full power until each night's energy is met."""
    p = np.zeros(T)
    for hours, energy in ev.windows:
        remaining = energy
        for h in hours:
            step = min(ev.charger_kw, remaining)
            p[h] += step
            remaining -= step
            if remaining <= 1e-9:
                break
    return p


def no_flexibility(microgrids: list[Microgrid], tariff: Tariff, outage: np.ndarray) -> DispatchResult:
    """No batteries, uncontrolled EV charging. Gensets are still dispatched optimally (outages)."""
    stripped = []
    for mg in microgrids:
        load = mg.load.copy()
        if mg.ev is not None:
            load = load + uncontrolled_ev_profile(mg.ev, mg.horizon)
        stripped.append(replace(mg, load=load, battery=None, ev=None))
    return solve_centralized(stripped, tariff, outage)


def uncoordinated(microgrids: list[Microgrid], tariff: Tariff, outage: np.ndarray, solver: str = "HIGHS") -> DispatchResult:
    """Each sub-microgrid optimises its batteries/EVs alone, as if it saw the tariff on its own meter.

    The resulting profiles are then billed at the shared connection like every other
    strategy, so the gap to the centralised optimum is the value of coordination alone.
    During outages each sub-microgrid must island itself (no internal sharing).
    """
    local_costs, dispatch = {}, {}
    y = np.zeros(microgrids[0].horizon)
    for mg in microgrids:
        m = build_local(mg)
        g, g_cons = grid_cost(m.x, tariff, outage)
        prob = cp.Problem(cp.Minimize(m.cost + g), m.constraints + g_cons)
        prob.solve(solver=solver)
        if prob.status != "optimal":
            raise RuntimeError(f"{mg.name}: {prob.status}")
        local_costs[mg.name] = float(m.cost.value)
        dispatch[mg.name] = m.dispatch()
        y += np.asarray(m.x.value).ravel()
    bill = grid_cost_value(y, tariff)
    return DispatchResult(sum(local_costs.values()) + bill["total"], local_costs, bill, dispatch, y, {"status": "optimal"})
