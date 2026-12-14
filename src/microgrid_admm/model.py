"""Optimisation model shared by the centralised LP and the distributed ADMM.

The campus is split into N sub-microgrids behind one point of common coupling
(PCC) with the utility. Each sub-microgrid i decides its own dispatch and ends
up with a net import profile x_i in R^T (kW, positive = drawing power). The
utility bills the *aggregate* y = sum_i x_i:

    g(y) = sum_t [c_buy * max(y_t, 0) - c_sell * max(-y_t, 0)] + c_dem * max_t max(y_t, 0)

subject to y_t <= contract limit and y_t = 0 while the utility is down. Each
sub-microgrid has a private cost f_i (diesel fuel, battery wear, unserved
energy, missed EV charging) and private constraints (SOC dynamics, ratings).
The full problem is

    minimise  sum_i f_i(x_i) + g(sum_i x_i)

which is the "sharing problem" of Boyd et al. (2011), section 7.3.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np


@dataclass(frozen=True)
class Tariff:
    """Utility tariff at the PCC. Prices in INR."""

    energy_buy: float = 7.0  # INR/kWh
    energy_sell: float = 2.5  # INR/kWh (export credit)
    demand: float = 475.0  # INR/kW of monthly peak import
    contract_kw: float = 2500.0  # sanctioned import limit


@dataclass(frozen=True)
class Battery:
    energy_kwh: float
    power_kw: float
    eta_charge: float = 0.95
    eta_discharge: float = 0.95
    soc_min: float = 0.2
    soc_max: float = 1.0
    soc_init: float = 0.5
    wear_cost: float = 1.5  # INR per kWh of throughput (charge + discharge)


@dataclass(frozen=True)
class Genset:
    capacity_kw: float
    fuel_l_per_kwh: float = 0.244
    fuel_price: float = 97.66  # INR/L diesel

    @property
    def cost_per_kwh(self) -> float:
        return self.fuel_l_per_kwh * self.fuel_price


@dataclass(frozen=True)
class EVFleet:
    """Flexible overnight charging: each night's energy must arrive inside its window."""

    charger_kw: float
    windows: list[tuple[np.ndarray, float]]  # (hour indices in horizon, kWh required)
    shortfall_cost: float = 1000.0  # INR/kWh not delivered by morning (stranded bus)


@dataclass
class Microgrid:
    name: str
    load: np.ndarray  # kW, inflexible
    pv_kwp: float
    pv_per_kwp: np.ndarray  # kW/kWp availability
    battery: Battery | None = None
    genset: Genset | None = None
    ev: EVFleet | None = None
    voll: float = 10_000.0  # INR/kWh of shed load

    @property
    def horizon(self) -> int:
        return len(self.load)

    @property
    def pv_available(self) -> np.ndarray:
        return self.pv_kwp * self.pv_per_kwp


@dataclass
class LocalModel:
    """CVXPY variables, net-import expression, cost and constraints of one sub-microgrid."""

    mg: Microgrid
    x: cp.Expression
    cost: cp.Expression
    constraints: list
    variables: dict = field(default_factory=dict)

    def dispatch(self) -> dict[str, np.ndarray]:
        """Numeric dispatch after a solve."""
        out = {k: np.asarray(v.value).ravel() for k, v in self.variables.items()}
        out["net_import"] = np.asarray(self.x.value).ravel()
        return out


def build_local(mg: Microgrid) -> LocalModel:
    T = mg.horizon
    pv = mg.pv_available
    v: dict[str, cp.Variable] = {}
    cons = []
    cost = 0

    v["curtail"] = cp.Variable(T, nonneg=True)
    v["shed"] = cp.Variable(T, nonneg=True)
    cons += [v["curtail"] <= pv, v["shed"] <= mg.load]
    cost += mg.voll * cp.sum(v["shed"])
    net = mg.load - pv + v["curtail"] - v["shed"]

    if mg.battery is not None:
        b = mg.battery
        v["charge"] = cp.Variable(T, nonneg=True)
        v["discharge"] = cp.Variable(T, nonneg=True)
        v["energy"] = cp.Variable(T + 1)
        cons += [
            v["charge"] <= b.power_kw,
            v["discharge"] <= b.power_kw,
            v["energy"] >= b.soc_min * b.energy_kwh,
            v["energy"] <= b.soc_max * b.energy_kwh,
            v["energy"][0] == b.soc_init * b.energy_kwh,
            # Cyclic: end the horizon where it started, so horizons chain cleanly.
            v["energy"][T] == b.soc_init * b.energy_kwh,
            v["energy"][1:] == v["energy"][:-1] + b.eta_charge * v["charge"] - v["discharge"] / b.eta_discharge,
        ]
        cost += b.wear_cost * cp.sum(v["charge"] + v["discharge"])
        net = net + v["charge"] - v["discharge"]

    if mg.genset is not None:
        g = mg.genset
        v["genset"] = cp.Variable(T, nonneg=True)
        cons += [v["genset"] <= g.capacity_kw]
        cost += g.cost_per_kwh * cp.sum(v["genset"])
        net = net - v["genset"]

    if mg.ev is not None:
        ev = mg.ev
        v["ev_charge"] = cp.Variable(T, nonneg=True)
        n = len(ev.windows)
        v["ev_shortfall"] = cp.Variable(n, nonneg=True)
        in_window = np.zeros(T, dtype=bool)
        for k, (hours, energy) in enumerate(ev.windows):
            in_window[hours] = True
            cons.append(cp.sum(v["ev_charge"][hours]) + v["ev_shortfall"][k] == energy)
        cons += [v["ev_charge"] <= ev.charger_kw * in_window]
        cost += ev.shortfall_cost * cp.sum(v["ev_shortfall"])
        net = net + v["ev_charge"]

    return LocalModel(mg=mg, x=net, cost=cost, constraints=cons, variables=v)


def grid_cost(y: cp.Expression, tariff: Tariff, outage: np.ndarray) -> tuple[cp.Expression, list]:
    """Utility bill g(y) for aggregate import y over one billing month."""
    # c_buy*pos(y) - c_sell*neg(y) == c_sell*y + (c_buy - c_sell)*pos(y), convex for c_buy >= c_sell.
    cost = (
        tariff.energy_sell * cp.sum(y)
        + (tariff.energy_buy - tariff.energy_sell) * cp.sum(cp.pos(y))
        + tariff.demand * cp.max(cp.pos(y))
    )
    cons = [y <= tariff.contract_kw]
    if outage.any():
        cons.append(y[np.flatnonzero(outage)] == 0)
    return cost, cons


def grid_cost_value(y: np.ndarray, tariff: Tariff) -> dict[str, float]:
    """Numeric breakdown of g(y)."""
    energy = tariff.energy_buy * np.clip(y, 0, None).sum()
    export = tariff.energy_sell * np.clip(-y, 0, None).sum()
    demand = tariff.demand * max(float(np.clip(y, 0, None).max()), 0.0)
    return {"energy": energy, "export_credit": -export, "demand": demand, "total": energy - export + demand}
