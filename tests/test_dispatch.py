import numpy as np
import pytest

from microgrid_admm.admm import ADMMSettings, solve_admm
from microgrid_admm.campus import build_campus
from microgrid_admm.centralized import solve_centralized
from microgrid_admm.data import generate_year
from microgrid_admm.model import Tariff

TARIFF = Tariff()


@pytest.fixture(scope="module")
def horizon():
    df, ev = generate_year(seed=7)
    week = df.loc["2025-04-01":"2025-04-07"]  # contains a grid outage on 3 April
    mgs = build_campus(week, ev)
    outage = week["grid_outage"].to_numpy()
    assert outage.any()
    return mgs, outage


@pytest.fixture(scope="module")
def lp(horizon):
    mgs, outage = horizon
    return solve_centralized(mgs, TARIFF, outage)


@pytest.fixture(scope="module")
def admm(horizon):
    mgs, outage = horizon
    return solve_admm(mgs, TARIFF, outage, ADMMSettings())


def test_synthetic_data_is_deterministic():
    a, ev_a = generate_year(seed=3)
    b, ev_b = generate_year(seed=3)
    assert a.equals(b) and ev_a.equals(ev_b)
    assert len(a) == 8760


def test_admm_converges_to_lp_optimum(lp, admm):
    res, hist = admm
    assert res.info["converged"]
    assert abs(res.objective - lp.objective) / lp.objective < 1e-3
    assert hist.primal_residual[-1] <= hist.eps_primal[-1]


def test_no_utility_import_during_outage(horizon, lp, admm):
    _, outage = horizon
    assert np.abs(lp.aggregate_import[outage]).max() < 1e-6
    assert np.abs(admm[0].aggregate_import[outage]).max() < 5.0  # within ADMM primal tolerance (kW)


@pytest.mark.parametrize("solver", ["lp", "admm"])
def test_battery_physics(horizon, lp, admm, solver):
    mgs, _ = horizon
    res = lp if solver == "lp" else admm[0]
    for mg in mgs:
        b, d = mg.battery, res.dispatch[mg.name]
        e = d["energy"]
        assert e.min() >= b.soc_min * b.energy_kwh - 1e-4
        assert e.max() <= b.soc_max * b.energy_kwh + 1e-4
        assert d["charge"].max() <= b.power_kw + 1e-4
        recon = e[0] + np.cumsum(b.eta_charge * d["charge"] - d["discharge"] / b.eta_discharge)
        np.testing.assert_allclose(recon, e[1:], atol=1e-3)


def test_power_balance(horizon, lp):
    mgs, _ = horizon
    for mg in mgs:
        d = lp.dispatch[mg.name]
        supply = d["net_import"] + mg.pv_available - d["curtail"] + d.get("discharge", 0) + d.get("genset", 0)
        demand = mg.load - d["shed"] + d.get("charge", 0) + d.get("ev_charge", 0)
        np.testing.assert_allclose(supply, demand, atol=1e-4)


def test_ev_energy_delivered(horizon, lp):
    mgs, _ = horizon
    depot = next(mg for mg in mgs if mg.ev is not None)
    d = lp.dispatch[depot.name]
    assert d["ev_shortfall"].max() < 1e-4
    for hours, energy in depot.ev.windows:
        assert d["ev_charge"][hours].sum() == pytest.approx(energy, abs=1e-3)
