"""Reference campus: three sub-microgrids behind one utility connection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .model import Battery, EVFleet, Genset, Microgrid

EV_WINDOW_START = 17  # 5 pm
EV_WINDOW_END = 5  # 5 am next day


def ev_windows(index: pd.DatetimeIndex, nightly_kwh: pd.Series) -> list[tuple[np.ndarray, float]]:
    """Charging windows (17:00 to 05:00) that overlap the horizon.

    A window cut by the horizon boundary keeps the share of its energy that
    falls inside, so consecutive horizons together deliver each night's energy.
    """
    start, end = index[0], index[-1] + pd.Timedelta(hours=1)
    windows = []
    for day, kwh in nightly_kwh.items():
        w0 = day + pd.Timedelta(hours=EV_WINDOW_START)
        w1 = day + pd.Timedelta(hours=24 + EV_WINDOW_END)
        lo, hi = max(w0, start), min(w1, end)
        if lo >= hi:
            continue
        hours = np.arange(int((lo - start) / pd.Timedelta(hours=1)), int((hi - start) / pd.Timedelta(hours=1)))
        share = (hi - lo) / (w1 - w0)
        windows.append((hours, float(kwh) * share))
    return windows


def build_campus(df: pd.DataFrame, ev_energy: pd.Series) -> list[Microgrid]:
    """Instantiate the three sub-microgrids over the horizon covered by ``df``."""
    pv = df["pv_per_kwp"].to_numpy()
    return [
        Microgrid(
            name="academic",
            load=df["load_academic"].to_numpy(),
            pv_kwp=600.0,
            pv_per_kwp=pv,
            battery=Battery(energy_kwh=600.0, power_kw=300.0),
            genset=Genset(capacity_kw=750.0),
        ),
        Microgrid(
            name="hostel",
            load=df["load_hostel"].to_numpy(),
            pv_kwp=300.0,
            pv_per_kwp=pv,
            battery=Battery(energy_kwh=400.0, power_kw=200.0),
            genset=Genset(capacity_kw=400.0),
        ),
        Microgrid(
            name="ev_depot",
            load=df["load_ev_depot"].to_numpy(),
            pv_kwp=200.0,
            pv_per_kwp=pv,
            battery=Battery(energy_kwh=300.0, power_kw=150.0),
            ev=EVFleet(charger_kw=600.0, windows=ev_windows(df.index, ev_energy)),
        ),
    ]


def month_slice(df: pd.DataFrame, month: int) -> pd.DataFrame:
    return df[df.index.month == month]
