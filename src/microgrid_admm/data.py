"""Synthetic hourly profiles for a campus with three sub-microgrids.

The original study used measured campus data that cannot be published, so this
module generates statistically plausible stand-ins:

* PV output from a clear-sky model at a generic South-Indian site
  (latitude 16.5 N) with an AR(1) daily cloudiness process and a
  June-September monsoon dip.
* Academic load: weekday daytime HVAC/lighting, semester breaks.
* Hostel load: morning and evening peaks, night-time cooling in summer.
* EV depot: nightly energy requirement for an electric bus and two-wheeler fleet.

Everything is seeded, so a given ``seed`` always produces the same year.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LATITUDE_DEG = 16.5
YEAR = 2025


def _solar_elevation(index: pd.DatetimeIndex, lat_deg: float = LATITUDE_DEG) -> np.ndarray:
    """Sine of solar elevation at each hour (local solar time, mid-hour)."""
    doy = index.day_of_year.to_numpy()
    hour = index.hour.to_numpy() + 0.5
    decl = np.deg2rad(23.45) * np.sin(2 * np.pi * (284 + doy) / 365)
    hour_angle = np.deg2rad(15.0 * (hour - 12.0))
    lat = np.deg2rad(lat_deg)
    sin_el = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(hour_angle)
    return np.clip(sin_el, 0.0, None)


def pv_per_kwp(index: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    """PV AC output per kWp installed (kW/kWp), hourly."""
    sin_el = _solar_elevation(index)
    # Simple clear-sky GHI (W/m^2) with air-mass attenuation.
    air_mass = np.where(sin_el > 0.01, 1.0 / np.maximum(sin_el, 0.01), np.inf)
    ghi_clear = 1100.0 * sin_el * 0.7 ** (air_mass**0.678)

    n_days = len(index) // 24
    months = index.month.to_numpy()[::24][:n_days]
    monsoon = np.isin(months, [6, 7, 8, 9])
    # AR(1) daily clearness index around a seasonal mean.
    mean_kt = np.where(monsoon, 0.55, 0.82)
    kt = np.empty(n_days)
    eps = rng.normal(0.0, 0.12, n_days)
    kt[0] = mean_kt[0]
    for d in range(1, n_days):
        kt[d] = mean_kt[d] + 0.6 * (kt[d - 1] - mean_kt[d - 1]) + eps[d]
    kt = np.clip(kt, 0.15, 1.0)
    hourly_noise = np.clip(rng.normal(1.0, 0.08, len(index)), 0.6, 1.2)
    ghi = ghi_clear * np.repeat(kt, 24)[: len(index)] * hourly_noise

    # Temperature derate: hotter pre-monsoon months lose more.
    temp_derate = np.where(np.isin(index.month, [3, 4, 5]), 0.86, 0.90)
    return np.clip(ghi / 1000.0 * temp_derate * 0.95, 0.0, 1.0)


def _academic_load(index: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    hour = index.hour.to_numpy()
    weekday = index.day_of_week.to_numpy() < 5
    month = index.month.to_numpy()
    base = 180.0
    occupancy = np.exp(-0.5 * ((hour - 13.0) / 3.2) ** 2)
    occupancy = np.where((hour >= 7) & (hour <= 19), occupancy, 0.05)
    cooling = np.select([np.isin(month, [3, 4, 5]), np.isin(month, [6, 7, 8, 9, 10])], [1.0, 0.7], 0.45)
    term = np.where(np.isin(month, [5, 6]) | ((month == 12) & (index.day.to_numpy() > 20)), 0.35, 1.0)
    day_scale = np.where(weekday, 1.0, 0.3)
    load = base + 720.0 * occupancy * cooling * term * day_scale
    return load * rng.normal(1.0, 0.04, len(index))


def _hostel_load(index: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    hour = index.hour.to_numpy()
    month = index.month.to_numpy()
    morning = np.exp(-0.5 * ((hour - 7.5) / 1.3) ** 2)
    evening = np.exp(-0.5 * ((hour - 21.0) / 2.2) ** 2)
    night_cool = np.where((hour >= 22) | (hour <= 5), 1.0, 0.0)
    summer = np.isin(month, [3, 4, 5]).astype(float)
    vacation = np.where(np.isin(month, [5, 6]), 0.4, 1.0)
    load = 140.0 + vacation * (220.0 * morning + 380.0 * evening + 260.0 * summer * night_cool)
    return load * rng.normal(1.0, 0.05, len(index))


def _depot_base_load(index: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    hour = index.hour.to_numpy()
    lighting = np.where((hour >= 18) | (hour <= 6), 25.0, 8.0)
    return (20.0 + lighting) * rng.normal(1.0, 0.05, len(index))


def ev_nightly_energy(index: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    """Energy (kWh) the EV fleet needs on each night, one value per day."""
    days = index[::24]
    weekday = days.day_of_week.to_numpy() < 5
    term = ~np.isin(days.month.to_numpy(), [5, 6])
    buses = np.where(weekday & term, 10, 4)  # e-buses on campus routes
    two_wheelers = np.where(term, 60, 20)
    energy = buses * rng.normal(140.0, 15.0, len(days)) + two_wheelers * rng.normal(2.5, 0.4, len(days))
    return np.clip(energy, 0.0, None)


def outage_mask(index: pd.DatetimeIndex, rng: np.random.Generator, p_day: float = 0.05, duration_h: int = 2) -> np.ndarray:
    """1 where the utility grid is unavailable. Each day has probability p_day of one outage."""
    mask = np.zeros(len(index), dtype=bool)
    for d in range(len(index) // 24):
        if rng.random() < p_day:
            start = d * 24 + int(rng.integers(8, 21))
            mask[start : start + duration_h] = True
    return mask


def generate_year(seed: int = 7, year: int = YEAR) -> tuple[pd.DataFrame, pd.Series]:
    """Return (hourly DataFrame, nightly EV energy Series) for one synthetic year."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq="h", inclusive="left")
    df = pd.DataFrame(index=index)
    df["pv_per_kwp"] = pv_per_kwp(index, rng)
    df["load_academic"] = _academic_load(index, rng)
    df["load_hostel"] = _hostel_load(index, rng)
    df["load_ev_depot"] = _depot_base_load(index, rng)
    df["grid_outage"] = outage_mask(index, rng)
    ev = pd.Series(ev_nightly_energy(index, rng), index=index[::24], name="ev_energy_kwh")
    return df, ev
