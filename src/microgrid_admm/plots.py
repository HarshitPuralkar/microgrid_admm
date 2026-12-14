"""Figures for the README (static PNG, light background)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def convergence(hist, gap_pct: np.ndarray, path: str) -> None:
    k = np.arange(1, len(hist.primal_residual) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    ax.semilogy(k, hist.primal_residual, color=SERIES[0], label="primal residual ‖r‖")
    ax.semilogy(k, hist.dual_residual, color=SERIES[1], label="dual residual ‖s‖")
    ax.semilogy(k, hist.eps_primal, color=SERIES[0], lw=1, ls="--", label="ε primal")
    ax.semilogy(k, hist.eps_dual, color=SERIES[1], lw=1, ls="--", label="ε dual")
    ax.set_xlabel("iteration")
    ax.set_ylabel("residual (kW)")
    ax.set_title("ADMM residuals")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.semilogy(k, np.maximum(np.abs(gap_pct), 1e-4), color=SERIES[2])
    ax.set_xlabel("iteration")
    ax.set_ylabel("|cost − LP optimum| (%)")
    ax.set_title("Gap to centralised optimum")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def week_dispatch(index: pd.DatetimeIndex, microgrids, results: dict, outage: np.ndarray, path: str, days: int = 7) -> None:
    """Aggregate import under each strategy over one week, plus campus source stack under ADMM."""
    n = days * 24
    t = index[:n]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True)
    ax = axes[0]
    for (name, res), color in zip(results.items(), SERIES):
        ax.plot(t, res.aggregate_import[:n], color=color, label=name, lw=1.6)
    _shade(ax, t, outage[:n])
    ax.set_ylabel("grid import at PCC (kW)")
    ax.set_title("Utility import at the shared connection")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.25 * (hi - lo))
    ax.legend(fontsize=8, ncol=len(results) + 1, loc="upper left")

    ax = axes[1]
    admm = results["ADMM (distributed)"]
    pv_used = np.zeros(n)
    batt = np.zeros(n)
    gen = np.zeros(n)
    demand = np.zeros(n)
    for mg in microgrids:
        d = admm.dispatch[mg.name]
        pv_used += (mg.pv_available - d["curtail"])[:n]
        demand += (mg.load - d["shed"])[:n] + d.get("ev_charge", np.zeros(mg.horizon))[:n]
        if "discharge" in d:
            batt += (d["discharge"] - d["charge"])[:n]
        if "genset" in d:
            gen += d["genset"][:n]
    # Internal flows net out across sub-microgrids, so plot campus-level net battery discharge.
    stack = [np.clip(admm.aggregate_import[:n], 0, None), pv_used, np.clip(batt, 0, None), gen]
    labels = ["grid import", "PV used", "battery discharge (net)", "genset"]
    ax.stackplot(t, *stack, colors=SERIES[:4], labels=labels, edgecolor="white", linewidth=0.5)
    ax.plot(t, demand, color=TEXT, lw=1.2, label="demand incl. EV charging")
    _shade(ax, t, outage[:n])
    lo, hi = ax.get_ylim()
    ax.set_ylim(0, hi + 0.25 * hi)
    ax.set_ylabel("kW")
    ax.set_title("Campus supply under ADMM dispatch (supply above the demand line charges batteries)")
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _shade(ax, t, mask) -> None:
    first = True
    for i in np.flatnonzero(mask):
        ax.axvspan(t[i], t[i] + pd.Timedelta(hours=1), color="#d9d9d9", alpha=0.7, lw=0, label="grid outage" if first else None)
        first = False


def price_signal(index: pd.DatetimeIndex, price: np.ndarray, path: str, days: int = 7) -> None:
    n = days * 24
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(index[:n], price[:n], color=SERIES[0])
    ax.set_ylabel("λ = ρu (INR/kWh)")
    ax.set_title("ADMM dual variable: the hourly internal price broadcast to each sub-microgrid")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def monthly_costs(summary: pd.DataFrame, path: str) -> None:
    strategies = ["no flexibility", "uncoordinated", "ADMM (distributed)"]
    months = summary["month"].to_numpy()
    w = 0.26
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for j, (s, c) in enumerate(zip(strategies, SERIES)):
        ax.bar(months + (j - 1) * w, summary[f"cost_{s}"] / 1e6, width=w - 0.02, color=c, label=s)
    ax.set_xticks(months, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylabel("monthly cost (INR million)")
    ax.set_title("Total monthly operating cost by strategy")
    ax.legend(fontsize=8, ncol=3, loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
