"""Run every strategy for each month of the synthetic year and write tables and figures.

    python scripts/run_year.py              # full year (~1-2 min)
    python scripts/run_year.py --months 4   # one month
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from microgrid_admm import plots
from microgrid_admm.admm import ADMMSettings, solve_admm
from microgrid_admm.baselines import uncoordinated, no_flexibility
from microgrid_admm.campus import build_campus, month_slice
from microgrid_admm.centralized import solve_centralized
from microgrid_admm.data import generate_year
from microgrid_admm.model import Tariff

ROOT = Path(__file__).resolve().parents[1]


def unserved_kwh(res) -> float:
    return float(sum(d["shed"].sum() for d in res.dispatch.values()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", type=int, nargs="*", default=list(range(1, 13)))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--figure-month", type=int, default=4, help="month used for the detailed figures")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig_dir = ROOT / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df, ev = generate_year(seed=args.seed)
    tariff = Tariff()
    rows = []
    for month in args.months:
        m = month_slice(df, month)
        outage = m["grid_outage"].to_numpy()
        mgs = build_campus(m, ev)
        res = {
            "no flexibility": no_flexibility(mgs, tariff, outage),
            "uncoordinated": uncoordinated(mgs, tariff, outage),
            "centralised LP": solve_centralized(mgs, tariff, outage),
        }
        admm, hist = solve_admm(mgs, tariff, outage, ADMMSettings())
        res["ADMM (distributed)"] = admm
        opt = res["centralised LP"].objective
        row = {
            "month": month,
            "outage_hours": int(outage.sum()),
            "admm_iterations": admm.info["iterations"],
            "admm_converged": admm.info["converged"],
            "admm_wall_time_s": round(admm.info["wall_time_s"], 2),
            "admm_gap_pct": 100 * (admm.objective - opt) / opt,
        }
        for name, r in res.items():
            row[f"cost_{name}"] = r.objective
            row[f"peak_kw_{name}"] = float(r.aggregate_import.max())
            row[f"unserved_kwh_{name}"] = unserved_kwh(r)
            row[f"utility_bill_{name}"] = r.grid_bill["total"]
            row[f"demand_charge_{name}"] = r.grid_bill["demand"]
            row[f"fuel_kwh_{name}"] = float(sum(np.sum(d.get("genset", 0)) for d in r.dispatch.values()))
            row[f"ev_shortfall_kwh_{name}"] = float(sum(np.sum(d.get("ev_shortfall", 0)) for d in r.dispatch.values()))
        rows.append(row)
        print(
            f"month {month:2d}: LP {opt:,.0f} INR | ADMM gap {row['admm_gap_pct']:.3f}% "
            f"in {row['admm_iterations']} it | peak {row['peak_kw_no flexibility']:.0f} -> {row['peak_kw_ADMM (distributed)']:.0f} kW"
        )

        if month == args.figure_month:
            gap = 100 * (np.array(hist.objective) - opt) / opt
            plots.convergence(hist, gap, str(fig_dir / "convergence.png"))
            plots.week_dispatch(m.index, mgs, {k: res[k] for k in ("no flexibility", "uncoordinated", "ADMM (distributed)")},
                                outage, str(fig_dir / "dispatch_week.png"))
            plots.price_signal(m.index, admm.info["price_inr_per_kwh"], str(fig_dir / "price_signal.png"))
            pd.DataFrame({"primal": hist.primal_residual, "dual": hist.dual_residual, "rho": hist.rho, "cost": hist.objective}).to_csv(
                args.out / f"admm_history_month{month:02d}.csv", index_label="iteration")

    summary = pd.DataFrame(rows)
    full_year = sorted(args.months) == list(range(1, 13))
    name = "monthly_summary.csv" if full_year else "monthly_summary_partial.csv"
    summary.to_csv(args.out / name, index=False, float_format="%.4f")
    if not full_year:
        return
    plots.monthly_costs(summary, str(fig_dir / "monthly_costs.png"))

    annual = pd.DataFrame(
        {
            s: {
                "total cost (INR)": summary[f"cost_{s}"].sum(),
                "utility bill (INR)": summary[f"utility_bill_{s}"].sum(),
                "of which demand charges (INR)": summary[f"demand_charge_{s}"].sum(),
                "mean monthly peak (kW)": summary[f"peak_kw_{s}"].mean(),
                "genset energy (kWh)": summary[f"fuel_kwh_{s}"].sum(),
                "unserved load (kWh)": summary[f"unserved_kwh_{s}"].sum(),
                "EV energy not delivered (kWh)": summary[f"ev_shortfall_kwh_{s}"].sum(),
            }
            for s in ("no flexibility", "uncoordinated", "centralised LP", "ADMM (distributed)")
        }
    )
    annual.to_csv(args.out / "annual_summary.csv", float_format="%.1f")
    print(annual.round(0).to_string())
    total = summary.filter(like="cost_").sum()
    base = total["cost_no flexibility"]
    print("\nAnnual totals (INR):")
    for k, v in total.items():
        print(f"  {k[5:]:<20s} {v:>14,.0f}  ({100 * (v - base) / base:+.2f}% vs no flexibility)")
    print(f"ADMM worst-month gap to LP optimum: {summary['admm_gap_pct'].max():.3f}%")


if __name__ == "__main__":
    main()
