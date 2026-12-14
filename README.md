# Distributed energy management for networked campus microgrids (ADMM)

A campus is split into three sub-microgrids (academic block, hostels, EV bus depot), each with its own
rooftop PV, lithium-ion battery and, in two cases, a diesel genset. They share one utility connection that bills
energy **and a monthly peak-demand charge**. This repository schedules all of them hour by hour so that the
campus bill is minimised, using **exchange ADMM**: every sub-microgrid solves its own problem privately, and
only its net-import profile goes to a coordinator, never its load, battery state or generator data.

The distributed solution is checked against the exact centralised LP optimum in every run.

<p align="center"><img src="docs/figures/dispatch_week.png" width="860"></p>

## Results (synthetic year, 3 sub-microgrids, hourly, 12 monthly billing periods)

| | No flexibility | Uncoordinated | Centralised LP | **ADMM (distributed)** |
|---|---:|---:|---:|---:|
| Total operating cost (INR M/yr) | 42.59 | 37.50 | 35.55 | **35.56** |
| Utility bill (INR M/yr) | 37.65 | 36.62 | 35.26 | 35.28 |
| of which demand charges | 6.63 | 5.26 | 3.99 | 4.00 |
| Mean monthly peak import (kW) | 1164 | 922 | 699 | 701 |
| Diesel genset energy (MWh/yr) | 40.7 | 8.9 | 3.1 | 3.1 |
| Unserved load (kWh/yr) | 397 | 0 | 0 | 0 |

* **No flexibility**: batteries idle, EV buses charge at full power from 17:00. The total includes 397 kWh of
  load shed during grid outages, valued at 10,000 INR/kWh.
* **Uncoordinated**: each sub-microgrid optimises its own battery and EV charging as if it paid the tariff on
  its own meter, then the campus is billed at the shared meter. Islanded sub-microgrids cannot help each other
  during outages.
* **ADMM** reaches the centralised optimum to within **0.06 % in every month** (worst case May, mean 0.03 %),
  in 18 to 27 iterations and about 3.5 s per month on a laptop CPU. Coordination alone is worth about
  **1.9 M INR/yr** over the uncoordinated case, mostly through a 24 % lower monthly peak.

<p align="center"><img src="docs/figures/convergence.png" width="820"></p>

The scaled dual variable multiplied by ρ is an hourly internal energy price. It sits at the 7 INR/kWh grid
tariff most of the time, rises at the evening peak when the demand charge binds, and jumps to the diesel
marginal cost (about 24 INR/kWh) around a grid outage. That is when import is pinned at the month's peak and
extra energy has to come from a genset.

<p align="center"><img src="docs/figures/price_signal.png" width="820"></p>

## Formulation

Sub-microgrid *i* chooses its dispatch and so its net import $x_i \in \mathbb{R}^T$. The campus solves

$$
\min_{x_1,\dots,x_N}\; \sum_{i=1}^{N} f_i(x_i) \;+\; g\Big(\sum_{i=1}^{N} x_i\Big)
$$

* $f_i$: diesel fuel, battery wear, value of lost load and missed EV charging, plus $+\infty$ outside the
  feasible set. That set covers SOC dynamics with charge and discharge efficiencies, SOC and power limits, genset
  rating, PV curtailment and overnight EV energy windows.
* $g(y) = \sum_t \big[c_\text{buy}\,y_t^+ - c_\text{sell}\,y_t^-\big] + c_\text{dem}\max_t y_t^+$, with
  $y_t \le$ contract limit and $y_t = 0$ while the utility is down. During an outage the campus network can
  still move power between sub-microgrids.

This is the sharing problem of Boyd et al. (2011, §7.3). In scaled form:

$$
\begin{aligned}
x_i^{k+1} &= \arg\min_{x_i}\; f_i(x_i) + \tfrac{\rho}{2}\,\lVert x_i - x_i^k + \bar x^k - \bar z^k + u^k\rVert_2^2 \quad\text{(each sub-microgrid, in parallel)}\\
\bar z^{k+1} &= \arg\min_{\bar z}\; g(N\bar z) + \tfrac{N\rho}{2}\,\lVert \bar z - u^k - \bar x^{k+1}\rVert_2^2 \quad\text{(coordinator)}\\
u^{k+1} &= u^k + \bar x^{k+1} - \bar z^{k+1}
\end{aligned}
$$

Each x-update is a QP and the z-update is the proximal operator of the tariff, both solved with CVXPY
(Clarabel) and compiled once as parametrised (DPP) problems. Stopping uses the primal/dual residual criteria
and ρ uses residual balancing (Boyd et al. §3.3 to 3.4). The details are in [docs/formulation.md](docs/formulation.md).

## Repository layout

```
src/microgrid_admm/
  data.py          synthetic load, PV and outage profiles (seeded)
  model.py         tariff, battery, genset, EV fleet; local model f_i and tariff g
  campus.py        the three-sub-microgrid reference campus
  centralized.py   exact LP (HiGHS), the ground truth
  admm.py          exchange ADMM with residual-based stopping and adaptive rho
  baselines.py     no-flexibility and uncoordinated strategies
  plots.py         figures
scripts/run_year.py   runs every strategy for all 12 months, writes results/ and docs/figures/
tests/                optimality vs LP, battery physics, power balance, outages, EV delivery
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                  # about 3 s
python scripts/run_year.py              # full year, about 1 min
python scripts/run_year.py --months 4   # a single month
```

## Data

The original study used measured hourly load data from a university campus in India, which
cannot be published. Everything here runs on a **synthetic but structurally similar year** produced by
[`data.py`](src/microgrid_admm/data.py):

* a clear-sky PV model at 16.5° N with AR(1) daily cloudiness and a June to September monsoon dip
* weekday occupancy, semester breaks and seasonal cooling loads
* nightly e-bus and two-wheeler charging demand
* random two-hour grid outages on about 5 % of days

Tariff values follow an Indian commercial HT tariff: 7 INR/kWh energy, 475 INR/kW-month demand, 2.5 INR/kWh
export, and diesel at 97.66 INR/L with 0.244 L/kWh. The numbers above describe this synthetic campus and are
not measurements of any real site.

## Background and limitations

The project began as a MATLAB and HOMER Pro study. HOMER sized PV, a genset and a battery bank for the campus,
and a MATLAB script dispatched them with a peak-shaving heuristic. This repository is a rewrite. The dispatch
is now a proper optimisation problem with a verifiable optimum, decomposed across sub-microgrids.

Limitations:
* perfect foresight within each month (no forecast error and no receding horizon)
* linear battery and genset models (no genset minimum load or unit commitment, no degradation beyond a
  throughput cost)
* an ideal internal campus network with no losses or line limits between sub-microgrids
* agents in the ADMM run sequentially in one process, although the x-updates are independent and could run
  in parallel

## References

1. S. Boyd, N. Parikh, E. Chu, B. Peleato, J. Eckstein, "Distributed Optimization and Statistical Learning via
   the Alternating Direction Method of Multipliers," *Foundations and Trends in Machine Learning*, 3(1), 2011.
2. "Privacy-Preserving Decentralized Energy Management for Networked Microgrids via Objective-Based ADMM."
3. "Distributed optimization for scheduling energy flows in community microgrids."
4. "Optimizing campus microgrid energy systems: Economic, environmental, and sensitivity insights."
5. "A case study of optimal design and techno-economic analysis of an islanded AC microgrid."

## Authors

[Harshit Puralkar](https://github.com/HarshitPuralkar) and [Ishan Mudgal](https://github.com/ishan-mudgal),
equal contribution.

## License

MIT, see [LICENSE](LICENSE).
