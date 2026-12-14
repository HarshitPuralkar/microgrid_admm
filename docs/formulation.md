# Model and algorithm details

All quantities are hourly (Δt = 1 h), so kW and kWh per step coincide. One optimisation horizon is one
calendar month, because the demand charge is billed on the monthly peak. Each battery starts and ends the
month at 50 % state of charge, so consecutive months chain without coupling.

## Sub-microgrid model (f_i)

Decision variables for sub-microgrid *i* at hour *t*:

| symbol | meaning | bounds |
|---|---|---|
| $p^\text{ch}_t,\ p^\text{dis}_t$ | battery charge / discharge (kW) | $[0,\ \bar P_b]$ |
| $e_t$ | stored energy (kWh), $t = 0..T$ | $[\underline{s}E,\ \bar{s}E]$ |
| $p^\text{gen}_t$ | genset output (kW) | $[0,\ \bar P_g]$ |
| $p^\text{cur}_t$ | PV curtailment (kW) | $[0,\ \text{PV}_t]$ |
| $p^\text{shed}_t$ | load shed (kW) | $[0,\ L_t]$ |
| $p^\text{ev}_t$ | EV charging (kW) | $[0,\ \bar P_\text{ev}\cdot\mathbb{1}[t\in\text{window}]]$ |
| $\sigma_n$ | EV energy not delivered on night $n$ (kWh) | $\ge 0$ |

Constraints:

$$
\begin{aligned}
e_{t+1} &= e_t + \eta_c\,p^\text{ch}_t - p^\text{dis}_t/\eta_d, \qquad e_0 = e_T = s_0E \\
\textstyle\sum_{t\in W_n} p^\text{ev}_t + \sigma_n &= E^\text{ev}_n \quad \text{for every overnight window } W_n \text{ (17:00 to 05:00)} \\
x_t &= L_t - p^\text{shed}_t + p^\text{ev}_t + p^\text{ch}_t - p^\text{dis}_t - (\text{PV}_t - p^\text{cur}_t) - p^\text{gen}_t
\end{aligned}
$$

Cost:

$$
f_i = \sum_t \big( c_\text{fuel}\,p^\text{gen}_t + c_\text{wear}(p^\text{ch}_t + p^\text{dis}_t) + \text{VOLL}\,p^\text{shed}_t \big) + c_\text{ev}\sum_n \sigma_n
$$

with $c_\text{fuel} = 0.244\ \text{L/kWh} \times 97.66\ \text{INR/L} \approx 23.8$ INR/kWh,
$c_\text{wear} = 1.5$ INR/kWh, VOLL = 10,000 INR/kWh and $c_\text{ev} = 1{,}000$ INR/kWh. Simultaneous
charge and discharge is never optimal because it costs wear and loses energy, so no binary variables are needed.

## Tariff at the shared connection (g)

$$
g(y) = c_\text{sell}\sum_t y_t + (c_\text{buy}-c_\text{sell})\sum_t y_t^+ + c_\text{dem}\max_t y_t^+,
\qquad y_t \le \bar Y,\quad y_t = 0\ \ \forall t \in \mathcal{O}
$$

The first two terms are the convex rewrite of $c_\text{buy}y^+ - c_\text{sell}y^-$ (valid since
$c_\text{buy} \ge c_\text{sell}$). $\mathcal{O}$ is the set of outage hours.

## Exchange ADMM

Sharing problem $\min \sum_i f_i(x_i) + g(\sum_i x_i)$, written as consensus with $z_i$ and solved in the
scaled form of Boyd et al. (2011), eq. (7.11). See the README for the three updates.

Residuals, using the equivalent consensus variables $z_i = x_i - \bar x + \bar z$:

$$
r^k = \sqrt{N}\,\lVert \bar x^k - \bar z^k\rVert_2,\qquad
s^k = \rho\Big(\sum_i \lVert z_i^k - z_i^{k-1}\rVert_2^2\Big)^{1/2}
$$

Stop when $r^k \le \sqrt{NT}\,\epsilon_\text{abs} + \epsilon_\text{rel}\max(\lVert x\rVert, \lVert z\rVert)$ and
$s^k \le \sqrt{NT}\,\epsilon_\text{abs} + \epsilon_\text{rel}\sqrt N\lVert \rho u\rVert$, with
$\epsilon_\text{abs} = 10^{-2}$ kW and $\epsilon_\text{rel} = 10^{-3}$. ρ starts at 0.05. It is doubled
when $r > 10s$ and halved when $s > 10r$, and $u$ is rescaled to match.

**Privacy.** A sub-microgrid sends only $x_i^k$ and receives only $\bar x^k - \bar z^k + u^k$. Its load,
PV, battery state, genset and EV schedule stay local.

**Interpretation of the dual.** $\lambda_t = \rho u_t$ is the shadow price of energy at hour *t* inside the
campus. Under it each sub-microgrid's x-update is a price response with a proximal term.
