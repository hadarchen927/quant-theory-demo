# Mathematical Theory Behind the Examples

## 1. Black-Scholes Option Pricing

The Black-Scholes model assumes the underlying price follows a geometric Brownian motion:

$$
 dS_t = \mu S_t\,dt + \sigma S_t\,dW_t
$$

For a European call option, the closed-form price is:

$$
C = S_0 N(d_1) - K e^{-rT} N(d_2)
$$

where

$$
 d_1 = \frac{\ln(S_0/K) + (r + \tfrac{1}{2}\sigma^2)T}{\sigma\sqrt{T}},
 \qquad
 d_2 = d_1 - \sigma\sqrt{T}.
$$

Here:

- $S_0$ is the spot price
- $K$ is the strike price
- $T$ is time to maturity
- $r$ is the continuously compounded risk-free rate
- $\sigma$ is volatility
- $N(\cdot)$ is the standard normal CDF

The put price follows from put-call parity or the direct Black-Scholes put formula.

## 2. Geometric Brownian Motion Simulation

GBM is the canonical stock-price process in continuous time:

$$
 dS_t = \mu S_t\,dt + \sigma S_t\,dW_t
$$

Its exact solution is:

$$
S_t = S_0\exp\left((\mu - \tfrac{1}{2}\sigma^2)t + \sigma W_t\right)
$$

For simulation, time is discretized into steps $\Delta t$ and Brownian increments are sampled as:

$$
\Delta W_t \sim \mathcal{N}(0, \Delta t)
$$

The log-price update becomes:

$$
\ln S_{t+\Delta t} = \ln S_t + \left(\mu - \tfrac{1}{2}\sigma^2\right)\Delta t + \sigma\sqrt{\Delta t}\,Z_t,
$$

with $Z_t \sim \mathcal{N}(0,1)$.

## 3. Markowitz Portfolio Theory

Let $w$ be the weight vector, $\mu$ the vector of expected returns, and $\Sigma$ the covariance matrix.

Expected portfolio return:

$$
\mathbb{E}[R_p] = w^T\mu
$$

Portfolio variance:

$$
\sigma_p^2 = w^T\Sigma w
$$

Portfolio volatility:

$$
\sigma_p = \sqrt{w^T\Sigma w}
$$

The Sharpe ratio with risk-free rate $r_f$ is:

$$
\text{Sharpe} = \frac{\mathbb{E}[R_p] - r_f}{\sigma_p}
$$

The efficient frontier is the set of portfolios that maximize expected return for each level of risk, or equivalently minimize risk for each expected return.

## 4. Pairs Trading and Z-Scores

Pairs trading looks for two assets whose prices are cointegrated. If $X_t$ and $Y_t$ are cointegrated, then a linear combination of them is stationary.

A simple hedge ratio is estimated with OLS:

$$
Y_t = \alpha + \beta X_t + \varepsilon_t
$$

The spread is the regression residual:

$$
S_t = Y_t - (\alpha + \beta X_t)
$$

A z-score standardizes the spread:

$$
Z_t = \frac{S_t - \bar{S}}{\hat{\sigma}_S}
$$

When $Z_t$ is large and positive, the spread is unusually wide; when it is large and negative, the spread is unusually cheap. Typical trading rules use thresholds such as $\pm 2$ standard deviations.

Cointegration is usually checked with the Engle-Granger test, where a low p-value suggests the residual spread is stationary.
