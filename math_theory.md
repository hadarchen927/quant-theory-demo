# Mathematical Theory Behind the Examples

This document collects the key stochastic and statistical formulas used
by the example scripts in this folder. Equations are given in standard
mathematical notation and referenced from the runnable Python examples.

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

### Derivation (sketch)

Start from the risk-neutral pricing formula for a European call:

$$
C = e^{-rT}\,\mathbb{E}^Q\big[(S_T - K)^+\big]
$$

Under the risk-neutral measure $Q$, the GBM drift is $r$ and $S_T$ is lognormal:

$$
\ln S_T \sim \mathcal{N}\big(\ln S_0 + (r - \tfrac{1}{2}\sigma^2)T,\; \sigma^2 T\big).
$$

Write the payoff expectation as an integral and change variables to the standard normal
to obtain two integrals that collapse to the normal CDF. After algebraic simplification
you arrive at

$$
C = S_0 N(d_1) - K e^{-rT} N(d_2),
$$

with

$$
d_1 = \frac{\ln(S_0/K) + (r + \tfrac{1}{2}\sigma^2)T}{\sigma\sqrt{T}},\qquad d_2 = d_1 - \sigma\sqrt{T}.
$$

Key steps: substitute the lognormal density for $S_T$, complete the square in the exponential,
and identify integrals of the form $\int_{a}^{\infty} \phi(x)\,dx = 1 - \Phi(a)$ where $\Phi$ is the
standard normal CDF.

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

### Derivation of the exact solution

Apply Itô's lemma to $\ln S_t$. From

$$
dS_t = \mu S_t\,dt + \sigma S_t\,dW_t,
$$

we have

$$
d\ln S_t = \frac{1}{S_t}dS_t - \tfrac{1}{2}\frac{1}{S_t^2} (dS_t)^2 = \left(\mu - \tfrac{1}{2}\sigma^2\right)dt + \sigma\,dW_t.
$$

Integrating from $0$ to $t$ yields

$$
\ln S_t - \ln S_0 = \left(\mu - \tfrac{1}{2}\sigma^2\right)t + \sigma W_t
$$

and exponentiating gives the closed-form solution

$$
S_t = S_0\exp\left(\left(\mu - \tfrac{1}{2}\sigma^2\right)t + \sigma W_t\right).
$$

The discrete-time update used in simulations follows by replacing $W_{t+\Delta t}-W_t$ with $\sqrt{\Delta t}\,Z$.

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

### Short derivation

Let $r$ denote the random vector of asset returns and $w$ the portfolio weights.
The portfolio return is $R_p = w^T r$. Therefore

$$
\mathbb{E}[R_p] = \mathbb{E}[w^T r] = w^T \mathbb{E}[r] = w^T \mu.
$$

Assuming $\mathrm{Cov}(r)=\Sigma$, the portfolio variance is

$$
\mathrm{Var}(R_p) = \mathrm{Var}(w^T r) = w^T \Sigma w,
$$

which gives $\sigma_p = \sqrt{w^T \Sigma w}$. The Sharpe ratio (with risk-free rate
ignored or set to zero) follows directly.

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

### Hedge ratio (OLS) closed form

When regressing $Y_t$ on $X_t$ with an intercept, the OLS slope (hedge ratio)
has the closed-form expression (for demeaned data it reduces to covariance/variance):

$$
\beta_{OLS} = \frac{\mathrm{Cov}(X,Y)}{\mathrm{Var}(X)}
$$

and the residual spread is $S_t = Y_t - (\alpha + \beta X_t)$. The z-score
standardizes this spread by its sample mean and standard deviation.

These concise derivations should make the connections between the code and the
underlying mathematics clearer; I can expand any of the derivations into fuller
step-by-step computations (for example, the full integral evaluation for Black–Scholes)
if you'd like.
