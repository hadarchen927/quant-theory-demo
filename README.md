# Quant Theory Repo

A small standalone repository of quant-finance examples, each backed by a short mathematical write-up:

- Black-Scholes option pricing
- Markowitz portfolio simulation
- Geometric Brownian Motion Monte Carlo paths
- Pairs trading with cointegration and z-scores

## What’s Inside

- `black_scholes_pricer.py` prices a European call option with the Black-Scholes closed form.
- `markowitz_portfolio.py` simulates random portfolios and plots an efficient-frontier-style scatter.
- `monte_carlo_gbm.py` generates stock-price paths under geometric Brownian motion.
- `pairs_trading_zscore.py` tests cointegration, estimates a hedge ratio, and plots spread z-scores.
- `math_theory.md` explains the formulas behind each example.

## Setup

Install the dependencies with:

```bash
pip install -r requirements.txt
```

## Run

Each script is standalone and can be executed directly:

```bash
python black_scholes_pricer.py
python markowitz_portfolio.py
python monte_carlo_gbm.py
python pairs_trading_zscore.py
```

## Theory Reference

If you want the derivations and equations first, start with [math_theory.md](math_theory.md). It covers:

- Black-Scholes pricing and the $d_1$, $d_2$ terms
- GBM path dynamics and discretization
- Portfolio return, variance, and Sharpe ratio
- OLS hedge ratios, spreads, z-scores, and cointegration

## Notes

- The plotting scripts open Matplotlib windows when run locally.
- The examples use synthetic data so they are deterministic enough for demonstration, but they are not intended as production trading systems.
