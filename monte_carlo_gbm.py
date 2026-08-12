"""Monte Carlo Geometric Brownian Motion simulator.

This module simulates asset price paths under the Geometric Brownian Motion (GBM)
model. The GBM SDE is

  dS_t = mu * S_t dt + sigma * S_t dW_t,

whose exact solution is

  S_t = S_0 exp((mu - 0.5 sigma^2) t + sigma W_t).

For discrete-time simulation with step \Delta t the log-price update is

  ln S_{t+\Delta t} = ln S_t + (mu - 0.5 sigma^2) \Delta t + sigma sqrt(\Delta t) Z,

with Z ~ N(0,1).
"""

import numpy as np
import matplotlib.pyplot as plt


def simulate_gbm(initial_price, expected_return, volatility, time_horizon, time_step, num_simulations, seed=None):
    """Simulate Geometric Brownian Motion paths for an asset price.

    Parameters
    - `initial_price` (S0): initial asset price
    - `expected_return` (mu): drift term (annualized)
    - `volatility` (sigma): annualized volatility
    - `time_horizon` (T): total horizon in years
    - `time_step` (\Delta t): time increment in years
    - `num_simulations`: number of Monte Carlo paths
    - `seed`: RNG seed for reproducibility

    Returns
    - `time_grid`: array of time points
    - `paths`: array of simulated prices with shape (num_simulations, len(time_grid))
    """
    rng = np.random.default_rng(seed)
    num_steps = max(1, int(np.round(time_horizon / time_step)))
    actual_dt = time_horizon / num_steps
    time_grid = np.linspace(0.0, time_horizon, num_steps + 1)

    # Draw standard normal shocks Z ~ N(0,1) and form log-price increments
    shocks = rng.standard_normal(size=(num_simulations, num_steps))
    increments = (expected_return - 0.5 * volatility**2) * actual_dt + volatility * np.sqrt(actual_dt) * shocks
    # Cumulatively sum log increments and exponentiate to obtain price paths
    log_paths = np.c_[np.zeros(num_simulations), np.cumsum(increments, axis=1)]
    paths = initial_price * np.exp(log_paths)

    return time_grid, paths


if __name__ == "__main__":
    starting_price = 100.0
    drift = 0.08
    volatility = 0.20
    horizon = 1.0
    dt = 1 / 252.0
    simulations = 100

    time_grid, paths = simulate_gbm(
        starting_price,
        drift,
        volatility,
        horizon,
        dt,
        simulations,
        seed=42,
    )

    plt.figure(figsize=(12, 6))
    for i in range(simulations):
        plt.plot(time_grid, paths[i, :], lw=1, alpha=0.6)
    plt.title("Monte Carlo Simulation of Stock Prices (GBM)")
    plt.xlabel("Time (Years)")
    plt.ylabel("Stock Price")
    plt.show()
