import numpy as np
import matplotlib.pyplot as plt


def simulate_gbm(initial_price, expected_return, volatility, time_horizon, time_step, num_simulations, seed=None):
    """Simulate Geometric Brownian Motion paths for an asset price."""
    rng = np.random.default_rng(seed)
    num_steps = max(1, int(np.round(time_horizon / time_step)))
    actual_dt = time_horizon / num_steps
    time_grid = np.linspace(0.0, time_horizon, num_steps + 1)

    shocks = rng.standard_normal(size=(num_simulations, num_steps))
    increments = (expected_return - 0.5 * volatility**2) * actual_dt + volatility * np.sqrt(actual_dt) * shocks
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
