import numpy as np
import matplotlib.pyplot as plt


def portfolio_performance(weights, mean_returns, covariance_matrix):
    expected_return = float(np.dot(weights, mean_returns))
    volatility = float(np.sqrt(np.dot(weights.T, np.dot(covariance_matrix, weights))))
    return expected_return, volatility


def simulate_random_portfolios(num_assets, mean_returns, covariance_matrix, num_portfolios=5000, seed=42):
    rng = np.random.default_rng(seed)
    results = np.zeros((3, num_portfolios))
    weights_record = []

    for i in range(num_portfolios):
        weights = rng.random(num_assets)
        weights /= weights.sum()
        weights_record.append(weights)

        expected_return, volatility = portfolio_performance(weights, mean_returns, covariance_matrix)
        sharpe_ratio = expected_return / volatility if volatility > 0 else 0.0

        results[0, i] = expected_return
        results[1, i] = volatility
        results[2, i] = sharpe_ratio

    return results, weights_record


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    num_assets = 4
    num_days = 1000
    daily_returns = rng.normal(loc=0.0005, scale=0.015, size=(num_days, num_assets))

    mean_returns = daily_returns.mean(axis=0) * 252
    covariance_matrix = np.cov(daily_returns, rowvar=False) * 252

    results, _ = simulate_random_portfolios(
        num_assets=num_assets,
        mean_returns=mean_returns,
        covariance_matrix=covariance_matrix,
        num_portfolios=5000,
        seed=42,
    )

    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(
        results[1, :],
        results[0, :],
        c=results[2, :],
        cmap="YlGnBu",
        marker="o",
        s=10,
        alpha=0.8,
    )
    plt.colorbar(scatter, label="Sharpe Ratio")
    plt.title("Portfolio Optimization: Efficient Frontier")
    plt.xlabel("Risk (Standard Deviation)")
    plt.ylabel("Expected Return")
    plt.show()
