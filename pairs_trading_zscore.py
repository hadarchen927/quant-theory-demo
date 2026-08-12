"""Pairs trading utilities: hedge ratio, spread, and z-score.

This module computes the OLS hedge ratio between two series X and Y and
returns the spread and its standardized z-score. Key formulas:

    OLS regression:  Y_t = alpha + beta X_t + epsilon_t
    hedge ratio = beta (OLS slope)
    spread S_t = Y_t - (alpha + beta X_t)
    z-score Z_t = (S_t - mean(S)) / sd(S)

Cointegration can be tested with the Engle-Granger two-step method; the
`statsmodels.tsa.stattools.coint` function performs this test returning
the t-statistic and p-value.
"""

import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint
import matplotlib.pyplot as plt


def compute_spread_and_zscore(spot_x, spot_y):
        """Estimate hedge ratio by OLS and compute spread + z-score.

        Returns (model, hedge_ratio, intercept, spread, z_score).
        """
        x_with_constant = sm.add_constant(spot_x)
        model = sm.OLS(spot_y, x_with_constant).fit()
        intercept = float(model.params.iloc[0])
        hedge_ratio = float(model.params.iloc[1])
        # Spread is the residual from the OLS regression: S_t = Y_t - (alpha + beta X_t)
        spread = spot_y - model.predict(x_with_constant)
        # Sample z-score (ddof=1 for unbiased std)
        z_score = (spread - spread.mean()) / spread.std(ddof=1)
        return model, hedge_ratio, intercept, spread, z_score


if __name__ == "__main__":
    np.random.seed(100)

    x = np.cumsum(np.random.normal(0, 1, 500)) + 50
    y = x + np.random.normal(0, 1.5, 500) + 10

    score, p_value, _ = coint(x, y)
    print(f"Cointegration P-Value: {p_value:.4f}")

    model, hedge_ratio, intercept, spread, z_score = compute_spread_and_zscore(x, y)
    print(f"Hedge Ratio: {hedge_ratio:.4f}")
    print(f"Intercept: {intercept:.4f}")

    plt.figure(figsize=(12, 6))
    plt.plot(z_score, label="Spread Z-Score")
    plt.axhline(2.0, color="red", linestyle="--", label="Short Spread (Sell Y, Buy X)")
    plt.axhline(-2.0, color="green", linestyle="--", label="Buy Spread (Buy Y, Sell X)")
    plt.axhline(0, color="black", linestyle="-")
    plt.title("Pairs Trading: Z-Score of Cointegrated Spread")
    plt.legend()
    plt.show()
