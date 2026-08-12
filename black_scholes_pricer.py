"""Black-Scholes pricer utilities.

This module provides functions to compute European call and put prices
under the Black-Scholes model.

Formulas:
    Let S0 be the current spot price, K the strike price, r the risk-free
    rate, T the time to maturity, and sigma the volatility.

    d1 = (ln(S0/K) + (r + 0.5 * sigma^2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)

    Call price:  C = S0 * N(d1) - K * e^{-r T} * N(d2)
    Put price:   P = K * e^{-r T} * N(-d2) - S0 * N(-d1)

    where N(x) is the cumulative distribution function of a standard
    normal distribution.
"""

import numpy as np
from scipy.stats import norm


def black_scholes_call(spot_price, strike_price, time_to_maturity, risk_free_rate, volatility):
    """Return the European call price under the Black-Scholes model."""
    # Handle immediate expiry: option value is its intrinsic value.
    if time_to_maturity <= 0:
        return max(spot_price - strike_price, 0.0)

    # Handle zero volatility as a deterministic payoff discounted to present.
    # If sigma == 0 then the underlying moves deterministically under
    # the risk-free rate; the call's value reduces to max(S0 - K e^{-rT}, 0).
    if volatility <= 0:
        discounted_strike = strike_price * np.exp(-risk_free_rate * time_to_maturity)
        return max(spot_price - discounted_strike, 0.0)

    # Standard Black-Scholes d1/d2 calculation
    sqrt_t = np.sqrt(time_to_maturity)
    d1 = (
        np.log(spot_price / strike_price)
        + (risk_free_rate + 0.5 * volatility**2) * time_to_maturity
    ) / (volatility * sqrt_t)
    d2 = d1 - volatility * sqrt_t

    # Call price formula: C = S0 * N(d1) - K e^{-rT} * N(d2)
    call_price = spot_price * norm.cdf(d1) - strike_price * np.exp(
        -risk_free_rate * time_to_maturity
    ) * norm.cdf(d2)
    return float(call_price)


def black_scholes_put(spot_price, strike_price, time_to_maturity, risk_free_rate, volatility):
    """Return the European put price under the Black-Scholes model."""
    # Immediate expiry: intrinsic value of the put
    if time_to_maturity <= 0:
        return max(strike_price - spot_price, 0.0)

    # Zero volatility: deterministic payoff discounted to present.
    if volatility <= 0:
        discounted_strike = strike_price * np.exp(-risk_free_rate * time_to_maturity)
        return max(discounted_strike - spot_price, 0.0)

    # Compute d1 and d2 (same as for calls)
    sqrt_t = np.sqrt(time_to_maturity)
    d1 = (
        np.log(spot_price / strike_price)
        + (risk_free_rate + 0.5 * volatility**2) * time_to_maturity
    ) / (volatility * sqrt_t)
    d2 = d1 - volatility * sqrt_t

    # Put price formula: P = K e^{-rT} * N(-d2) - S0 * N(-d1)
    put_price = strike_price * np.exp(-risk_free_rate * time_to_maturity) * norm.cdf(-d2) - spot_price * norm.cdf(-d1)
    return float(put_price)


if __name__ == "__main__":
    current_stock_price = 150.0
    strike_price = 155.0
    time_to_maturity = 0.5
    risk_free_rate = 0.05
    volatility = 0.25

    fair_value = black_scholes_call(
        current_stock_price,
        strike_price,
        time_to_maturity,
        risk_free_rate,
        volatility,
    )
    print(f"The fair value of the European Call Option is: ${fair_value:.2f}")
