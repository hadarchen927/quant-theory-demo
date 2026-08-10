import numpy as np
from scipy.stats import norm


def black_scholes_call(spot_price, strike_price, time_to_maturity, risk_free_rate, volatility):
    """Return the European call price under the Black-Scholes model."""
    if time_to_maturity <= 0:
        return max(spot_price - strike_price, 0.0)
    if volatility <= 0:
        discounted_strike = strike_price * np.exp(-risk_free_rate * time_to_maturity)
        return max(spot_price - discounted_strike, 0.0)

    sqrt_t = np.sqrt(time_to_maturity)
    d1 = (
        np.log(spot_price / strike_price)
        + (risk_free_rate + 0.5 * volatility**2) * time_to_maturity
    ) / (volatility * sqrt_t)
    d2 = d1 - volatility * sqrt_t

    call_price = spot_price * norm.cdf(d1) - strike_price * np.exp(
        -risk_free_rate * time_to_maturity
    ) * norm.cdf(d2)
    return float(call_price)


def black_scholes_put(spot_price, strike_price, time_to_maturity, risk_free_rate, volatility):
    """Return the European put price under the Black-Scholes model."""
    if time_to_maturity <= 0:
        return max(strike_price - spot_price, 0.0)
    if volatility <= 0:
        discounted_strike = strike_price * np.exp(-risk_free_rate * time_to_maturity)
        return max(discounted_strike - spot_price, 0.0)

    sqrt_t = np.sqrt(time_to_maturity)
    d1 = (
        np.log(spot_price / strike_price)
        + (risk_free_rate + 0.5 * volatility**2) * time_to_maturity
    ) / (volatility * sqrt_t)
    d2 = d1 - volatility * sqrt_t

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
