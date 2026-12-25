
import numpy as np

from scipy.stats import norm
from scipy.optimize import brentq


def _validate_inputs(S, K, T, sigma):
    """Validate Black-Scholes inputs."""
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        raise ValueError("S, K, T and sigma must be positive.")


def _calculate_d1_d2(S, K, T, r, sigma, q=0.0):
    """Calculate the intermediate Black-Scholes variables."""
    d1 = (
        np.log(S / K)
        + (r - q + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    return d1, d2


def black_scholes_price(S, K, T, r, sigma, option_type="call", q=0.0):
    """Calculate the theoretical price of a European call or put."""
    _validate_inputs(S, K, T, sigma)

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")

    d1, d2 = _calculate_d1_d2(S, K, T, r, sigma, q)

    if option_type == "call":
        price = (
            S * np.exp(-q * T) * norm.cdf(d1)
            - K * np.exp(-r * T) * norm.cdf(d2)
        )
    else:
        price = (
            K * np.exp(-r * T) * norm.cdf(-d2)
            - S * np.exp(-q * T) * norm.cdf(-d1)
        )

    return float(price)


def calculate_greeks(S, K, T, r, sigma, option_type="call", q=0.0):
    """Calculate Delta, Gamma, Vega, Theta and Rho."""
    _validate_inputs(S, K, T, sigma)

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")

    d1, d2 = _calculate_d1_d2(S, K, T, r, sigma, q)

    discount_spot = np.exp(-q * T)
    discount_strike = np.exp(-r * T)

    if option_type == "call":
        delta = discount_spot * norm.cdf(d1)
    else:
        delta = discount_spot * (norm.cdf(d1) - 1)

    gamma = (
        discount_spot * norm.pdf(d1)
        / (S * sigma * np.sqrt(T))
    )

    vega = (
        S * discount_spot * norm.pdf(d1) * np.sqrt(T)
    ) / 100

    common_theta = (
        -S * discount_spot * norm.pdf(d1) * sigma
        / (2 * np.sqrt(T))
    )

    if option_type == "call":
        theta = (
            common_theta
            - r * K * discount_strike * norm.cdf(d2)
            + q * S * discount_spot * norm.cdf(d1)
        )

        rho = (
            K * T * discount_strike * norm.cdf(d2)
        ) / 100

    else:
        theta = (
            common_theta
            + r * K * discount_strike * norm.cdf(-d2)
            - q * S * discount_spot * norm.cdf(-d1)
        )

        rho = (
            -K * T * discount_strike * norm.cdf(-d2)
        ) / 100

    theta /= 365

    return {
        "delta": float(delta),
        "gamma": float(gamma),
        "vega": float(vega),
        "theta": float(theta),
        "rho": float(rho)
    }


def implied_volatility(market_price, S, K, T, r, option_type="call", q=0.0):
    """Estimate implied volatility from a European option's market price."""
    if market_price < 0:
        raise ValueError("Market price cannot be negative.")

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")

    if S <= 0 or K <= 0 or T <= 0:
        raise ValueError("S, K and T must be positive.")

    discounted_spot = S * np.exp(-q * T)
    discounted_strike = K * np.exp(-r * T)

    if option_type == "call":
        lower_bound = max(discounted_spot - discounted_strike, 0)
        upper_bound = discounted_spot
    else:
        lower_bound = max(discounted_strike - discounted_spot, 0)
        upper_bound = discounted_strike

    if not (lower_bound <= market_price < upper_bound):
        raise ValueError("Market price is outside valid Black-Scholes bounds.")

    def objective(sigma):
        return (
            black_scholes_price(S, K, T, r, sigma, option_type, q)
            - market_price
        )

    try:
        return float(brentq(objective, 1e-6, 5.0, xtol=1e-10))
    except ValueError as error:
        raise ValueError(
            "Could not find implied volatility within the search interval."
        ) from error


if __name__ == "__main__":
    S = 600
    K = 600
    T = 0.5
    r = 0.04
    q = 0.01
    sigma = 0.20

    for option_type in ("call", "put"):
        price = black_scholes_price(
            S, K, T, r, sigma, option_type, q
        )

        greeks = calculate_greeks(
            S, K, T, r, sigma, option_type, q
        )

        recovered_volatility = implied_volatility(
            price, S, K, T, r, option_type, q
        )

        print(f"\n{option_type.upper()} OPTION")
        print(f"Price: {price:.4f}")

        for greek, value in greeks.items():
            print(f"{greek.capitalize()}: {value:.6f}")

        print(f"Recovered volatility: {recovered_volatility:.6f}")