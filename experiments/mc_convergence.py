
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import MARKET, OPTION, MC
from models.black_scholes import black_scholes_price
from models.monte_carlo import monte_carlo_price
from analysis.visualizations import plot_convergence


def run_convergence_experiment(option_type="call"):
    """Evaluate Monte Carlo pricing accuracy across simulation counts."""

    bs_price = black_scholes_price(
        S=MARKET.spot_price,
        K=OPTION.strike_price,
        T=OPTION.time_to_maturity,
        r=MARKET.risk_free_rate,
        sigma=OPTION.volatility,
        option_type=option_type,
        q=MARKET.dividend_yield
    )

    results = []

    for n in MC.convergence_steps:

        mc_result = monte_carlo_price(
            S=MARKET.spot_price,
            K=OPTION.strike_price,
            T=OPTION.time_to_maturity,
            r=MARKET.risk_free_rate,
            sigma=OPTION.volatility,
            option_type=option_type,
            q=MARKET.dividend_yield,
            n_simulations=n,
            seed=MC.random_seed,
            antithetic=MC.antithetic_variates
        )

        mc_price = mc_result["price"]
        standard_error = mc_result["standard_error"]

        results.append({
            "Simulations": n,
            "Monte Carlo Price": mc_price,
            "Black-Scholes Price": bs_price,
            "Absolute Error": abs(mc_price - bs_price),
            "Percentage Error (%)": abs(mc_price - bs_price) / bs_price * 100,
            "Standard Error": standard_error,
            "CI Lower": mc_result["confidence_interval"][0],
            "CI Upper": mc_result["confidence_interval"][1],
            "CI Covers BS": (
                mc_result["confidence_interval"][0]
                <= bs_price
                <= mc_result["confidence_interval"][1]
            )
        })

    return pd.DataFrame(results), bs_price


if __name__ == "__main__":

    for option_type in OPTION.option_types:

        results, bs_price = run_convergence_experiment(option_type)

        print(f"\n{option_type.upper()} CONVERGENCE RESULTS")
        print(results.to_string(index=False))

        results.to_csv(
            f"mc_convergence_{option_type}.csv",
            index=False
        )

        plot_convergence(results, bs_price, option_type)