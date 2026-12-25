
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import MARKET, OPTION, MC, EXPERIMENT
from models.black_scholes import black_scholes_price
from models.monte_carlo import monte_carlo_price
from analysis.visualizations import plot_sensitivity


def run_sensitivity_experiment(option_type="call"):
    """Calculate option prices across volatility, maturity and moneyness."""

    results = []

    experiments = {
        "volatility": EXPERIMENT.volatility_range,
        "maturity": EXPERIMENT.maturity_range,
        "moneyness": EXPERIMENT.moneyness_range
    }

    for parameter, values in experiments.items():

        for value in values:

            S = MARKET.spot_price
            K = OPTION.strike_price
            T = OPTION.time_to_maturity
            sigma = OPTION.volatility

            if parameter == "volatility":
                sigma = value

            elif parameter == "maturity":
                T = value

            elif parameter == "moneyness":
                K = S * value

            bs_price = black_scholes_price(
                S, K, T,
                MARKET.risk_free_rate,
                sigma,
                option_type,
                MARKET.dividend_yield
            )

            mc_result = monte_carlo_price(
                S, K, T,
                MARKET.risk_free_rate,
                sigma,
                option_type,
                MARKET.dividend_yield,
                MC.simulations,
                MC.random_seed,
                MC.antithetic_variates
            )

            mc_price = mc_result["price"]

            results.append({
                "Parameter": parameter,
                "Value": value,
                "Black-Scholes Price": bs_price,
                "Monte Carlo Price": mc_price,
                "Absolute Error": abs(mc_price - bs_price),
                "Standard Error": mc_result["standard_error"]
            })

    return pd.DataFrame(results)

if __name__ == "__main__":

    for option_type in OPTION.option_types:

        results = run_sensitivity_experiment(option_type)

        print(f"\n{option_type.upper()} SENSITIVITY RESULTS")
        print(results.to_string(index=False))

        results.to_csv(
            f"sensitivity_{option_type}.csv",
            index=False
        )

        plot_sensitivity(results, option_type)