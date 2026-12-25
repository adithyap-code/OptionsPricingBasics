
import pandas as pd

from config import MARKET, OPTION, MC
from models.black_scholes import black_scholes_price
from models.monte_carlo import monte_carlo_price


def compare_prices():
    """Compare Black-Scholes and Monte Carlo prices across option types."""

    results = []

    for option_type in OPTION.option_types:

        bs_price = black_scholes_price(
            S=MARKET.spot_price,
            K=OPTION.strike_price,
            T=OPTION.time_to_maturity,
            r=MARKET.risk_free_rate,
            sigma=OPTION.volatility,
            option_type=option_type,
            q=MARKET.dividend_yield
        )

        mc_result = monte_carlo_price(
            S=MARKET.spot_price,
            K=OPTION.strike_price,
            T=OPTION.time_to_maturity,
            r=MARKET.risk_free_rate,
            sigma=OPTION.volatility,
            option_type=option_type,
            q=MARKET.dividend_yield,
            n_simulations=MC.simulations,
            seed=MC.random_seed,
            antithetic=MC.antithetic_variates
        )

        mc_price = mc_result["price"]
        standard_error = mc_result["standard_error"]

        absolute_error = abs(mc_price - bs_price)
        percentage_error = (
            absolute_error / bs_price * 100
            if bs_price != 0 else float("nan")
        )

        error_in_standard_errors = (
            (mc_price - bs_price) / standard_error
            if standard_error > 0 else float("nan")
        )

        results.append({
            "Option Type": option_type.capitalize(),
            "Black-Scholes Price": bs_price,
            "Monte Carlo Price": mc_price,
            "Standard Error": standard_error,
            "Absolute Error": absolute_error,
            "Percentage Error (%)": percentage_error,
            "Error / Standard Error": error_in_standard_errors,
            "95% CI Lower": mc_result["confidence_interval"][0],
            "95% CI Upper": mc_result["confidence_interval"][1]
        })

    return pd.DataFrame(results)


if __name__ == "__main__":

    comparison = compare_prices()

    print("\nPRICING MODEL COMPARISON")
    print(comparison.to_string(index=False))

    comparison.to_csv(
        "pricing_accuracy.csv",
        index=False
    )

    print("\nResults saved to pricing_accuracy.csv")