
from pathlib import Path

from config import validate_config
from experiments.pricing_accuracy import compare_prices
from experiments.mc_convergence import run_convergence_experiment
from experiments.sensitivity_analysis import run_sensitivity_experiment

from analysis.visualizations import (
    plot_pricing_comparison,
    plot_convergence,
    plot_sensitivity
)


OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)


def run_pricing_accuracy():
    """Run and save the pricing comparison experiment."""

    results = compare_prices()

    print("\nPRICING ACCURACY")
    print(results.to_string(index=False))

    results.to_csv(OUTPUT_DIR / "pricing_accuracy.csv", index=False)

    plot_pricing_comparison(results)


def run_mc_convergence():
    """Run and save Monte Carlo convergence experiments."""

    for option_type in ("call", "put"):

        results, bs_price = run_convergence_experiment(option_type)

        print(f"\n{option_type.upper()} CONVERGENCE")
        print(results.to_string(index=False))

        results.to_csv(
            OUTPUT_DIR / f"mc_convergence_{option_type}.csv",
            index=False
        )

        plot_convergence(results, bs_price, option_type)


def run_sensitivity_analysis():
    """Run and save option sensitivity experiments."""

    for option_type in ("call", "put"):

        results = run_sensitivity_experiment(option_type)

        print(f"\n{option_type.upper()} SENSITIVITY")
        print(results.to_string(index=False))

        results.to_csv(
            OUTPUT_DIR / f"sensitivity_{option_type}.csv",
            index=False
        )

        plot_sensitivity(results, option_type)


def main():
    """Execute the complete options pricing analysis."""

    validate_config()

    print("=" * 55)
    print("OPTIONS PRICING COMPARISON")
    print("=" * 55)

    run_pricing_accuracy()
    run_mc_convergence()
    run_sensitivity_analysis()

    print("\nAll experiments completed.")
    print(f"Results saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
