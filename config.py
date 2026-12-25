
"""
config.py

Central configuration for the Options Pricing Comparison project.

Models:
    1. Black-Scholes analytical pricing
    2. Monte Carlo numerical pricing

Contracts:
    European calls and puts
"""

from dataclasses import dataclass

# MARKET CONFIGURATION
@dataclass(frozen=True)
class MarketConfig:

    # Underlying asset
    ticker: str = "SPY"

    # Market assumptions
    spot_price: float = 600.0
    risk_free_rate: float = 0.04
    dividend_yield: float = 0.01

    # Annualization convention
    trading_days: int = 252


# OPTION CONFIGURATION
@dataclass(frozen=True)
class OptionConfig:

    #Contract specifications
    option_types: tuple = ("call", "put")

    #Strike price specifications
    strike_price: float = 600.0

    #Time to maturity (in years)
    time_to_maturity: float = 0.5

    #Annualized volatility
    volatility: float = 0.20


# MONTE CARLO CONFIGURATION
@dataclass(frozen=True)
class MonteCarloConfig:

    #Number of simulated paths
    simulations: int = 100_000

    #Random seed for reproducibility
    random_seed: int = 42

    #Enable variance reduction
    antithetic_variates: bool = True

    #Number of simulations for convergence analysis
    convergence_steps: tuple = (
        100,
        500,
        1_000,
        5_000,
        10_000,
        50_000,
        100_000
    )


# EXPERIMENT CONFIGURATION

@dataclass(frozen=True)
class ExperimentConfig:

    #Volatility range for sensitivity analysis
    volatility_range: tuple = (
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.40
    )

    #Moneyness range: K / S
    moneyness_range: tuple = (
        0.80,
        0.90,
        0.95,
        1.00,
        1.05,
        1.10,
        1.20
    )

    #Maturity range (years)
    maturity_range: tuple = (
        1 / 12,
        0.25,
        0.50,
        1.00,
        2.00
    )


# CONFIGURATION INSTANCES

MARKET = MarketConfig()
OPTION = OptionConfig()
MC = MonteCarloConfig()
EXPERIMENT = ExperimentConfig()

# BASIC CONFIGURATION VALIDATION

def validate_config():

    assert MARKET.spot_price > 0, "Spot price must be positive."
    assert OPTION.strike_price > 0, "Strike price must be positive."

    assert OPTION.time_to_maturity > 0, (
        "Time to maturity must be positive."
    )

    assert OPTION.volatility > 0, (
        "Volatility must be positive."
    )

    assert MC.simulations > 0, (
        "Number of simulations must be positive."
    )

    assert all(
        option_type in ("call", "put")
        for option_type in OPTION.option_types
    ), "Invalid option type."

    assert MARKET.trading_days > 0

    assert all(
        x > 0 for x in EXPERIMENT.maturity_range
    )

    assert all(
        x > 0 for x in EXPERIMENT.volatility_range
    )

    assert all(
        x > 0 for x in EXPERIMENT.moneyness_range
    )


if __name__ == "__main__":

    validate_config()

    print("Configuration validated successfully.")

    print("\nMarket configuration:")
    print(MARKET)

    print("\nOption configuration:")
    print(OPTION)

    print("\nMonte Carlo configuration:")
    print(MC)

    print("\nExperiment configuration:")
    print(EXPERIMENT)
