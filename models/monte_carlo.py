
import numpy as np


def simulate_terminal_prices(S, T, r, q, sigma, n_simulations, seed=None,
                              antithetic=True):
    """Simulate terminal underlying prices under risk-neutral GBM."""
    if S <= 0 or T <= 0 or sigma <= 0:
        raise ValueError("S, T and sigma must be positive.")

    if n_simulations <= 1:
        raise ValueError("At least two simulations are required.")

    rng = np.random.default_rng(seed)

    if antithetic:
        n_pairs = n_simulations // 2
        z = rng.standard_normal(n_pairs)
        z = np.concatenate((z, -z))

        if n_simulations % 2:
            z = np.append(z, rng.standard_normal())

    else:
        z = rng.standard_normal(n_simulations)

    drift = (r - q - 0.5 * sigma**2) * T
    diffusion = sigma * np.sqrt(T) * z

    terminal_prices = S * np.exp(drift + diffusion)

    return terminal_prices


def monte_carlo_price(S, K, T, r, sigma, option_type="call", q=0.0,
                      n_simulations=100_000, seed=42, antithetic=True):
    """Estimate a European option price using Monte Carlo simulation."""
    if K <= 0:
        raise ValueError("Strike price must be positive.")

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")

    terminal_prices = simulate_terminal_prices(
        S, T, r, q, sigma, n_simulations, seed, antithetic
    )

    if option_type == "call":
        payoffs = np.maximum(terminal_prices - K, 0)
    else:
        payoffs = np.maximum(K - terminal_prices, 0)

    discounted_payoffs = np.exp(-r * T) * payoffs

    if antithetic:
        n_pairs = n_simulations // 2
        pair_payoffs = (
            discounted_payoffs[:n_pairs]
            + discounted_payoffs[n_pairs:2 * n_pairs]
        ) / 2

        estimates = pair_payoffs

        if n_simulations % 2:
            estimates = np.append(
                estimates,
                discounted_payoffs[-1]
            )

    else:
        estimates = discounted_payoffs

    price = np.mean(discounted_payoffs)
    standard_error = np.std(estimates, ddof=1) / np.sqrt(len(estimates))

    return {
        "price": float(price),
        "standard_error": float(standard_error),
        "confidence_interval": (
            float(price - 1.96 * standard_error),
            float(price + 1.96 * standard_error)
        ),
        "simulations": n_simulations
    }


if __name__ == "__main__":
    S = 600
    K = 600
    T = 0.5
    r = 0.04
    q = 0.01
    sigma = 0.20

    for option_type in ("call", "put"):
        result = monte_carlo_price(
            S, K, T, r, sigma,
            option_type=option_type,
            q=q,
            n_simulations=100_000,
            seed=42,
            antithetic=True
        )

        print(f"\n{option_type.upper()} OPTION")
        print(f"Monte Carlo Price: {result['price']:.4f}")
        print(f"Standard Error: {result['standard_error']:.6f}")
        print(f"95% Confidence Interval: {result['confidence_interval']}")