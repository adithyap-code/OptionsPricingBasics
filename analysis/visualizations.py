
import matplotlib.pyplot as plt


def plot_pricing_comparison(results):
    """Plot Black-Scholes and Monte Carlo prices side by side."""

    labels = results["Option Type"]
    x = range(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        [i - width / 2 for i in x],
        results["Black-Scholes Price"],
        width,
        label="Black-Scholes"
    )

    ax.bar(
        [i + width / 2 for i in x],
        results["Monte Carlo Price"],
        width,
        label="Monte Carlo"
    )

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Option Price")
    ax.set_title("Option Pricing Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_convergence(results, bs_price, option_type):
    """Plot Monte Carlo price and standard error convergence."""

    simulations = results["Simulations"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(
        simulations,
        results["Monte Carlo Price"],
        marker="o",
        label="Monte Carlo"
    )

    axes[0].axhline(
        bs_price,
        linestyle="--",
        label="Black-Scholes"
    )

    axes[0].set_xscale("log")
    axes[0].set_xlabel("Number of Simulations")
    axes[0].set_ylabel("Option Price")
    axes[0].set_title(f"{option_type.capitalize()} Price Convergence")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(
        simulations,
        results["Standard Error"],
        marker="o",
        label="Monte Carlo Standard Error"
    )

    reference = (
        results["Standard Error"].iloc[0]
        * (simulations.iloc[0] / simulations) ** 0.5
    )

    axes[1].plot(
        simulations,
        reference,
        linestyle="--",
        label=r"$1/\sqrt{N}$ Reference"
    )

    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Number of Simulations")
    axes[1].set_ylabel("Standard Error")
    axes[1].set_title("Standard Error Convergence")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()


def plot_sensitivity(results, option_type):
    """Plot option price sensitivity to volatility, maturity and moneyness."""

    parameters = ["volatility", "maturity", "moneyness"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, parameter in zip(axes, parameters):

        subset = results[results["Parameter"] == parameter]

        ax.plot(
            subset["Value"],
            subset["Black-Scholes Price"],
            marker="o",
            label="Black-Scholes"
        )

        ax.plot(
            subset["Value"],
            subset["Monte Carlo Price"],
            marker="x",
            linestyle="--",
            label="Monte Carlo"
        )

        ax.set_xlabel(parameter.capitalize())
        ax.set_ylabel("Option Price")
        ax.set_title(f"Price vs {parameter.capitalize()}")
        ax.legend()
        ax.grid(True)

    fig.suptitle(f"{option_type.capitalize()} Sensitivity Analysis")
    plt.tight_layout()
    plt.show()
