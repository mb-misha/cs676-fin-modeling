import numpy as np


# Function to calculate the payoff for the Parisian option
def parisian(S0, sigma, r, K, T, N, Z, L, D):
    # Simulate the path,
    dt = T / N
    S = S0 * np.exp(np.cumsum((r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z, axis=1))

    # Check if barrier is hit for time D

    # a boolean mask where S > L
    barrier_hit_mask = S > L

    # a sliding window to count consecutive True values
    def count_consecutive_trues(bool_matrix, D):
        n, N = bool_matrix.shape
        consecutive_count = np.zeros_like(bool_matrix, dtype=int)
        for i in range(N):
            consecutive_count[:, i] = np.where(bool_matrix[:, i], consecutive_count[:, i - 1] + 1, 0)
        return consecutive_count >= D

    # Check if barrier is hit for time D
    barrier_hit_for_D = count_consecutive_trues(barrier_hit_mask, D)

    # Check if any row in barrier_hit_for_D has True, indicating barrier hit for at least D consecutive
    # timesteps
    barrier_hit = np.any(barrier_hit_for_D, axis=1).astype(int)

    # calculating the payoff
    payoff = barrier_hit * np.exp(-r * T) * np.maximum(S[:, -1] - K, 0)
    return payoff


def barrier(S0, sigma, r, K, T, N, Z, L):
    # Simulate the path,
    dt = T / N
    S = S0 * np.exp(np.cumsum((r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z, axis=1))

    # Check if barrier is hit
    barrier_hit = np.any(S > L, axis=1).astype(int)

    # calculating the payoff
    payoff = barrier_hit * np.exp(-r * T) * np.maximum(S[:, -1] - K, 0)
    return payoff


# Function to estimate beta using pilot simulations
def estimate_beta(S0, sigma, r, K, T, N, npil, L, D):
    Z = np.random.randn(npil, N)
    parisian_payoff = parisian(S0, sigma, r, K, T, N, Z, L, D)
    barrier_payoff = barrier(S0, sigma, r, K, T, N, Z, L)
    covariance = np.cov(parisian_payoff, barrier_payoff)[0][1]
    variance = np.var(barrier_payoff)
    beta = covariance / variance
    return beta


def simulate_parisian(S0, sigma, r, K, T, N, n, L, D, beta):
    Z = np.random.randn(n, N)
    parisian_payoff = parisian(S0, sigma, r, K, T, N, Z, L, D)
    barrier_payoff = barrier(S0, sigma, r, K, T, N, Z, L)

    # Control Variates
    control_adjusted_payoff = parisian_payoff - beta * (barrier_payoff - np.mean(barrier_payoff))
    mu_control = np.mean(control_adjusted_payoff)
    se_control = np.std(control_adjusted_payoff) / np.sqrt(n)
    ci_control = (mu_control - 1.96 * se_control, mu_control + 1.96 * se_control)
    print(ci_control)



def main():
    # Set up the given parameters
    S0 = 100  # Initial stock price
    K = 110  # Strike price
    r = 0.05  # Risk-free interest rate
    sigma = 0.25  # Volatility
    T = 1  # Time to maturity
    N = 250  # Number of time steps
    n = 10 ** 5  # Number of simulations
    npil = 100  # Number of pilot simulations
    L = 120
    D = 5

    beta = estimate_beta(S0, sigma, r, K, T, N, npil, L, D)
    simulate_parisian(S0, sigma, r, K, T, N, n, L, D, beta)


if __name__ == '__main__':
    main()
