import numpy as np


# Function to calculate the payoff for the Parisian option
def parisian(S0, sigma, r, K, T, N, Z, L, D):
    # Simulate the path
    dt = T / N
    S = S0 * np.exp(np.cumsum((r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z, axis=1))

    n_paths = S.shape[0]
    has_activated_array = np.zeros(n_paths, dtype=bool)

    for path_index in range(n_paths):
        time_above_L = 0
        has_activated = False
        for i in range(N):  # Adjusted to start from 0
            if i > 0:  # Ensure we don't compare the first element with itself
                if S[path_index, i - 1] < L and S[path_index, i] >= L:
                    # An excursion started between t[i-1] and t[i]
                    time_above_L += 0.5 * dt
                elif S[path_index, i - 1] >= L and S[path_index, i] >= L:
                    # The stock price stays above L
                    time_above_L += dt
                    if time_above_L >= D:
                        has_activated = True
                        break
                elif S[path_index, i - 1] >= L and S[path_index, i] < L:
                    # An excursion ended between t[i-1] and t[i]
                    time_above_L += 0.5 * dt

            # Reset time_above_L if stock goes below L
            if i > 0 and S[path_index, i] < L:
                time_above_L = 0

        has_activated_array[path_index] = has_activated

    # calculating the payoff
    payoff = has_activated_array.astype(int) * np.exp(-r * T) * np.maximum(S[:, -1] - K, 0)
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
    D = 0.1

    beta = estimate_beta(S0, sigma, r, K, T, N, npil, L, D)
    simulate_parisian(S0, sigma, r, K, T, N, n, L, D, beta)


if __name__ == '__main__':
    main()
