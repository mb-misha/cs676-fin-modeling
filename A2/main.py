import numpy as np


# Function to simulate one path of the stock price
def simulate_stock_path(S0, r, sigma, T, N):
    dt = T / N  # time increment
    t = np.linspace(0, T, N + 1)  # time steps
    W = np.random.standard_normal(size=N)  # standard normal random variables
    W = np.cumsum(W) * np.sqrt(dt)  # Brownian motion
    X = (r - 0.5 * sigma ** 2) * t[1:] + sigma * W
    S = S0 * np.exp(X)
    S = np.insert(S, 0, S0)
    return S


# Function to calculate the payoff of the option
def parisian(S, K, L, r, T, D, N):
    dt = T / N
    time_above_L = 0
    has_activated = False

    for i in range(1, len(S)):
        if S[i - 1] < L <= S[i]:
            # An excursion started between t[i-1] and t[i]
            time_above_L += 0.5 * dt
        elif S[i - 1] >= L and S[i] >= L:
            # The stock price stays above L
            time_above_L += dt
            if time_above_L >= D:
                has_activated = True
                break
        elif S[i - 1] >= L > S[i]:
            # An excursion ended between t[i-1] and t[i]
            time_above_L += 0.5 * dt
        # If S[i-1] < L and S[i] < L, there is no excursion and nothing to add to the clock

    if has_activated:
        payoff = max(S[-1] - K, 0)
    else:
        payoff = 0

    return np.exp(-r * T) * payoff


def barrier(S, K, L, r, T):
    has_activated = False
    for i in range(1, len(S)):
        if S[i] >= L:
            has_activated = True
            break
    if has_activated:
        payoff = max(S[-1] - K, 0)
    else:
        payoff = 0

    return np.exp(-r * T) * payoff


# Monte Carlo simulation
def monte_carlo_simulation(S0, K, L, r, sigma, T, D, N, n):
    parisian_payoffs = []
    barrier_payoffs = []
    for _ in range(n):
        S_parisian = simulate_stock_path(S0, r, sigma, T, N)
        payoff = parisian(S_parisian, K, L, r, T, D, N)
        parisian_payoffs.append(payoff)

        S_barrier = simulate_stock_path(S0, r, sigma, T, N)
        payoff = barrier(S_barrier, K, L, r, T)
        barrier_payoffs.append(payoff)


    parisian_payoffs = np.array(parisian_payoffs)
    mu_estimate = np.mean(parisian_payoffs)
    mu_std = np.std(parisian_payoffs)
    confidence_interval = (mu_estimate - 1.96 * mu_std / np.sqrt(n), mu_estimate + 1.96 * mu_std / np.sqrt(n))
    return mu_estimate, confidence_interval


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
