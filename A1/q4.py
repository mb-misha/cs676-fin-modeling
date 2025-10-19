import numpy as np

# Define the parameters for the simulation
N = 250  # number of time steps
r = 0.05  # risk-free interest rate
sigma = 0.25  # volatility
D = 0.1  # period the stock price must be above L
T = 1  # time to maturity
S0 = 100  # initial stock price
n = 100000  # number of simulations
K1 = 110  # strike price scenario i
L1 = 120  # barrier level scenario i
K2 = 120  # strike price scenario ii
L2 = 110  # barrier level scenario ii


# Function to simulate one path of the stock price
def simulate_stock_path(S0, r, sigma, T, N):
    dt = T / N  # time increment
    t = np.linspace(0, T, N + 1)  # time steps
    W = np.random.standard_normal(size=N)  # standard normal random variables
    W = np.cumsum(W) * np.sqrt(dt)  # Brownian motion
    X = (r - 0.5 * sigma ** 2) * t[1:] + sigma * W
    S = S0 * np.exp(X)
    S = np.insert(S, 0, S0)
    return S, t


# Function to calculate the payoff of the option
def calculate_payoff(S, K, L, r, T, D, N):
    dt = T / N
    time_above_L = 0
    has_activated = False

    for i in range(1, len(S)):
        if S[i - 1] < L and S[i] >= L:
            # An excursion started between t[i-1] and t[i]
            time_above_L += 0.5 * dt
        elif S[i - 1] >= L and S[i] >= L:
            # The stock price stays above L
            time_above_L += dt
            if time_above_L >= D:
                has_activated = True
                break
        elif S[i - 1] >= L and S[i] < L:
            # An excursion ended between t[i-1] and t[i]
            time_above_L += 0.5 * dt
        # If S[i-1] < L and S[i] < L, there is no excursion and nothing to add to the clock

    if has_activated:
        payoff = max(S[-1] - K, 0)
    else:
        payoff = 0

    return np.exp(-r * T) * payoff


# Monte Carlo simulation
def monte_carlo_simulation(S0, K, L, r, sigma, T, D, N, n):
    payoffs = []
    for _ in range(n):
        S, t = simulate_stock_path(S0, r, sigma, T, N)
        payoff = calculate_payoff(S, K, L, r, T, D, N)
        payoffs.append(payoff)
    payoffs = np.array(payoffs)
    mu_estimate = np.mean(payoffs)
    mu_std = np.std(payoffs)
    confidence_interval = (mu_estimate - 1.96 * mu_std / np.sqrt(n), mu_estimate + 1.96 * mu_std / np.sqrt(n))
    return mu_estimate, confidence_interval


# Scenario i
mu_estimate_i, confidence_interval_i = monte_carlo_simulation(S0, K1, L1, r, sigma, T, D, N, n)
# Scenario ii
mu_estimate_ii, confidence_interval_ii = monte_carlo_simulation(S0, K2, L2, r, sigma, T, D, N, n)

mu_estimate_i, confidence_interval_i, mu_estimate_ii, confidence_interval_ii
