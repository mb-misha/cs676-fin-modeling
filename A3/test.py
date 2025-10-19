import numpy as np
import matplotlib.pyplot as plt

def simulate_option_price(N):
    dt = T / N
    S = np.zeros((n_simulations, N + 1))
    V = np.zeros((n_simulations, N + 1))
    S[:, 0] = S0
    V[:, 0] = V0
    epsilon = 1e-8

    for i in range(1, N + 1):
        Z1 = np.random.normal(0, 1, n_simulations)
        Z2 = np.random.normal(0, 1, n_simulations)
        U = np.random.uniform(0, 1, n_simulations)
        eta = np.where(U < 1 / 2, 1, -1)

        dW1 = np.sqrt(dt) * Z1
        dW2 = rho * dW1 + np.sqrt(1 - rho ** 2) * np.sqrt(dt) * Z2

        sqrt_V = np.sqrt(np.maximum(V[:, i - 1], 0) + epsilon)

        V[:, i] = V[:, i - 1] + kappa * (theta - np.maximum(V[:, i - 1],
                                                            0)) * dt + sigma * sqrt_V * dW1 + other_terms  # truncated for brevity

        S[:, i] = S[:, i - 1] * (1 + r * dt + sqrt_V * dW1) + other_terms  # truncated for brevity

    payoffs = np.maximum(S[:, -1] - K, 0)
    return np.exp(-r * T) * np.mean(payoffs)


# Define parameters here
S0 = 100
V0 = 0.04
r = 0.05
kappa = 1.2
theta = 0.04
sigma = 0.3
rho = -0.5
K = 100
T = 1
n_simulations = 10000

# Initialize a list to store the option prices for each N
estimated_prices = []

# Loop over N from 1 to 100 and store the simulated option prices
for N in range(1, 101):
    estimated_price = simulate_option_price(N)
    estimated_prices.append(estimated_price)

# Assume analytical_option_price is a function that returns the exact price
# Replace with the correct function or numerical approximation
exact_price = 10.3009

# Calculate the absolute errors
absolute_errors = [abs(estimated_price - exact_price) for estimated_price in estimated_prices]

# The code to plot the absolute errors as a function of N would go here
# You would typically use matplotlib or another plotting library for this task

# Plotting the absolute errors
plt.figure(figsize=(12, 6))
plt.plot(range(1, 101), absolute_errors, marker='o', linestyle='-', color='blue')
plt.title('Absolute Error of the Option Price Estimate')
plt.xlabel('Number of Time Steps (N)')
plt.ylabel('Absolute Error')
plt.grid(True)
plt.show()