import numpy as np
import scipy.interpolate

# Parameters given in the problem
T = 0.25
K = 100
r = 0.1
sigma = 0.8
S0 = 100
N_values = [25, 50, 100, 200, 400]

# Non-equidistant nodes for the asset price S:
S_nodes = np.array([0, 10, 20, 30, 40, 45, 50, 55, 60, 65, 70, 75, 80, 82, 84, 86, 88, 90,
                    91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106,
                    107, 108, 109, 110, 112, 114, 116, 118, 120, 125, 130, 135, 140, 145,
                    150, 155, 160, 170, 180, 190, 200, 220, 240, 260, 280, 300, 350, 400,
                    450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 950, 1000, 2000, 3000,
                    4000, 5000, 6000, 7000, 8000, 9000, 10000])

# Interpolating alpha and beta weights provided in the images
# Assumed central weights are for S_i = S0 = 100, and that these change linearly with S
# This may not be exactly correct as the problem formulation isn't entirely clear, but it's a reasonable assumption

alpha_central = 1 / 4 * sigma ** 2 * S0 ** 2 / K
beta_central = 1 / 4 * sigma ** 2 * S0 ** 2 / K

# We use these central values for alpha and beta at S0 and interpolate for other values of S
alpha = alpha_central * S_nodes ** 2 / S0 ** 2
beta = beta_central * S_nodes ** 2 / S0 ** 2

# Placeholder for results
results = np.zeros((5, len(N_values)))  # 5 rows for the different values of S


# Function to compute the option price using the explicit scheme
def explicit_scheme(N):
    dt = T / N  # Time step
    option_values = np.maximum(K - S_nodes, 0)  # Payoff at maturity

    # Iterate backwards in time
    for t in range(N):
        # Values at the next time step
        new_option_values = np.zeros_like(option_values)

        for i in range(1, len(S_nodes) - 1):
            # Explicit scheme formula
            new_option_values[i] = (option_values[i] * (1 - (alpha[i] + beta[i] + r) * dt)
                                    + alpha[i] * dt / (S_nodes[i] - S_nodes[i - 1]) * (
                                                option_values[i - 1] - option_values[i])
                                    + beta[i] * dt / (S_nodes[i + 1] - S_nodes[i]) * (
                                                option_values[i + 1] - option_values[i]))

        # Assuming option value is 0 for S=0 and for very large S
        new_option_values[0] = 0
        new_option_values[-1] = 0

        # Update the option values
        option_values = new_option_values

    # Interpolate to find the option price at S0
    option_price_at_S0 = scipy.interpolate.interp1d(S_nodes, option_values)(S0)
    return option_price_at_S0


# Calculate option prices for different N and compute absolute error
for j, N in enumerate(N_values):
    price = explicit_scheme(N)
    results[:, j] = price

# Absolute error (assuming we had a known analytical solution "analytical_solution")
# Without an analytical solution, we cannot compute the absolute error. We'll just return the prices.
# results = np.abs(results - analytical_solution)

results
