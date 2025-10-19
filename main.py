import numpy as np
import matplotlib.pyplot as plt
import tqdm
# Parameters
sigma = 0.15
r = 0.05
T = 1
S0 = 1
K1 = 0.9
mu_u = 3.04
mu_d = 3.08
p_u = 0.34
lambda_ = 0.1
N = 1000
n = 50000
kappa = ((p_u * mu_u) / (mu_u - 1)) + (((1 - p_u) * mu_d) / (mu_d + 1)) - 1


# Function to calculate the option payoff
def calculate_payoff(S, K1, K2, K3):
    if S <= K1 or S > K3:
        return 0
    elif K1 < S <= K2:
        return S - K1
    elif K2 < S <= K3:
        return K3 - S


def simulate(K1, S0):
    K3 = 2 * S0 - K1
    K2 = (K1 + K3) / 2
    # Simulation
    dt = T / N
    option_payoffs = []
    for i in tqdm.tqdm(range(n)):
        S = S0
        for j in range(N):
            U = np.random.uniform(0, 1)
            dN = 1 if U <= lambda_ * dt else 0

            U1 = np.random.uniform(0, 1)
            if U1 <= p_u:
                J = -np.log(1 - U1 / p_u) / mu_u
            else:
                J = np.log(1 - (U1 - p_u) / (1 - p_u)) / mu_d

            Z = np.random.normal(0, 1)

            S *= (1 + (r - lambda_ * kappa) * dt + sigma * np.sqrt(dt) * Z + (J - 1) * dN)
        payoff = calculate_payoff(S, K1, K2, K3)
        discounted_payoff = payoff * np.exp(-r * T)
        option_payoffs.append(discounted_payoff)
    return np.array(option_payoffs).mean()


# Running the simulation for different K1 values
K1_values = np.arange(0.6, 0.91, 0.05)
option_prices = []

for K1 in K1_values:
    price = simulate(K1, S0)
    option_prices.append(price)

# Plot the results
plt.figure(figsize=(10, 5))
plt.plot((2 * S0 - K1_values - K1_values) / 2, option_prices, 'o-')
plt.title('Option Price vs. (K3 - K1)/2')
plt.xlabel('(K3 - K1)/2')
plt.ylabel('Option Price')
plt.grid(True)
plt.show()

