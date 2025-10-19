import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

S0 = 100
V0 = 0.04
r = 0.05
kappa = 1.2
theta = 0.04
sigma = 0.3
rho = -0.5
sigma_1 = rho * sigma
sigma_2 = np.sqrt(
    sigma ** 2 - sigma_1 ** 2
)
K = 100
T = 1
n = 10000
Ns = np.arange(1, 6)


def simulate_first_order(N):
    delta_t = T / N
    V_res = []
    S_res = []
    for j in range(n):
        S_path = [S0]
        V_path = [V0]

        for i in range(N):
            Z1 = np.random.normal(0, 1)
            Z2 = np.random.normal(0, 1)

            delta_W1 = np.sqrt(delta_t) * Z1
            delta_W2 = np.sqrt(delta_t) * Z2

            U = np.random.uniform(0, 1)
            if U <= 1 / 2:
                xi = delta_t
            else:
                xi = -delta_t

            S_curr = S_path[-1]
            V_curr = V_path[-1]
            S_next = S_curr * (1 + r * delta_t + np.sqrt(V_curr) * delta_W1)

            V_next = V_curr + kappa * (theta - V_curr) * delta_t + np.sqrt(V_curr) * (
                        sigma_1 * delta_W1 + sigma_2 * delta_W2)

            S_path.append(S_next)
            V_path.append(np.abs(V_next))
        V_res.append(V_path[-1])
        S_res.append(S_path[-1])
    V_est = np.array(V_res).mean()
    S_est = np.array(S_res).mean()
    payoff = max(S_est - K, 0) * np.exp(-r * T)
    return V_est, S_est, payoff


def simulate_second_order(N):
    delta_t = T / N
    V_res = []
    S_res = []
    for j in range(n):
        S_path = [S0]
        V_path = [V0]

        for i in range(N):
            Z1 = np.random.normal(0, 1)
            Z2 = np.random.normal(0, 1)

            delta_W1 = np.sqrt(delta_t) * Z1
            delta_W2 = np.sqrt(delta_t) * Z2

            U = np.random.uniform(0, 1)
            if U <= 1 / 2:
                xi = delta_t
            else:
                xi = -delta_t

            S_curr = S_path[-1]
            V_curr = V_path[-1]
            S_next = S_curr * (1 + r * delta_t + np.sqrt(V_curr) * delta_W1) + (1 / 2) * (r**2) * S_curr * (delta_t ** 2) + \
                     ((r + (sigma_1 - kappa) / 4) * S_curr * np.sqrt(V_curr) + (
                             (kappa * theta) / 4 - (sigma ** 2) / 16) * S_curr / np.sqrt(
                         V_curr)) * delta_W1 * delta_t + \
                     (1 / 2) * S_curr * (V_curr + sigma_1 / 2) * (delta_W1 ** 2 - delta_t) + (
                             1 / 4) * sigma_2 * S_curr * (delta_W1 * delta_W2 + xi)

            V_next = kappa * theta * delta_t + (1 - kappa * delta_t) * V_curr + np.sqrt(V_curr) * (
                    sigma_1 * delta_W1 + sigma_2 * delta_W2) - (1 / 2) * (kappa ** 2) * (
                             theta - V_curr) * delta_t ** 2 + \
                     (((kappa * theta) / 4 - (sigma ** 2) / 16) * (1 / np.sqrt(V_curr)) - (3 * kappa / 2) * np.sqrt(
                         V_curr)) * (sigma_1 * delta_W1 + sigma_2 * delta_W2) * delta_t + \
                     (1 / 4) * (sigma_1 ** 2) * (delta_W1 ** 2 - delta_t) + (1 / 4) * (sigma_2 ** 2) * (
                             delta_W2 ** 2 - delta_t) + (1 / 2) * sigma_1 * sigma_2 * delta_W1 * delta_W2

            S_path.append(S_next)
            V_path.append(np.abs(V_next))
        V_res.append(V_path[-1])
        S_res.append(S_path[-1])
    V_est = np.array(V_res).mean()
    S_est = np.array(S_res).mean()
    payoff = max(S_est - K, 0) * np.exp(-r * T)
    return V_est, S_est, payoff


S_values = []
V_values = []
payoff_values = []

for N in tqdm(Ns):
    V_hat, S_hat, payoff = simulate_second_order(N)
    V_values.append(V_hat)
    S_values.append(S_hat)
    payoff_values.append(payoff)

# Plotting
# Creating plots
fig, axs = plt.subplots(3, 1, figsize=(10, 15))

# S_values
axs[0].plot(Ns, S_values, 'o-', color='blue', label='S_hat')
axs[0].set_title('S_hat vs. N')
axs[0].set_xlabel('N')
axs[0].set_ylabel('S_hat')
axs[0].grid(True)
axs[0].legend()

# V_values
axs[1].plot(Ns, V_values, 's-', color='red', label='V_hat')
axs[1].set_title('V_hat vs. N')
axs[1].set_xlabel('N')
axs[1].set_ylabel('V_hat')
axs[1].grid(True)
axs[1].legend()

# payoff_values
axs[2].plot(Ns, payoff_values, '^-', color='green', label='Payoff')
axs[2].set_title('Payoff vs. N')
axs[2].set_xlabel('N')
axs[2].set_ylabel('Payoff')
axs[2].grid(True)
axs[2].legend()

plt.tight_layout()
plt.show()



S_values = []
V_values = []
payoff_values = []

for N in tqdm(Ns):
    V_hat, S_hat, payoff = simulate_first_order(N)
    V_values.append(V_hat)
    S_values.append(S_hat)
    payoff_values.append(payoff)

# Plotting
# Creating plots
fig, axs = plt.subplots(3, 1, figsize=(10, 15))

# S_values
axs[0].plot(Ns, S_values, 'o-', color='blue', label='S_hat')
axs[0].set_title('S_hat vs. N')
axs[0].set_xlabel('N')
axs[0].set_ylabel('S_hat')
axs[0].grid(True)
axs[0].legend()

# V_values
axs[1].plot(Ns, V_values, 's-', color='red', label='V_hat')
axs[1].set_title('V_hat vs. N')
axs[1].set_xlabel('N')
axs[1].set_ylabel('V_hat')
axs[1].grid(True)
axs[1].legend()

# payoff_values
axs[2].plot(Ns, payoff_values, '^-', color='green', label='Payoff')
axs[2].set_title('Payoff vs. N')
axs[2].set_xlabel('N')
axs[2].set_ylabel('Payoff')
axs[2].grid(True)
axs[2].legend()

plt.tight_layout()
plt.show()