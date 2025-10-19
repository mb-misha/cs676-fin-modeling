import numpy as np


def parisian(S0, sigma, r, K, T, N, Z, L, D):
    # Simulate the path
    dt = T / N
    S = S0 * np.exp(np.cumsum((r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z, axis=1))

    n_paths = S.shape[0]
    has_activated_array = np.zeros(n_paths, dtype=bool)

    for path_index in range(n_paths):
        time_above_L = 0
        has_activated = False
        for i in range(1, N):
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
            if S[path_index, i] < L:
                time_above_L = 0

        has_activated_array[path_index] = has_activated

    # calculating the payoff
    payoff = has_activated_array.astype(int) * np.exp(-r * T) * np.maximum(S[:, -1] - K, 0)
    return payoff
