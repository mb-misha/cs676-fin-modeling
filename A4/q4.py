import numpy as np
from scipy.stats import norm
from scipy.linalg import solve
import pandas as pd
import matplotlib.pyplot as plt

T = 0.25
K = 100
r = 0.1
sigma = 0.8
S0 = 100

S = np.concatenate([
    np.arange(0, 40, 10),
    np.arange(40, 80, 5),
    np.arange(80, 90, 2),
    np.arange(90, 110, 1),
    np.arange(110, 120, 2),
    np.arange(120, 160, 5),
    np.arange(160, 200, 10),
    np.arange(200, 300, 20),
    np.arange(300, 1000, 50),
    np.arange(1000, 10001, 1000),
])
M = len(S)


def BS_Put(S, K, tau, r, sigma):
    d1 = (np.log(S / K) + tau * (r + (1 / 2) * sigma ** 2)) / (sigma * np.sqrt(tau))
    d2 = d1 - (sigma * np.sqrt(tau))

    return K * np.exp(-r * tau) * norm.cdf(-d2) - S * norm.cdf(-d1)


def alpha_central(i):
    return (sigma ** 2 * S[i] ** 2) / ((S[i] - S[i - 1]) * (S[i + 1] - S[i - 1])) - r * S[i] / (S[i + 1] - S[i - 1])


def beta_central(i):
    return (sigma ** 2 * S[i] ** 2) / ((S[i + 1] - S[i]) * (S[i + 1] - S[i - 1])) + r * S[i] / (S[i + 1] - S[i - 1])


def alpha_forward(i):
    return (sigma ** 2 * S[i] ** 2) / ((S[i] - S[i - 1]) * (S[i + 1] - S[i - 1]))


def beta_forward(i):
    return (sigma ** 2 * S[i] ** 2) / ((S[i + 1] - S[i]) * (S[i + 1] - S[i - 1])) + r * S[i] / (S[i + 1] - S[i])


def alpha_backward(i):
    return (sigma ** 2 * S[i] ** 2) / ((S[i] - S[i - 1]) * (S[i + 1] - S[i - 1])) - r * S[i] / (S[i] - S[i - 1])


def beta_backward(i):
    return (sigma ** 2 * S[i] ** 2) / ((S[i + 1] - S[i]) * (S[i + 1] - S[i - 1]))


def preprocessing(i):
    alpha_f = alpha_forward(i)
    beta_f = beta_forward(i)

    if alpha_f >= 0 and beta_f >= 0:
        alpha_upstream = alpha_f
        beta_upstream = beta_f
    else:
        alpha_upstream = alpha_backward(i)
        beta_upstream = beta_backward(i)

    alpha_c = alpha_central(i)
    beta_c = beta_central(i)

    if alpha_c >= 0 and beta_c >= 0:
        alpha = alpha_c
        beta = beta_c
    else:
        alpha = alpha_upstream
        beta = beta_upstream

    return alpha, beta


def explicit_step(v, n, i, delta_tau, alpha, beta):
    return v[n, i] * (1 - (alpha + beta + r) * delta_tau) + alpha * delta_tau * v[n, i - 1] + beta * delta_tau * v[
        n, i + 1]


def explicit(N):
    delta_tau = T / N
    v = np.empty((N, M))
    v[0, :] = np.maximum(K - S, 0)

    for n in range(N - 1):
        v[n + 1, 0] = v[n, 0] * (1 - r * delta_tau)
        v[n + 1, -1] = v[n, -1]
        for i in range(1, M - 1):
            alpha, beta = preprocessing(i)
            v[n + 1, i] = explicit_step(v, n, i, delta_tau, alpha, beta)
    return v


def get_implicit_M(delta_tau):
    M_matrix = np.zeros((M, M))
    M_matrix[0, 0] = r * delta_tau

    for i in range(1, M - 1):
        alpha, beta = preprocessing(i)
        M_matrix[i, i - 1] = - delta_tau * alpha
        M_matrix[i, i] = delta_tau * (alpha + beta + r)
        M_matrix[i, i + 1] = -delta_tau * beta
    return M_matrix


def implicit(N):
    delta_tau = T / N
    v = np.empty((N, M))
    v[0, :] = np.maximum(K - S, 0)

    I = np.identity(M)

    M_matrix = get_implicit_M(delta_tau)

    for n in range(N - 1):
        v[n + 1] = solve(I + M_matrix, v[n])

    return v


def crank_nicolson(N):
    delta_tau = T / N
    v = np.empty((N, M))
    v[0, :] = np.maximum(K - S, 0)

    I = np.identity(M)

    M_matrix = get_crank_nicolson_M(delta_tau)

    for n in range(N - 1):
        v[n + 1] = solve(I + M_matrix, v[n])

    return v


def get_crank_nicolson_M(delta_tau):
    M_matrix = np.zeros((M, M))
    for i in range(M - 1):
        if i == 0:
            alpha, beta = 0, 0
        else:
            alpha, beta = preprocessing(i)
        M_matrix[i, i - 1] = - delta_tau * alpha
        M_matrix[i, i] = delta_tau * (alpha + beta + r)
        M_matrix[i, i + 1] = -delta_tau * beta
    return M_matrix


def rannacher(N):
    delta_tau = T / N
    v = np.empty((N, M))
    v[0, :] = np.maximum(K - S, 0)

    I = np.identity(M)

    fully_implicit_matrix = get_implicit_M(delta_tau)
    CN_matrix = get_crank_nicolson_M(delta_tau)

    for n in range(N - 1):
        if n < 2:
            M_matrix = fully_implicit_matrix
        else:
            M_matrix = CN_matrix
        v[n + 1] = solve(I + M_matrix, v[n])
    return v


def main():
    N = [25, 50, 100, 200, 400]
    t = 0
    methods = [explicit, implicit, crank_nicolson, rannacher]

    bs_price = BS_Put(S0, K, T - t, r, sigma)

    df = pd.DataFrame(columns=['Explicit Scheme', 'Fully Implicit Scheme', 'Crank-Nicolson', 'Rannacher'], index=N)

    for method, name in zip(methods, df.columns):
        res = []
        for n in N:
            v = method(n)
            res.append(
                abs(v[-1, np.where(S == S0)[0][0]] - bs_price)
            )
        df[name] = res

    print(df)

    N = 2000
    results = []
    for method, name in zip(methods, df.columns):
        v = method(N)
        results.append(v[-1])

        # res = v[-1]
        # plt.plot(S, res, label=name)
    for res, name, linestyle in zip(results, df.columns, ['-', '--', '-.', ':']):
        plt.plot(S[:60], res[:60], label=name, linestyle=linestyle)

    plt.title('Option Price as a Function of Asset Price S')
    plt.xlabel('Asset Price S')
    plt.ylabel('Option Price')
    plt.legend()
    plt.grid(True)
    plt.show()

    option_price_derivatives = {}
    for method, name, linestyle in zip(methods, df.columns, ['-', '--', '-.', ':']):
        v = method(N)
        final_prices = v[-1]

        delta = np.zeros_like(S)
        for i in range(1, len(S) - 1):
            delta_S_i = 0.5 * (S[i + 1] - S[i - 1])
            delta[i] = (final_prices[i + 1] - final_prices[i - 1]) / delta_S_i

        delta[0] = (final_prices[1] - final_prices[0]) / (S[1] - S[0])
        delta[-1] = (final_prices[-1] - final_prices[-2]) / (S[-1] - S[-2])

        option_price_derivatives[name] = delta

        plt.plot(S, delta, label=name, linestyle=linestyle)

    plt.title('Delta (δ) as a Function of Asset Price S')
    plt.xlabel('Asset Price S')
    plt.ylabel('Delta (δ)')
    plt.legend()
    plt.grid(True)

    plt.show()


if __name__ == '__main__':
    main()
