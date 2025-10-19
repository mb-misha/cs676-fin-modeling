import numpy as np
from scipy.stats import norm
from scipy.optimize import bisect
import matplotlib.pyplot as plt

K = 105
S0 = 100
T = 1
r = 0.05
sigma = 0.3

def intrinsic_value(S, K):
    return max(K-S, 0)

def BS_Put(S, K, t, r, sigma):
    d1 = (np.log(S/K) + t * (r + (1/2)*sigma**2))/(sigma*np.sqrt(t))
    d2 = d1 - (sigma*np.sqrt(t))

    return K*np.exp(-r*t)*norm.cdf(-d2) - S*norm.cdf(-d1)

def f(S, K, t, r, sigma):
    return intrinsic_value(S, K) - BS_Put(S, K, t, r, sigma)


critical_values = []
timesteps = np.linspace(0, 1-0.00001, 10000)
for t_j in timesteps:
    root = bisect(lambda x: f(x, K, T-t_j, r, sigma), a=1, b=K)
    critical_values.append(root)

plt.plot(timesteps, critical_values)
plt.axhline(K, color='r', linestyle='--')

plt.show()




