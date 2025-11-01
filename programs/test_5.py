from scipy.stats import bernoulli
from scipy.stats import binom
from scipy.stats import poisson
import numpy as np

p = 0.4
samples = bernoulli.rvs(p, size=10)
print(samples)

n, p = 10, 0.3
samples = binom.rvs(n, p, size=10)  # 10 sets of 10 trials

# Print first 10 samples
print("First 10 samples:", samples[:10])

lambda_ = 3  # Average rate (mean number of events)

# Generate Poisson samples
samples = poisson.rvs(lambda_, size=10)

# Print first 10 samples
print("First 10 Poisson samples:", samples[:10])


