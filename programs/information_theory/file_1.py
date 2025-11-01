import numpy as np


def entropy(p):
    p = np.array(p)
    return -np.sum(p * np.log2(p + 1e-10))  # Add small value to avoid log(0)


def kl_divergence(p, q):
    p, q = np.array(p), np.array(q)
    return np.sum(p * np.log2((p + 1e-10) / (q + 1e-10)))


def cross_entropy(p, q):
    p, q = np.array(p), np.array(q)
    return -np.sum(p * np.log2(q + 1e-10))


# Example
p = [0.5, 0.5]  # True distribution (fair coin)
q = [0.6, 0.4]  # Approx distribution

print("Entropy:", entropy(p))
print("KL Divergence:", kl_divergence(p, q))
print("Cross-Entropy:", cross_entropy(p, q))
print("Check: Cross-Entropy = Entropy + KL:", entropy(p) + kl_divergence(p, q))

# Gini Index:: 1 - Σ p(c_i)^2
# Entropy: -Σ p(c_i) * log_2(p(c_i))
