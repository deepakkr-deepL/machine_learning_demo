import numpy as np
import matplotlib.pyplot as plt

# Generate normal data with mean=5.5, std=2
data = np.random.normal(loc=5.5, scale=2, size=1000)

plt.hist(data, bins=20)
plt.title("Normal Distribution centered around 5.5")
plt.show()