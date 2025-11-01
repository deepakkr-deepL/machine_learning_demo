import seaborn as sns
import matplotlib.pyplot as plt

from supervised_learning.regression.ridge_regression.file_2 import corr_matrix

sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
plt.title('Correlation Matrix Heatmap')
plt.show()