import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from skimage import io


def get_number(number):
    return f"/Users/deepakkumaryadav/Downloads/training_images/digit_{number}.jpg"


data = []
labels = []

for i in range(0, 10):
    img_path = get_number(i)
    img = io.imread(img_path, as_gray=True)
    data.append(img)
    labels.append(i)

X = np.array(data).reshape(10, 784)
y = np.array(labels)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000)
model.fit(X_scaled, y)

number = 7
img_path = get_number(number)
img_test = (io.imread(img_path, as_gray=True)).reshape(-1, 784)
img_test_scaled = scaler.transform(img_test)

predictions = model.predict(img_test_scaled)

print("Actual Labels:", y)
print("Predictions:", predictions)
plt.imshow(img_test.reshape(28, 28), cmap='gray')
plt.title(f"True Label: {number}, Predicted Label: {predictions}")
plt.axis('off')
plt.show()
