from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
import numpy as np
import matplotlib.pyplot as plt

iris = load_iris()

X = iris["data"][:, 3:]  # Petal width

y = (iris["target"] == 2).astype(np.int8)  # Iris-Virginica


model = LogisticRegression(random_state=42)

model.fit(X, y)

print(model.predict(([[1.7]])))

X_new = np.linspace(0, 3, 1000).reshape(-1, 1)
y_proba = model.predict_proba(X_new)

plt.plot(X_new, y_proba[:, 1], "g-", label="Iris-Virginica")
plt.scatter(X_new, y_proba[:, 1], color="blue", label="Not Iris-Virginica")
plt.show()
