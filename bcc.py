from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import numpy as np
import matplotlib.pyplot as plt

lbc = load_breast_cancer()
x = lbc.data
y = lbc.target
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
lr = LogisticRegression(max_iter=10000)
lr.fit(x_train, y_train)
score = lr.score(x_test, y_test)
print(f"Test Accuracy: {score}")
plt.plot(lr.coef_[0])
plt.title('Logistic Regression Coefficients')
plt.xlabel('Feature Index')
plt.ylabel('Coefficient Value')
plt.show()