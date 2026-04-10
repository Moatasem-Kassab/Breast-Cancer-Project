from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv(r"C:/Users/moata/Downloads/breast-cancer.csv")

# Convert diagnosis to numeric (M=1, B=0)
data["diagnosis"] = data["diagnosis"].map({"M": 1, "B": 0})

# Split features and labels
X_train, X_test, y_train, y_test = train_test_split(
    data.iloc[:, 2:32], data["diagnosis"], test_size=0.2, random_state=0
)

# Train Naive Bayes model
gnb = GaussianNB()
y_pred = gnb.fit(X_train, y_train).predict(X_test)

# Accuracy score
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy Score for Gaussian Naive Bayes:")
print(accuracy)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Benign", "Malignant"])
disp.plot()
plt.title("Confusion Matrix - Gaussian Naive Bayes")
plt.savefig("bayes_confusion_matrix.png")
plt.show()
