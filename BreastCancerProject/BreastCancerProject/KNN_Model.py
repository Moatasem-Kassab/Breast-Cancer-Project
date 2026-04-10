import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Load data
data = pd.read_csv(r"C:/Users/moata/Downloads/breast-cancer.csv")

# Split into training and testing
data_train = data.iloc[0:500, :]
data_test = data.iloc[500:, :]

# Features and labels
X_train, X_test, y_train, y_test = train_test_split(
    data.iloc[:, 2:32], data["diagnosis"], test_size=0.2, random_state=0
)


# Train KNN model
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Predict
y_pred = knn.predict(X_test)
print("Predicted Outputs For Last 70 Rows:")
print(y_pred)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy Score For KNN Model:")
print(accuracy)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Benign", "Malignant"])
fig_cm, ax_cm = plt.subplots()
disp.plot(ax=ax_cm)
ax_cm.set_title("Confusion Matrix - KNN")
fig_cm.tight_layout()
fig_cm.savefig("knn_confusion_matrix.png", dpi=300)
plt.close()