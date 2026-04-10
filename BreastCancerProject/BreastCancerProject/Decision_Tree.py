import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv(r"C:/Users/moata/Downloads/breast-cancer.csv")

# Preprocess
df = df.drop(columns=[col for col in df.columns if "id" in col.lower()])
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"].map({"M": 1, "B": 0})

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# Train model
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# Predict
y_pred = clf.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# 1. Plot decision tree
plt.figure(figsize=(20, 10))
plot_tree(
    clf, feature_names=X.columns, class_names=["Benign", "Malignant"], filled=True
)
plt.title("Decision Tree for Breast Cancer Classification")
plt.savefig("decision_tree.png", dpi=300)
plt.close()

# 2. Confusion matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Benign", "Malignant"])
fig_cm, ax_cm = plt.subplots()
disp.plot(ax=ax_cm)
ax_cm.set_title("Confusion Matrix")
fig_cm.tight_layout()
fig_cm.savefig("decision_tree_confusion_matrix.png", dpi=300)
plt.close()