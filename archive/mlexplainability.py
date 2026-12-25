"""Explain historical beat classifications with TreeSHAP."""

import pandas as pd
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load the MIT-BIH Arrhythmia dataset (extraction of 10-CDF features)
df = pd.read_csv("fit_10cdf_features.csv")

# Separate features (X) and target labels (y)
X = df.drop(columns=["label"])
y_labels = df["label"]

# Encode the target labels as integers
encoder = LabelEncoder()
y = encoder.fit_transform(y_labels)

# Split the dataset into training and testing sets
# This split samples rows, so beats from one patient may appear on both sides.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the LightGBM model
# Use tree-based models for classification of TCG features
clf = lgb.LGBMClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

print(f"Model Test Accuracy: {clf.score(X_test, y_test):.3f}  ")

# Explain the model's predictions using SHAP (SHapley Addictive exPlanations)
explainer = shap.TreeExplainer(clf)
shap_values = explainer.shap_values(X_test)

# Visualize the SHAP values for the first prediction
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_test, class_names=encoder.classes_, show=False)
plt.title("SHAP Summary Plot: 10-CDF TCG Parameters & Features", pad=20)
plt.tight_layout()
plt.savefig("tcg_shap_explainability.png", dpi=200, bbox_inches='tight')
print("SHAP explainability plot saved as 'tcg_shap_explainability.png'  ")