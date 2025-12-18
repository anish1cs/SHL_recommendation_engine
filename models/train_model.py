import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_score
import shap
import joblib

# Load features
data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "features", "features.csv")
df = pd.read_csv(data_path)

# Features and target
target = "hired"
feature_cols = [
    "competency_overlap", "suitability", "duration_bucket", "success_rate", "dropoff_prob",
    "assessment_type_enc", "job_level_x_enc"
]

X = df[feature_cols]
y = df[target]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model (Random Forest for demo)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluation
auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
precision = precision_score(y_test, model.predict(X_test))
print(f"AUC-ROC: {auc:.3f}")
print(f"Precision: {precision:.3f}")


# SHAP explainability
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
import matplotlib.pyplot as plt
shap_output = os.path.join(os.path.dirname(__file__), "shap_summary.png")
# For binary classification, shap_values is a list; use index 1 if available, else 0
if isinstance(shap_values, list) and len(shap_values) == 2:
    shap.summary_plot(shap_values[1], X_test, show=False)
else:
    shap.summary_plot(shap_values, X_test, show=False)
plt.savefig(shap_output)
print(f"SHAP summary plot saved to {shap_output}")

# Save model and columns
joblib.dump(model, os.path.join(os.path.dirname(__file__), "rf_model.joblib"))
joblib.dump(feature_cols, os.path.join(os.path.dirname(__file__), "feature_cols.joblib"))
print("Model and feature columns saved.")
