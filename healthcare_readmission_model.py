# -*- coding: utf-8 -*-
"""
Created on Sat Mar 14 20:32:32 2026
"""
# ==========================================
# Healthcare Readmission Risk Model
# Author: Marcellous Searcy
# ==========================================

# 0a. Imports
import pandas as pd
import numpy as np

# 0b. Load Data
diabetes = pd.read_csv("Diabetes_Data.csv")
mapping = pd.read_csv("admissions_mapping.csv")

print(diabetes.shape)
print(mapping.shape)

# 0c. Merge
data = diabetes.merge(mapping, on="admission_type_id", how="left")

# 1. Map target
data["readmi_class"] = data["readmi_class"].map({
    "NO": 0,
    "YES": 1
})

# 2. Separate target BEFORE encoding
y = data["readmi_class"]
X = data.drop("readmi_class", axis=1)

# 3. Clean X only
X["payer_code"] = X["payer_code"].fillna("None")

# 4. Drop unnecessary columns from X
X = X.drop(columns=[
    "encounter_id",
    "patient_nbr",
    "admission_type_id"
])

# 5. Scale numeric features
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
X["number_diagnoses"] = scaler.fit_transform(
    X[["number_diagnoses"]]
)

# 6. Encode features ONLY
X = pd.get_dummies(X, drop_first=True)

# 7. Stratified split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.4,
    random_state=42,
    stratify=y
)

# 11. Train Model
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 12. Evaluate
from sklearn.metrics import accuracy_score, roc_auc_score

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

# 13. Confusion Matrix
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# 14. ROC Curve
from sklearn.metrics import roc_curve

fpr, tpr, thresholds = roc_curve(y_test, y_proba)

plt.figure()
plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()

# 15. Threshold Tuning
import numpy as np
from sklearn.metrics import precision_score, recall_score

threshold = 0.35  # try lowering from 0.5

y_pred_adjusted = (y_proba >= threshold).astype(int)

print("Threshold:", threshold)
print("Accuracy:", accuracy_score(y_test, y_pred_adjusted))
print("Precision:", precision_score(y_test, y_pred_adjusted))
print("Recall:", recall_score(y_test, y_pred_adjusted))

# 16. Threshold Comparison Table

thresholds = np.arange(0.1, 0.9, 0.05)

print("Threshold | Accuracy | Precision | Recall")
print("------------------------------------------")

for t in thresholds:
    y_pred_t = (y_proba >= t).astype(int)
    
    acc = accuracy_score(y_test, y_pred_t)
    prec = precision_score(y_test, y_pred_t)
    rec = recall_score(y_test, y_pred_t)
    
    print(f"{t:.2f}      | {acc:.3f}     | {prec:.3f}     | {rec:.3f}")
    
# 17. Precision-Recall Curve

from sklearn.metrics import precision_recall_curve

precisions, recalls, pr_thresholds = precision_recall_curve(y_test, y_proba)

plt.figure()
plt.plot(recalls, precisions)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.show()

# 18. Find Optimal Threshold via F1 Score

from sklearn.metrics import f1_score

best_threshold = 0
best_f1 = 0

for t in thresholds:
    y_pred_t = (y_proba >= t).astype(int)
    f1 = f1_score(y_test, y_pred_t)
    
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = t

print("Best Threshold:", best_threshold)
print("Best F1 Score:", best_f1)

# 19. Balanced Random Forest Model

from sklearn.ensemble import RandomForestClassifier

rf_balanced = RandomForestClassifier(
    n_estimators=100,
    class_weight='balanced',
    random_state=42
)

rf_balanced.fit(X_train, y_train)

y_pred_bal = rf_balanced.predict(X_test)
y_proba_bal = rf_balanced.predict_proba(X_test)[:, 1]

# ==============================
# Baseline Model Results
# ==============================

from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

print("Balanced Model (Threshold = 0.50)")
print("Accuracy:", accuracy_score(y_test, y_pred_bal))
print("Precision:", precision_score(y_test, y_pred_bal))
print("Recall:", recall_score(y_test, y_pred_bal))
print("AUC:", roc_auc_score(y_test, y_proba_bal))

print("Accuracy:", accuracy_score(y_test, y_pred))
print("AUC:", roc_auc_score(y_test, y_proba))

# ==============================
# Balanced Random Forest
# ==============================

# Threshold tuning at 0.40
threshold = 0.40
y_pred_bal_adj = (y_proba_bal >= threshold).astype(int)

print("\nBalanced Model (Threshold = 0.40)")
print("Accuracy:", accuracy_score(y_test, y_pred_bal_adj))
print("Precision:", precision_score(y_test, y_pred_bal_adj))
print("Recall:", recall_score(y_test, y_pred_bal_adj))

# ==============================
# 21. Logistic Regression Model
# ==============================

from sklearn.linear_model import LogisticRegression

log_model = LogisticRegression(
    max_iter=1000,
    class_weight='balanced',
    solver='liblinear'
)

log_model.fit(X_train, y_train)

y_pred_log = log_model.predict(X_test)
y_proba_log = log_model.predict_proba(X_test)[:, 1]

# 20. Feature Importance (Balanced Model)

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

importances = rf_balanced.feature_importances_
feature_names = X.columns

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

importance_df = importance_df.sort_values(by="Importance", ascending=False)

print(importance_df.head(10))

from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

print("\nLogistic Regression (Threshold = 0.50)")
print("Accuracy:", accuracy_score(y_test, y_pred_log))
print("Precision:", precision_score(y_test, y_pred_log))
print("Recall:", recall_score(y_test, y_pred_log))
print("AUC:", roc_auc_score(y_test, y_proba_log))

threshold = 0.40
y_pred_log_adj = (y_proba_log >= threshold).astype(int)

print("\nLogistic Regression (Threshold = 0.40)")
print("Accuracy:", accuracy_score(y_test, y_pred_log_adj))
print("Precision:", precision_score(y_test, y_pred_log_adj))
print("Recall:", recall_score(y_test, y_pred_log_adj))

# Plot Top 10 Important Features

top_n = 10
top_features = importance_df.head(top_n)

plt.figure(figsize=(8,6))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.gca().invert_yaxis()
plt.xlabel("Importance Score")
plt.title("Top 10 Feature Importances (Balanced Random Forest)")
plt.tight_layout()
plt.show()

# Cross-Validation
from sklearn.model_selection import cross_val_score, StratifiedKFold

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Random Forest CV (ROC-AUC)
rf_auc_scores = cross_val_score(
    rf_balanced,
    X,
    y,
    cv=skf,
    scoring='roc_auc'
)

print("Random Forest CV AUC Scores:", rf_auc_scores)
print("Random Forest Mean AUC:", rf_auc_scores.mean())
print("Random Forest Std Dev:", rf_auc_scores.std())

log_auc_scores = cross_val_score(
    log_model,
    X,
    y,
    cv=skf,
    scoring='roc_auc'
)

print("\nLogistic Regression CV AUC Scores:", log_auc_scores)
print("Logistic Regression Mean AUC:", log_auc_scores.mean())
print("Logistic Regression Std Dev:", log_auc_scores.std())