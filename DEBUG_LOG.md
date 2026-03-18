# Debugging Log – Healthcare Readmission Model
## Initial Error

  **Error:**
      KeyError: 'readmitted'

    **Root Cause:** 
      - Column name mismatch. 
      - Dataset used readmi_class instead of readmitted.

    **Fix:** 
      - Updated target references to:
       ```python
       data["readmi_class"]

## Model Only Learning One Class

  **Error:**

    **IndexError:** 
      - index 1 is out of bounds for axis 1 with size 1

    **Diagnosis:**
      - y_train contained only one class.

    **Debug output:**

      After encoding:
      0    28869

      - All class 1 rows disappeared.

    **Root Cause:**
       - pd.get_dummies() was applied to full dataset including target variable
       - Target variable was collapsed during encoding.

    **Fix:**
       - Separated X and y before encoding:
       ```python
          y = data["readmi_class"]
          X = data.drop("readmi_class", axis=1)
          X = pd.get_dummies(X, drop_first=True)

## Class Imbalance Risk
  **Improvement:**
      - Added stratify=y to train_test_split to preserve class balance.

## Final Baseline Model Results
  **Model**
    - RandomForestClassifier (n_estimators=100)
  **Performance**
    - Accuracy: 0.63
    - ROC-AUC: 0.67

---

## Lessons Learned

- Always verify target column names before model development.
- Never apply `pd.get_dummies()` to the full dataset including the target variable.
- Separate features (X) and target (y) before encoding or scaling.
- Use `stratify=y` in classification splits to preserve class balance.
- Debug class distributions after every major transformation step.

---

## Final Pipeline Architecture

**Data Flow**

1. Load raw datasets  
2. Merge admission mapping  
3. Map target variable (`readmi_class` → 0/1)  
4. Clean missing values  
5. Remove duplicate encounters  
6. Separate X and y  
7. Scale numeric features  
8. Encode categorical features  
9. Stratified train-test split  
10. Train Random Forest model  
11. Evaluate using Accuracy and ROC-AUC  

---

## Future Improvements

- Add confusion matrix visualization
- Implement ROC curve plot
- Perform hyperparameter tuning (GridSearchCV)
- Compare Logistic Regression vs Random Forest
- Investigate feature importance ranking
- Apply class weighting or SMOTE for imbalance mitigation

---

## Model Evaluation Analysis

### Confusion Matrix

|              | Predicted 0 | Predicted 1 |
|--------------|------------|------------|
| Actual 0     | 4916       | 1669       |
| Actual 1     | 2843       | 2787       |

### Derived Metrics

- Sensitivity (Recall – Readmission): ~0.50
- Specificity (Non-readmission): ~0.75
- Accuracy: 0.63
- ROC-AUC: 0.67

### Interpretation

- Model predicts non-readmissions more accurately than readmissions.
- Moderate discrimination ability.
- False negatives (missed readmissions) remain high.
- Suitable as baseline but requires improvement for clinical reliability.

---

## Threshold Tuning & Calibration

Evaluated model performance across multiple probability thresholds.

Baseline threshold (0.50):
- Accuracy: 0.63
- Precision: 0.63
- Recall: 0.49

Optimal balanced threshold (0.40):
- Precision: 0.55
- Recall: 0.75

Healthcare priority favors recall to reduce missed readmissions.

### Model Comparison

Baseline RandomForest (0.50 threshold)
- Accuracy: 0.63
- Recall: 0.49

Balanced RandomForest (0.40 threshold)
- Accuracy: 0.60
- Recall: 0.78

Lowering threshold significantly improved readmission detection rate.
Healthcare systems may prioritize recall over precision to reduce preventable readmissions.