# Operational Risk Modeling System (Healthcare Readmission Case Study)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![Modeling](https://img.shields.io/badge/Model-Type%3A%20Classification-green)
![Evaluation](https://img.shields.io/badge/Evaluation-ROC%20%7C%20PR%20%7C%20CV-red)
![Status](https://img.shields.io/badge/Project-Completed-brightgreen)

---

A supervised machine learning system designed to model risk probability, calibrate decision thresholds, and validate stability using cross-validation and performance tradeoff analysis.

This project demonstrates production-style ML workflow:

- Class imbalance mitigation
- Threshold calibration
- Precision–Recall optimization
- Cross-validation stability analysis
- Feature importance interpretation
- Model benchmarking (Tree vs Linear)

Domain example: 30-day hospital readmission risk.

## Systems & Analytics Engineering Perspective

This project demonstrates core production ML engineering concepts:

- Risk scoring system design
- Decision threshold calibration
- Minority class protection
- Stability validation across folds
- Model governance and benchmarking
- Tradeoff management between precision and recall

The methodology is applicable to:

- Data center failure prediction
- Incident response prioritization
- Infrastructure anomaly detection
- Healthcare readmission modeling
- Operational risk analytics

---

## Executive Summary

This project develops and compares machine learning models to predict 30-day hospital readmission risk using structured clinical and utilization data.

Key objectives:
- Handle class imbalance
- Tune probability thresholds
- Compare model architectures
- Validate stability with cross-validation
- Interpret clinical drivers of risk

Final model selected:
**Balanced Random Forest (threshold = 0.40)**

---

## Dataset

The dataset includes patient encounter information such as:

- Number of lab procedures
- Time in hospital
- Number of prior inpatient visits
- Number of diagnoses
- Discharge disposition
- Admission source
- Emergency visits
- Demographic variables

Target variable: `readmi_class`

---

## Modeling Approach

Models implemented:

- Random Forest (Baseline)
- Random Forest (class_weight='balanced')
- Logistic Regression (class_weight='balanced')

Techniques applied:

- Stratified train/test split
- Threshold tuning
- Precision-Recall analysis
- ROC analysis
- 5-fold cross-validation
- Feature importance extraction

---

## Model Performance

### Random Forest (Balanced)

- Cross-Validated AUC: 0.677
- Standard Deviation: 0.0044

Threshold tuned to 0.40 for improved recall.

---

### Logistic Regression (Balanced)

- Cross-Validated AUC: 0.656
- Standard Deviation: 0.0044

---

## Clinical Interpretation

Top predictors of readmission risk:

1. Number of lab procedures
2. Length of hospital stay
3. Prior inpatient visits
4. Number of diagnoses
5. Discharge disposition

These align with known clinical drivers of hospital readmissions.

Lowering the prediction threshold increased recall from ~0.49 to ~0.78 (Random Forest), prioritizing patient safety over precision.

---

## Technical Stack

- Python 3.12
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- Stratified K-Fold Cross-Validation

---

## Model Performance Comparison

| Model | Threshold | Accuracy | Recall | ROC-AUC | CV Mean AUC |
|--------|------------|----------|--------|----------|--------------|
| Random Forest | 0.50 | 0.63 | 0.51 | 0.675 | 0.677 |
| Random Forest (Tuned) | 0.40 | 0.60 | 0.78 | 0.675 | 0.677 |
| Logistic Regression | 0.50 | 0.61 | 0.58 | 0.654 | 0.656 |
| Logistic (Tuned) | 0.40 | 0.56 | 0.84 | 0.654 | 0.656 |

Lowering the threshold significantly improved recall for high-risk patients.

---

## 📂 Project Structure

healthcare_readmission_model/
│
├── healthcare_readmission_model.py
├── README.md
├── DEBUG_LOG.md
├── Diabetes_Data.csv
├── admissions_mapping.csv
├── screenshots/

---

## How to Run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python healthcare_readmission_model.py
```
---

## Evaluation Visualizations

### Confusion Matrix

![Confusion Matrix](screenshots/confusion_matrix.png)

---

### ROC Curve

![ROC Curve](screenshots/roc_curve.png)

---

### Precision–Recall Curve

![Precision Recall Curve](screenshots/precision_recall_curve.png)

---

### Feature Importance

![Feature Importance](screenshots/feature_importance.png)
