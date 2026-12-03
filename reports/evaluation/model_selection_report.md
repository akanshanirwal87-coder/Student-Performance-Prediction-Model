# Model Selection & Evaluation Report

## 1. Classification Comparison (`performance_category`)

| Model | Accuracy | Precision (W) | Recall (W) | F1 (W) | F1 (Macro) | At-Risk Recall | CV F1 (W) | Train F1 (W) | Gen. Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `decision_tree_classifier` | 0.8861 | 0.8924 | 0.8861 | 0.8864 | 0.9108 | 0.8846 | 0.8316 | 0.8704 | 0.0000 |
| `random_forest_classifier` | 0.8734 | 0.8830 | 0.8734 | 0.8731 | 0.8970 | 0.8846 | 0.8419 | 0.9905 | 0.1174 |

**Selected Classification Model:** `decision_tree_classifier`

Selected `decision_tree_classifier` using multi-criteria scoring (weighted F1=0.8864, macro F1=0.9108, At-Risk recall=0.8846, accuracy=0.8861, generalization gap=0.0000) rather than accuracy alone, ensuring balanced sensitivity to At-Risk students.

## 2. Regression Comparison (`G3` Final Grade 0–20)

| Model | MAE | MSE | RMSE | R² | CV R² | Train R² | Gen. Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `decision_tree_regressor` | 1.2584 | 3.7142 | 1.9272 | 0.8199 | 0.7973 | 0.8715 | 0.0516 |
| `random_forest_regressor` | 1.1235 | 2.7140 | 1.6474 | 0.8684 | 0.8635 | 0.9506 | 0.0822 |

**Selected Regression Model:** `random_forest_regressor`

Selected `random_forest_regressor` based on combined error and fit quality (RMSE=1.6474, MAE=1.1235, R²=0.8684, generalization gap=0.0822).

## 3. Feature Importance & Interpretability Notes

> **Important Distinction:** Tree-based feature importance measures how strongly each feature reduces prediction impurity across splits. It reflects **statistical predictive association**, **not causal proof** that changing a single input causes a specific grade.

### Top 5 Predictive Features — `decision_tree_classifier`
- `G2`: 0.9116
- `grade_avg_g1_g2`: 0.0638
- `Fjob_other`: 0.0207
- `traveltime`: 0.0039
- `studytime`: 0.0000

### Top 5 Predictive Features — `random_forest_regressor`
- `G2`: 0.4477
- `grade_avg_g1_g2`: 0.3805
- `absences`: 0.1089
- `age`: 0.0138
- `grade_trend_g2_g1`: 0.0052
