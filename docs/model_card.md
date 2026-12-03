# Model Card — Student Performance Prediction Models

## 1. Model Details
- **Project:** Student Performance Prediction System (Version `v1`)
- **Tasks:**
  1. **Classification (`performance_category`):** Four tiers derived from `G3` (`At Risk`: `0–9`, `Average`: `10–13`, `Good`: `14–16`, `Excellent`: `17–20`)
  2. **Regression (`G3`):** Final period Mathematics grade (`0–20`)
- **Selected Algorithms:**
  - **Classifier:** `DecisionTreeClassifier` (`max_depth=3`, `min_samples_split=2`, `min_samples_leaf=1`, `random_state=42`)
  - **Regressor:** `RandomForestRegressor` (`n_estimators=200`, `max_depth=12`, `min_samples_split=2`, `min_samples_leaf=4`, `random_state=42`)
- **Artifact Paths:** `models/artifacts/best_classifier.joblib`, `models/artifacts/best_regressor.joblib`
- **MLflow Registered Models:** `StudentPerformanceClassifier` (v1), `StudentPerformanceRegressor` (v1)

---

## 2. Intended Use & Out-of-Scope Use
- **Intended Use:** Decision-support tool to help educators and academic advisors identify students who may benefit from early academic support, tutoring, or attendance check-ins.
- **Out-of-Scope Use:** Must **not** be used for automated high-stakes decisions (expulsion, grading without human review, financial aid denial, or punitive discipline).

---

## 3. Training & Evaluation Data
- **Dataset:** UCI Student Performance — Mathematics (`data/raw/student-mat.csv`, 395 students, 33 columns)
- **Split:** Stratified 80/20 split (`316` training rows, `79` held-out test rows, `random_state=42`)
- **Leakage Controls:** `G3` and `performance_category` are strictly excluded from all predictors; imputation, encoding, and scaling are fit solely on `train.csv`.

---

## 4. Observed Evaluation Metrics (Test Set, n=79)

### Classification (`performance_category`)
| Model | Accuracy | Precision (W) | Recall (W) | F1 (W) | F1 (Macro) | At-Risk Recall | Gen. Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DecisionTreeClassifier` (Selected)** | **0.8861** | **0.8924** | **0.8861** | **0.8864** | **0.9108** | **0.8846** | **0.0000** |
| `RandomForestClassifier` | 0.8734 | 0.8830 | 0.8734 | 0.8731 | 0.8970 | 0.8846 | 0.1174 |

### Regression (`G3`)
| Model | MAE | MSE | RMSE | R² | CV R² | Gen. Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DecisionTreeRegressor` | 1.2584 | 3.7142 | 1.9272 | 0.8199 | 0.7973 | 0.0516 |
| **`RandomForestRegressor` (Selected)** | **1.1235** | **2.7140** | **1.6474** | **0.8684** | **0.8635** | **0.0822** |

---

## 5. Explainability, Limitations & Ethical Considerations
- **Non-Causality:** Top predictive features (`G2`, `grade_avg_g1_g2`, `absences`) reflect **statistical association** learned from historical Portuguese secondary-school math records—not proof of causal impact.
- **Zero-Grade Artifacts:** The UCI dataset includes 38 students with `G3 = 0` (many who stopped attending final exams after nonzero `G1`/`G2` grades), which increases regression error variance on borderline dropout cases.
- **Generalizability:** Trained on 395 students from two Portuguese schools (2005–2006). Applying to other institutions, grading scales, or subjects requires re-validation and retraining on local cohort data.
