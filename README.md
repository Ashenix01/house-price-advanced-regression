
# 🏠 House Price Prediction — End-to-End ML Pipeline

## 📌 Project Overview

A comprehensive machine learning project for predicting house prices with emphasis on **pipeline design**, **feature engineering**, and **computational efficiency**.

**Key Objectives:**
- Compare multiple feature selection strategies
- Analyze computational trade-offs
- Prevent data leakage using structured pipelines
- Optimize model performance with consistent validation

---

## 📂 Dataset

| Aspect | Details |
|--------|---------|
| **Problem Type** | Supervised Regression |
| **Target Variable** | `SalePrice` |
| **Feature Count** | ~150 (numerical & categorical) |
| **Description** | Quality ratings, zoning, basement, garage, structural information |

---

## ⚙️ Preprocessing Pipeline

Implemented via `ColumnTransformer` with sub-pipelines:

- ✓ Missing value imputation
- ✓ Duplicate detection & removal
- ✓ Ordinal encoding (hierarchical, feature-specific)
- ✓ One-hot encoding (nominal features)
- ✓ Scaling (where applicable)

**Key Implementation Detail:**
```python
categories = [levels] * len(ordinal_cols)
```
Ensures dimensional consistency across ordinal encoders.

---

## 🧠 Feature Selection Methods Compared

### Filter Methods
- F-regression (linear relationships)
- Mutual Information (non-linear relationships)
- SelectKBest

### Wrapper Methods
- Recursive Feature Elimination (RFE)
- ⚠️ EFS, SFS, SBE avoided due to exponential complexity on ~150 features

---

## 🏗️ Models Evaluated

| Model | Purpose |
|-------|---------|
| **DecisionTreeRegressor** | RFE ranking, final training, hyperparameter tuning |
| **LinearRegression** | RFE base estimator, baseline comparison |

---

## 🔬 Two-Stage Feature Selection

Hybrid approach for efficiency:
```
Fast Filter (MI) → Reduced Feature Set → RFE → Final Model
```

**Benefit:** Maintained accuracy while reducing runtime significantly.

---

## 📊 Experimental Results

### Decision Tree Pipelines
| Method | R² Score | Runtime |
|--------|----------|---------|
| RFE | 0.8959 | ~3+ min |
| Mutual Information | 0.8922 | ~10 sec |
| F-regression | 0.8907 | ~10 sec |
| Two-stage (MI→RFE) | 0.8957 | ~1+ min |
| GridSearch Tuned DT | 0.8855 | ~2m 42s |

### Linear Regression Pipelines
| Method | R² Score |
|--------|----------|
| RFE | 0.8561 |
| Mutual Information | 0.8676 |
| F-regression | 0.8555 |
| Two-stage (MI→RFE) | 0.8524 |

---

## 🏆 Best Configuration

**Winner:** Mutual Information + DecisionTreeRegressor

✨ Optimal balance of **performance** and **computational efficiency**

---

## 🔄 Pipeline Architecture

```
ColumnTransformer
    ↓
Feature Selection
    ↓
Estimator
    ↓
GridSearchCV (optional)
```

**Guarantees:** No data leakage | Clean CV | Reproducibility | Modularity

---

## 🚀 Key Learnings

- Ordinal hierarchy structuring prevents encoder mismatches
- Wrapper methods scale poorly on high-dimensional data
- Hybrid feature selection balances runtime and accuracy
- Proper pipeline design is critical for scalability

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-latest-orange)
![Pandas](https://img.shields.io/badge/Pandas-latest-green)
![NumPy](https://img.shields.io/badge/NumPy-latest-red)

- NumPy, Pandas
- Scikit-Learn, MLxtend
- Matplotlib

---

## 📈 Future Improvements

- [ ] Ensemble models (Random Forest, Gradient Boosting)
- [ ] Cross-validated feature importance stability
- [ ] Regularized linear models comparison
- [ ] SHAP value explainability

---

## 👤 Author

**Ashish Chauhan** | Machine Learning & Data Science Enthusiast
