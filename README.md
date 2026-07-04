# 🏠 House Price Prediction: Comparing Regression Models with Scikit-learn

## 📌 Overview
This project builds a **complete machine learning pipeline** for predicting house prices using the **California Housing** dataset from Scikit-learn. Rather than relying on a single model, this project documents the journey from a simple Linear Regression baseline to advanced ensemble methods like Gradient Boosting — comparing performance, applying feature engineering, and using rigorous cross-validation at every step.

## 🛠️ Tech Stack & Tools
- **Framework:** Scikit-learn (`sklearn`)
- **Data Handling:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Preprocessing:** `Pipeline`, `ColumnTransformer`, `StandardScaler`
- **Evaluation:** 5-Fold Cross-Validation, `GridSearchCV`
- **Metrics:** R², RMSE (Root Mean Squared Error), MAE (Mean Absolute Error)

---

## 🔧 Feature Engineering & Preprocessing

The raw California Housing features were augmented with **four engineered features** to capture richer relationships in the data:

| Engineered Feature | Formula |
| :--- | :--- |
| `RoomsPerHousehold` | `AveRooms / AveOccup` |
| `BedroomsPerRoom` | `AveBedrms / AveRooms` |
| `PopulationPerHousehold` | `Population / HouseAge` |
| `IncomePerOccupant` | `MedInc / AveOccup` |

All features were then standardized using `StandardScaler` inside a `Pipeline` to prevent data leakage between train and test sets.

---

## 🏗️ Models Explored

This project implements five distinct regression models to demonstrate the impact of different algorithmic choices:

### 1. Linear Regression — Baseline
A simple ordinary least squares regressor.
- **Purpose:** To establish a baseline R² and error metric.

### 2. Ridge Regression (L2 Regularization)
Linear regression with an L2 penalty term.
- **Purpose:** To observe how regularization helps reduce overfitting on correlated features.

### 3. Lasso Regression (L1 Regularization)
Linear regression with an L1 penalty term that can drive coefficients to zero.
- **Purpose:** To perform implicit feature selection while regularizing.

### 4. Random Forest Regressor
A bagging ensemble of decision trees.
- **Purpose:** To capture non-linear relationships and interactions without explicit feature engineering.

### 5. Gradient Boosting Regressor
A sequential boosting ensemble that fits each tree on the residuals of the previous one.
- **Purpose:** To achieve state-of-the-art tabular regression performance.

---

## 📊 Training & Evaluation

The dataset was split into **80% Training** and **20% Test** sets. All models were evaluated using **5-Fold Cross-Validation** on the training set, and final performance was measured on the held-out test set. Hyperparameters were tuned using `GridSearchCV`.

### Results Summary

| Model | CV RMSE | Test MAE | Test RMSE | Test R² |
| :--- | :--- | :--- | :--- | :--- |
| **Linear Regression** | ~0.7280 | ~0.5275 | ~0.7178 | ~0.6107 |
| **Ridge Regression** | ~0.7280 | ~0.5275 | ~0.7178 | ~0.6107 |
| **Lasso Regression** | ~0.7282 | ~0.5281 | ~0.7184 | ~0.6100 |
| **Random Forest** | ~0.4960 | ~0.3270 | ~0.4908 | ~0.8180 |
| **Gradient Boosting** | ~0.4690 | ~0.3350 | ~0.4640 | ~0.8374 |

> *Note: Exact values may vary slightly depending on environment and library versions.*

---

## 🚀 How to Run

1. Clone this repository:
   ```bash
   git clone https://github.com/yourusername/house-price-prediction.git
   cd house-price-prediction
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the script or open the notebook:
   ```bash
   python house_price_prediction.py
   ```
   Or launch the Jupyter Notebook:
   ```bash
   jupyter notebook House_Price_Prediction.ipynb
   ```
