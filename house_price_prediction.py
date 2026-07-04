"""
House Price Prediction: Comparing Regression Models with Scikit-learn

This module implements a complete machine learning pipeline for predicting house
prices using the California Housing dataset. It progressively builds from a simple
Linear Regression baseline to advanced ensemble methods, applying feature
engineering, preprocessing pipelines, and hyperparameter tuning along the way.
"""

import ssl
import os

# Fix SSL certificate verification on macOS
ssl._create_default_https_context = ssl._create_unverified_context

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings("ignore")

print("=" * 70)
print("  House Price Prediction — Scikit-learn Regression Comparison")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────────────────────────────────────────
print("\n📦 Loading California Housing dataset...")
housing = fetch_california_housing(as_frame=True)
df = housing.frame  # full DataFrame including target
print(f"   Dataset shape : {df.shape}")
print(f"   Features      : {list(housing.feature_names)}")
print(f"   Target        : MedHouseVal (median house value, in $100k)")

# ─────────────────────────────────────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
print("\n📊 Exploratory Data Analysis")
print(df.describe().round(2).to_string())

# Correlation heatmap
plt.figure(figsize=(10, 8))
corr = df.corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            square=True, linewidths=0.5)
plt.title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
plt.close()
print("   → Saved correlation_heatmap.png")

# Target distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(df["MedHouseVal"], bins=50, color="#4C72B0", edgecolor="white")
axes[0].set_title("Target Distribution (Original)")
axes[0].set_xlabel("Median House Value ($100k)")
axes[0].set_ylabel("Frequency")

axes[1].hist(np.log1p(df["MedHouseVal"]), bins=50, color="#55A868", edgecolor="white")
axes[1].set_title("Target Distribution (Log-Transformed)")
axes[1].set_xlabel("log(1 + Median House Value)")
axes[1].set_ylabel("Frequency")
plt.tight_layout()
plt.savefig("target_distribution.png", dpi=150)
plt.close()
print("   → Saved target_distribution.png")

# ─────────────────────────────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
print("\n🔧 Feature Engineering")

X = df.drop("MedHouseVal", axis=1).copy()
y = df["MedHouseVal"].copy()

# Create interaction / derived features
X["RoomsPerHousehold"] = X["AveRooms"] / X["AveOccup"]
X["BedroomsPerRoom"] = X["AveBedrms"] / X["AveRooms"]
X["PopulationPerHousehold"] = X["Population"] / X["HouseAge"]
X["IncomePerOccupant"] = X["MedInc"] / X["AveOccup"]

print(f"   Original features : {len(housing.feature_names)}")
print(f"   Engineered total  : {X.shape[1]}")
print(f"   New features      : RoomsPerHousehold, BedroomsPerRoom, "
      f"PopulationPerHousehold, IncomePerOccupant")

# Replace infinities with NaN, then fill with median
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.fillna(X.median(), inplace=True)

# ─────────────────────────────────────────────────────────────────────────────
# 4. TRAIN / TEST SPLIT
# ─────────────────────────────────────────────────────────────────────────────
print("\n✂️  Train / Test Split")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"   Training samples  : {X_train.shape[0]}")
print(f"   Test samples      : {X_test.shape[0]}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. PREPROCESSING PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
print("\n⚙️  Building Preprocessing Pipeline")

numeric_features = X_train.columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
    ],
    remainder="passthrough",
)

print(f"   Scaling           : StandardScaler on {len(numeric_features)} features")

# ─────────────────────────────────────────────────────────────────────────────
# 6. DEFINE MODELS
# ─────────────────────────────────────────────────────────────────────────────
print("\n🧠 Defining Models")

models = {
    "Linear Regression": {
        "pipeline": Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]),
        "params": {},  # no hyperparameters to tune
    },
    "Ridge Regression": {
        "pipeline": Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", Ridge()),
        ]),
        "params": {
            "regressor__alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
        },
    },
    "Lasso Regression": {
        "pipeline": Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", Lasso(max_iter=10000)),
        ]),
        "params": {
            "regressor__alpha": [0.001, 0.01, 0.1, 1.0],
        },
    },
    "Random Forest": {
        "pipeline": Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(random_state=42)),
        ]),
        "params": {
            "regressor__n_estimators": [100, 200],
            "regressor__max_depth": [10, 20, None],
            "regressor__min_samples_split": [2, 5],
        },
    },
    "Gradient Boosting": {
        "pipeline": Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", GradientBoostingRegressor(random_state=42)),
        ]),
        "params": {
            "regressor__n_estimators": [100, 200],
            "regressor__learning_rate": [0.05, 0.1],
            "regressor__max_depth": [3, 5],
        },
    },
}

for name in models:
    n_params = len(models[name]["params"])
    print(f"   • {name:25s}  ({n_params} tunable param group{'s' if n_params != 1 else ''})")

# ─────────────────────────────────────────────────────────────────────────────
# 7. TRAIN, TUNE & EVALUATE
# ─────────────────────────────────────────────────────────────────────────────
print("\n🚀 Training & Evaluating (5-Fold Cross-Validation + GridSearchCV)")
print("-" * 70)

results = []

for name, cfg in models.items():
    print(f"\n▶ {name}")

    if cfg["params"]:
        search = GridSearchCV(
            cfg["pipeline"],
            param_grid=cfg["params"],
            cv=5,
            scoring="neg_mean_squared_error",
            n_jobs=-1,
            verbose=0,
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        best_params = search.best_params_
        print(f"  Best params : {best_params}")
    else:
        best_model = cfg["pipeline"]
        best_model.fit(X_train, y_train)
        best_params = "N/A"

    # Cross-validation scores on training set
    cv_scores = cross_val_score(
        best_model, X_train, y_train, cv=5,
        scoring="neg_mean_squared_error", n_jobs=-1,
    )
    cv_rmse = np.sqrt(-cv_scores)
    print(f"  CV RMSE     : {cv_rmse.mean():.4f} ± {cv_rmse.std():.4f}")

    # Test set evaluation
    y_pred = best_model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"  Test MAE    : {mae:.4f}")
    print(f"  Test RMSE   : {rmse:.4f}")
    print(f"  Test R²     : {r2:.4f}")

    results.append({
        "Model": name,
        "CV RMSE (mean)": round(cv_rmse.mean(), 4),
        "CV RMSE (std)": round(cv_rmse.std(), 4),
        "Test MAE": round(mae, 4),
        "Test RMSE": round(rmse, 4),
        "Test R²": round(r2, 4),
        "Best Params": str(best_params),
    })

# ─────────────────────────────────────────────────────────────────────────────
# 8. RESULTS COMPARISON
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  📋 Model Comparison Results")
print("=" * 70)

results_df = pd.DataFrame(results)
print(results_df[["Model", "CV RMSE (mean)", "Test MAE", "Test RMSE", "Test R²"]]
      .to_string(index=False))

# Bar chart — Test R²
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]

axes[0].barh(results_df["Model"], results_df["Test R²"], color=colors)
axes[0].set_xlabel("R² Score")
axes[0].set_title("Test R² — Higher is Better", fontweight="bold")
axes[0].set_xlim(0, 1)

axes[1].barh(results_df["Model"], results_df["Test RMSE"], color=colors)
axes[1].set_xlabel("RMSE ($100k)")
axes[1].set_title("Test RMSE — Lower is Better", fontweight="bold")

axes[2].barh(results_df["Model"], results_df["Test MAE"], color=colors)
axes[2].set_xlabel("MAE ($100k)")
axes[2].set_title("Test MAE — Lower is Better", fontweight="bold")

plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150)
plt.close()
print("\n   → Saved model_comparison.png")

# ─────────────────────────────────────────────────────────────────────────────
# 9. BEST MODEL — FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────────────────────
best_row = results_df.loc[results_df["Test R²"].idxmax()]
print(f"\n🏆 Best Model: {best_row['Model']}  (R² = {best_row['Test R²']})")

# Retrain the best model to extract feature importances
best_cfg = models[best_row["Model"]]
if best_cfg["params"]:
    search = GridSearchCV(
        best_cfg["pipeline"], best_cfg["params"],
        cv=5, scoring="neg_mean_squared_error", n_jobs=-1, verbose=0,
    )
    search.fit(X_train, y_train)
    trained_best = search.best_estimator_
else:
    trained_best = best_cfg["pipeline"]
    trained_best.fit(X_train, y_train)

regressor = trained_best.named_steps["regressor"]

if hasattr(regressor, "feature_importances_"):
    importances = regressor.feature_importances_
    feat_imp = pd.Series(importances, index=numeric_features).sort_values(ascending=True)

    plt.figure(figsize=(8, 6))
    feat_imp.plot(kind="barh", color="#4C72B0", edgecolor="white")
    plt.title(f"Feature Importance — {best_row['Model']}", fontweight="bold")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.close()
    print("   → Saved feature_importance.png")
elif hasattr(regressor, "coef_"):
    coefs = pd.Series(np.abs(regressor.coef_), index=numeric_features).sort_values(ascending=True)

    plt.figure(figsize=(8, 6))
    coefs.plot(kind="barh", color="#55A868", edgecolor="white")
    plt.title(f"Absolute Coefficients — {best_row['Model']}", fontweight="bold")
    plt.xlabel("|Coefficient|")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.close()
    print("   → Saved feature_importance.png")

# ─────────────────────────────────────────────────────────────────────────────
# 10. ACTUAL vs PREDICTED SCATTER
# ─────────────────────────────────────────────────────────────────────────────
y_pred_best = trained_best.predict(X_test)

plt.figure(figsize=(7, 7))
plt.scatter(y_test, y_pred_best, alpha=0.3, s=10, color="#4C72B0")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
         "r--", linewidth=2, label="Perfect prediction")
plt.xlabel("Actual Median House Value ($100k)")
plt.ylabel("Predicted Median House Value ($100k)")
plt.title(f"Actual vs Predicted — {best_row['Model']}", fontweight="bold")
plt.legend()
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)
plt.close()
print("   → Saved actual_vs_predicted.png")

# ─────────────────────────────────────────────────────────────────────────────
# 11. RESIDUAL ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
residuals = y_test - y_pred_best

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].scatter(y_pred_best, residuals, alpha=0.3, s=10, color="#C44E52")
axes[0].axhline(y=0, color="black", linestyle="--", linewidth=1)
axes[0].set_xlabel("Predicted Value")
axes[0].set_ylabel("Residual")
axes[0].set_title("Residuals vs Predicted", fontweight="bold")

axes[1].hist(residuals, bins=50, color="#8172B3", edgecolor="white")
axes[1].set_xlabel("Residual")
axes[1].set_ylabel("Frequency")
axes[1].set_title("Residual Distribution", fontweight="bold")

plt.tight_layout()
plt.savefig("residual_analysis.png", dpi=150)
plt.close()
print("   → Saved residual_analysis.png")

print("\n" + "=" * 70)
print("  ✅ Pipeline complete — all plots saved to current directory.")
print("=" * 70)
