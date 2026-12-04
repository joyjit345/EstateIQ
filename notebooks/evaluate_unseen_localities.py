
import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.dummy import DummyRegressor

from xgboost import XGBRegressor


print("\n========== UNSEEN LOCALITY EVALUATION ==========\n")


# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv("dataset/processed/kolkata_cleaned.csv")

print("Dataset shape:", df.shape)


# --------------------------------------------------
# 2. DEFINE FEATURES AND TARGET
# --------------------------------------------------

features = [
    "Location",
    "Property_Type",
    "Configuration",
    "Total_Area",
    "Baths",
    "Balcony"
]

target = "Price_INR"

X = df[features]
y = df[target]

groups = X["Location"]


# --------------------------------------------------
# 3. DEFINE CATEGORICAL AND NUMERICAL FEATURES
# --------------------------------------------------

categorical_features = [
    "Location",
    "Property_Type",
    "Configuration",
    "Balcony"
]

numerical_features = [
    "Total_Area",
    "Baths"
]


# --------------------------------------------------
# 4. PREPROCESSING
# --------------------------------------------------

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

numerical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", categorical_transformer, categorical_features),
        ("numerical", numerical_transformer, numerical_features)
    ]
)


# --------------------------------------------------
# 5. CREATE GROUP-BASED TRAIN-TEST SPLIT
# --------------------------------------------------

group_split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    group_split.split(X, y, groups=groups)
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

train_groups = set(groups.iloc[train_indices])
test_groups = set(groups.iloc[test_indices])

print("\n========== DATA SPLIT ==========")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("Training localities:", len(train_groups))
print("Testing localities:", len(test_groups))

print("Common localities:", len(train_groups.intersection(test_groups)))


# --------------------------------------------------
# 6. PRICE DISTRIBUTION DIAGNOSTICS
# --------------------------------------------------

print("\n========== PRICE DISTRIBUTION ==========")

print("\nTraining price statistics:")
print(y_train.describe())

print("\nTesting price statistics:")
print(y_test.describe())


# --------------------------------------------------
# 7. MEDIAN BASELINE MODEL
# --------------------------------------------------

baseline = DummyRegressor(
    strategy="median"
)

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        baseline_predictions
    )
)

baseline_r2 = r2_score(
    y_test,
    baseline_predictions
)

print("\n========== MEDIAN BASELINE RESULTS ==========")

print(f"MAE: {baseline_mae:,.2f}")
print(f"RMSE: {baseline_rmse:,.2f}")
print(f"R2 Score: {baseline_r2:.4f}")


# --------------------------------------------------
# 8. CREATE TUNED XGBOOST MODEL
# --------------------------------------------------

xgb_model = XGBRegressor(
    n_estimators=500,
    max_depth=3,
    learning_rate=0.03,
    subsample=0.9,
    colsample_bytree=0.8,
    min_child_weight=1,
    reg_lambda=1,
    reg_alpha=0,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", xgb_model)
    ]
)

model = TransformedTargetRegressor(
    regressor=pipeline,
    func=np.log1p,
    inverse_func=np.expm1
)


# --------------------------------------------------
# 9. TRAIN MODEL
# --------------------------------------------------

print("\n========== TRAINING STARTED ==========")

model.fit(X_train, y_train)

print("Training completed successfully!")


# --------------------------------------------------
# 10. PREDICTION
# --------------------------------------------------

predictions = model.predict(X_test)


# --------------------------------------------------
# 11. XGBOOST MODEL EVALUATION
# --------------------------------------------------

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

r2 = r2_score(
    y_test,
    predictions
)

print("\n========== UNSEEN LOCALITY RESULTS ==========")

print(f"MAE: {mae:,.2f}")
print(f"RMSE: {rmse:,.2f}")
print(f"R2 Score: {r2:.4f}")


# --------------------------------------------------
# 12. COMPARE BASELINE AND XGBOOST
# --------------------------------------------------

comparison = pd.DataFrame([
    {
        "Model": "Median Baseline",
        "MAE": baseline_mae,
        "RMSE": baseline_rmse,
        "R2 Score": baseline_r2
    },
    {
        "Model": "Tuned Log XGBoost",
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    }
])

print("\n========== BASELINE VS XGBOOST ==========")

print(
    comparison.to_string(
        index=False,
        formatters={
            "MAE": lambda x: f"{x:,.2f}",
            "RMSE": lambda x: f"{x:,.2f}",
            "R2 Score": lambda x: f"{x:.4f}"
        }
    )
)


# --------------------------------------------------
# 13. SAVE PREDICTIONS
# --------------------------------------------------

results = X_test.copy()

results["Actual_Price_INR"] = y_test.values
results["Predicted_Price_INR"] = predictions

results["Absolute_Error_INR"] = np.abs(
    results["Actual_Price_INR"] -
    results["Predicted_Price_INR"]
)

results.to_csv(
    "reports/unseen_locality_predictions.csv",
    index=False
)


# --------------------------------------------------
# 14. SAVE EVALUATION METRICS
# --------------------------------------------------

comparison.to_csv(
    "reports/unseen_locality_baseline_comparison.csv",
    index=False
)

locality_comparison = pd.DataFrame([
    {
        "Evaluation": "Random Split - Tuned XGBoost",
        "MAE": 2209967.38,
        "RMSE": 3999052.72,
        "R2 Score": 0.4767
    },
    {
        "Evaluation": "Unseen Locality - Tuned XGBoost",
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    }
])

locality_comparison.to_csv(
    "reports/locality_generalization_comparison.csv",
    index=False
)


# --------------------------------------------------
# 15. FINAL OUTPUT
# --------------------------------------------------

print("\n========== FINAL LOCALITY COMPARISON ==========")

print(
    locality_comparison.to_string(
        index=False,
        formatters={
            "MAE": lambda x: f"{x:,.2f}",
            "RMSE": lambda x: f"{x:,.2f}",
            "R2 Score": lambda x: f"{x:.4f}"
        }
    )
)

print("\n========== SAVED FILES ==========")

print("1. reports/unseen_locality_predictions.csv")
print("2. reports/unseen_locality_baseline_comparison.csv")
print("3. reports/locality_generalization_comparison.csv")

print("\n========== EVALUATION COMPLETED ==========")
