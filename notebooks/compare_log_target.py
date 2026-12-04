
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor


# ==========================================
# 1. LOAD DATA
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "processed", "kolkata_cleaned.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "ml", "saved_models", "xgboost.joblib"
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)


# ==========================================
# 2. FEATURES AND TARGET
# ==========================================

features = [
    "Location",
    "Property_Type",
    "Configuration",
    "Total_Area",
    "Baths",
    "Balcony"
]

X = df[features]
y = df["Price_INR"]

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


# ==========================================
# 3. SAME TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# ==========================================
# 4. PREPROCESSOR
# ==========================================

def create_preprocessor():

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    numerical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    return ColumnTransformer([
        ("categorical", categorical_transformer, categorical_features),
        ("numerical", numerical_transformer, numerical_features)
    ])


# ==========================================
# 5. CREATE XGBOOST MODEL
# ==========================================

def create_xgboost():

    return XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.04,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )


# ==========================================
# 6. ORIGINAL XGBOOST
# ==========================================

original_model = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("model", create_xgboost())
])


# ==========================================
# 7. LOG-TRANSFORMED XGBOOST
# ==========================================

log_model = TransformedTargetRegressor(
    regressor=Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", create_xgboost())
    ]),
    func=np.log1p,
    inverse_func=np.expm1
)


# ==========================================
# 8. TRAIN AND COMPARE
# ==========================================

models = {
    "Original XGBoost": original_model,
    "Log-Transformed XGBoost": log_model
}

results = []

print("\n========== LOG TRANSFORMATION EXPERIMENT ==========")

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))


# ==========================================
# 9. COMPARE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="MAE",
    ascending=True
)

print("\n========== FINAL COMPARISON ==========")

print(
    results_df.to_string(
        index=False,
        formatters={
            "MAE": "{:,.2f}".format,
            "RMSE": "{:,.2f}".format,
            "R2 Score": "{:.4f}".format
        }
    )
)


# ==========================================
# 10. SAVE RESULTS
# ==========================================

results_path = os.path.join(
    REPORT_DIR,
    "log_transformation_comparison.csv"
)

results_df.to_csv(results_path, index=False)

print("\nResults saved:", results_path)

print("\n========== EXPERIMENT COMPLETED ==========")

