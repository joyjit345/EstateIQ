
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "processed", "kolkata_cleaned.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "ml", "saved_models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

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
# 3. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# ==========================================
# 4. PREPROCESSING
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
# 5. CREATE LOG-TRANSFORMED MODEL
# ==========================================

base_pipeline = Pipeline([
    ("preprocessor", create_preprocessor()),
    (
        "model",
        XGBRegressor(
            objective="reg:squarederror",
            random_state=42,
            n_jobs=1
        )
    )
])

log_model = TransformedTargetRegressor(
    regressor=base_pipeline,
    func=np.log1p,
    inverse_func=np.expm1
)


# ==========================================
# 6. HYPERPARAMETER SEARCH SPACE
# ==========================================

param_distributions = {

    "regressor__model__n_estimators": [
        200, 300, 400, 500, 600
    ],

    "regressor__model__max_depth": [
        2, 3, 4, 5, 6
    ],

    "regressor__model__learning_rate": [
        0.02, 0.03, 0.05, 0.08, 0.1
    ],

    "regressor__model__subsample": [
        0.7, 0.8, 0.9, 1.0
    ],

    "regressor__model__colsample_bytree": [
        0.7, 0.8, 0.9, 1.0
    ],

    "regressor__model__min_child_weight": [
        1, 3, 5
    ],

    "regressor__model__reg_lambda": [
        1, 5, 10
    ],

    "regressor__model__reg_alpha": [
        0, 0.1, 1
    ]
}


# ==========================================
# 7. RANDOMIZED SEARCH
# ==========================================

search = RandomizedSearchCV(
    estimator=log_model,
    param_distributions=param_distributions,
    n_iter=20,
    scoring="neg_mean_absolute_error",
    cv=3,
    random_state=42,
    n_jobs=-1,
    verbose=1,
    return_train_score=True
)

print("\n========== HYPERPARAMETER TUNING STARTED ==========")

search.fit(X_train, y_train)


# ==========================================
# 8. DISPLAY BEST PARAMETERS
# ==========================================

print("\n========== BEST PARAMETERS ==========")

for parameter, value in search.best_params_.items():
    print(f"{parameter}: {value}")

print(
    "\nBest cross-validation MAE:",
    round(-search.best_score_, 2)
)


# ==========================================
# 9. EVALUATE BEST MODEL
# ==========================================

best_model = search.best_estimator_

predictions = best_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)


print("\n========== TUNED MODEL TEST RESULTS ==========")

print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))


# ==========================================
# 10. COMPARE WITH PREVIOUS LOG MODEL
# ==========================================

previous_log_model = TransformedTargetRegressor(
    regressor=Pipeline([
        ("preprocessor", create_preprocessor()),
        (
            "model",
            XGBRegressor(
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
        )
    ]),
    func=np.log1p,
    inverse_func=np.expm1
)

previous_log_model.fit(X_train, y_train)

previous_predictions = previous_log_model.predict(X_test)

comparison = []

for name, prediction in [
    ("Previous Log XGBoost", previous_predictions),
    ("Tuned Log XGBoost", predictions)
]:

    comparison.append({
        "Model": name,
        "MAE": mean_absolute_error(y_test, prediction),
        "RMSE": np.sqrt(
            mean_squared_error(y_test, prediction)
        ),
        "R2 Score": r2_score(y_test, prediction)
    })


comparison_df = pd.DataFrame(comparison)

print("\n========== MODEL COMPARISON ==========")

print(
    comparison_df.to_string(
        index=False,
        formatters={
            "MAE": "{:,.2f}".format,
            "RMSE": "{:,.2f}".format,
            "R2 Score": "{:.4f}".format
        }
    )
)


# ==========================================
# 11. SAVE TUNED MODEL
# ==========================================

model_path = os.path.join(
    MODEL_DIR,
    "xgboost_log_tuned.joblib"
)

joblib.dump(best_model, model_path)

print("\nTuned model saved:", model_path)


# ==========================================
# 12. SAVE COMPARISON
# ==========================================

comparison_path = os.path.join(
    REPORT_DIR,
    "xgboost_tuning_comparison.csv"
)

comparison_df.to_csv(
    comparison_path,
    index=False
)

print("Comparison saved:", comparison_path)

print("\n========== HYPERPARAMETER TUNING COMPLETED ==========")
