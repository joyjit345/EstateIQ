
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

from xgboost import XGBRegressor


# ==========================================
# 1. LOAD CLEANED DATASET
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "processed",
    "kolkata_cleaned.csv"
)

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET LOADED ==========")
print("Dataset shape:", df.shape)


# ==========================================
# 2. SELECT FEATURES AND TARGET
# ==========================================

features = [
    "Location",
    "Property_Type",
    "Configuration",
    "Total_Area",
    "Baths",
    "Balcony"
]

target = "Price_INR"

X = df[features].copy()
y = df[target].copy()

print("\n========== FEATURE INFORMATION ==========")
print("Input features:", features)
print("Target variable:", target)
print("X shape:", X.shape)
print("y shape:", y.shape)


# ==========================================
# 3. IDENTIFY COLUMN TYPES
# ==========================================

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
# 4. SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n========== TRAIN-TEST SPLIT ==========")
print("Training records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])


# ==========================================
# 5. CREATE PREPROCESSING FUNCTION
# ==========================================

def create_preprocessor():

    categorical_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    numerical_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                categorical_transformer,
                categorical_features
            ),
            (
                "numerical",
                numerical_transformer,
                numerical_features
            )
        ]
    )

    return preprocessor


# ==========================================
# 6. DEFINE MACHINE LEARNING MODELS
# ==========================================

models = {

    "Dummy Regressor": DummyRegressor(
        strategy="median"
    ),

    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=400,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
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
}


# ==========================================
# 7. TRAIN AND EVALUATE MODELS
# ==========================================

results = []
trained_models = {}

print("\n========== MODEL TRAINING STARTED ==========")

for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            ("model", model)
        ]
    )

    # Train model
    pipeline.fit(X_train, y_train)

    # Predict test data
    predictions = pipeline.predict(X_test)

    # Calculate evaluation metrics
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

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    trained_models[name] = pipeline

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))


# ==========================================
# 8. COMPARE ALL MODELS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="MAE",
    ascending=True
)

print("\n========== MODEL COMPARISON ==========")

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
# 9. SAVE MODEL COMPARISON
# ==========================================

REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(REPORT_DIR, exist_ok=True)

results_path = os.path.join(
    REPORT_DIR,
    "model_comparison.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

print("\nComparison saved to:", results_path)

print("\n========== MODEL TRAINING COMPLETED ==========")
