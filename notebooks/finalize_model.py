
import os
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from xgboost import XGBRegressor


print("\n========== FINAL MODEL TRAINING ==========\n")


# --------------------------------------------------
# 1. LOAD COMPLETE CLEANED DATASET
# --------------------------------------------------

df = pd.read_csv(
    "dataset/processed/kolkata_cleaned.csv"
)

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

print("\nFeatures:")
print(features)

print("\nTarget:", target)


# --------------------------------------------------
# 3. DEFINE FEATURE TYPES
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
# 4. CREATE PREPROCESSING PIPELINE
# --------------------------------------------------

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


# --------------------------------------------------
# 5. CREATE TUNED XGBOOST MODEL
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


# --------------------------------------------------
# 6. CREATE COMPLETE MODEL PIPELINE
# --------------------------------------------------

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", xgb_model)
    ]
)

final_model = TransformedTargetRegressor(
    regressor=pipeline,
    func=np.log1p,
    inverse_func=np.expm1
)


# --------------------------------------------------
# 7. TRAIN ON ALL CLEANED DATA
# --------------------------------------------------

print("\n========== TRAINING STARTED ==========")

final_model.fit(X, y)

print("Training completed successfully!")

print("Training records:", len(X))


# --------------------------------------------------
# 8. CREATE MODEL DIRECTORY
# --------------------------------------------------

os.makedirs(
    "ml/saved_models",
    exist_ok=True
)


# --------------------------------------------------
# 9. SAVE FINAL MODEL
# --------------------------------------------------

model_path = (
    "ml/saved_models/final_xgboost_model.joblib"
)

joblib.dump(
    final_model,
    model_path
)

print("\nFinal model saved:")
print(model_path)


# --------------------------------------------------
# 10. CREATE MODEL METADATA
# --------------------------------------------------

metadata = {
    "project": "Kolkata Real Estate Price Prediction",

    "model_name": "Tuned Log-Transformed XGBoost",

    "model_type": "XGBRegressor",

    "target": target,

    "target_unit": "INR",

    "training_records": int(len(X)),

    "features": features,

    "categorical_features": categorical_features,

    "numerical_features": numerical_features,

    "hyperparameters": {
        "n_estimators": 500,
        "max_depth": 3,
        "learning_rate": 0.03,
        "subsample": 0.9,
        "colsample_bytree": 0.8,
        "min_child_weight": 1,
        "reg_lambda": 1,
        "reg_alpha": 0
    },

    "target_transformation": "log1p",

    "evaluation_metrics": {
        "random_split": {
            "MAE_INR": 2209967.38,
            "RMSE_INR": 3999052.72,
            "R2": 0.4767
        },

        "unseen_locality": {
            "MAE_INR": 2052799.28,
            "RMSE_INR": 3517308.04,
            "R2": 0.3234
        }
    },

    "baseline_unseen_locality": {
        "MAE_INR": 2698989.93,
        "RMSE_INR": 4376605.25,
        "R2": -0.0476
    },

    "note": (
        "Estimated listing-price prediction model. "
        "Predictions are not guaranteed property valuations."
    )
}


# --------------------------------------------------
# 11. SAVE METADATA
# --------------------------------------------------

metadata_path = (
    "ml/saved_models/final_model_metadata.joblib"
)

joblib.dump(
    metadata,
    metadata_path
)

print("\nMetadata saved:")
print(metadata_path)


# --------------------------------------------------
# 12. SAVE READABLE JSON METADATA
# --------------------------------------------------

json_path = (
    "ml/saved_models/final_model_metadata.json"
)

with open(json_path, "w", encoding="utf-8") as file:
    json.dump(
        metadata,
        file,
        indent=4
    )

print("\nJSON metadata saved:")
print(json_path)


# --------------------------------------------------
# 13. VERIFY SAVED MODEL
# --------------------------------------------------

print("\n========== MODEL VERIFICATION ==========")

loaded_model = joblib.load(model_path)

sample_input = X.iloc[[0]]

sample_prediction = loaded_model.predict(
    sample_input
)[0]

print("Sample property:")
print(sample_input.to_string(index=False))

print(
    f"\nPredicted listing price: ₹{sample_prediction:,.2f}"
)

print("\nModel loaded and prediction verified!")


# --------------------------------------------------
# 14. FINAL OUTPUT
# --------------------------------------------------

print("\n========== FINAL MODEL SUMMARY ==========")

print("Model: Tuned Log-Transformed XGBoost")
print("Training records:", len(X))

print("\nSaved files:")
print("1.", model_path)
print("2.", metadata_path)
print("3.", json_path)

print("\n========== FINALIZATION COMPLETED ==========")
